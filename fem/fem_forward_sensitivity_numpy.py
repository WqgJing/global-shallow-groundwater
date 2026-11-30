"""
Forward Sensitivity FEM Solver for Richards Equation with Landau Transformation

Based on fem_transient.py from picard_galerkin_fem - uses same Galerkin-Picard formulation.

Key differences from original:
1. zb(t) is PRESCRIBED (no outer iteration loop)
2. Surface BC: Neumann (flux q_surf) instead of Dirichlet (theta_surf)
3. Output: Surface soil moisture theta_surf(t)

Coordinate system:
    z positive upward, z=0 at surface, z=-zb at water table
    xi = z / zb(t)  maps moving domain to fixed [-1, 0]

Sign convention for flux:
    q < 0 = downward = infiltration (rain)
    q > 0 = upward = evaporation (ET)

Boundary conditions:
    xi = 0 (surface):  q = q_surf(t)  (prescribed flux, Neumann)
    xi = -1 (water table): h = 0       (saturated, Dirichlet)

Galerkin weak form (after integration by parts):
    ∫v·∂Se/∂t dξ - ∫v·(ξ/zb)·żb·∂Se/∂ξ dξ + ∫(1/zb²)·K·(∂v/∂ξ)·(∂h/∂ξ) dξ
    + ∫(1/zb)·K·(∂v/∂ξ) dξ + ∫v·S dξ = [boundary terms]

Picard iteration: K evaluated at previous iteration's h value.
"""

import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve


class VanGenuchtenNormalized:
    """
    Van Genuchten-Mualem hydraulic functions in dimensionless form.

    Identical to fem_transient.py version.
    """

    def __init__(self, theta_s, theta_r, alpha_tilde, n, l=0.5):
        self.theta_s = theta_s
        self.theta_r = theta_r
        self.alpha_tilde = alpha_tilde
        self.n = n
        self.m = 1 - 1/n
        self.l = l
        self.theta_star = theta_s - theta_r

    def Se(self, h_tilde):
        """Effective saturation from dimensionless pressure head."""
        h_tilde = np.atleast_1d(np.asarray(h_tilde, dtype=float))
        Se = np.ones_like(h_tilde)
        mask = h_tilde < 0
        Se[mask] = (1 + (self.alpha_tilde * np.abs(h_tilde[mask]))**self.n)**(-self.m)
        return np.clip(Se, 1e-10, 1 - 1e-10)

    def theta(self, h_tilde):
        """Water content from dimensionless pressure head."""
        return self.theta_r + self.theta_star * self.Se(h_tilde)

    def h_from_theta(self, theta):
        """Dimensionless pressure head from water content."""
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        Se = np.clip((theta - self.theta_r) / self.theta_star, 1e-10, 1 - 1e-10)
        h_tilde = np.zeros_like(Se)
        mask = Se < 1 - 1e-10
        h_tilde[mask] = -(1/self.alpha_tilde) * (Se[mask]**(-1/self.m) - 1)**(1/self.n)
        return h_tilde

    def h_from_Se(self, Se):
        """Dimensionless pressure head from effective saturation."""
        Se = np.atleast_1d(np.asarray(Se, dtype=float))
        Se = np.clip(Se, 1e-10, 1 - 1e-10)
        h_tilde = np.zeros_like(Se)
        mask = Se < 1 - 1e-10
        h_tilde[mask] = -(1/self.alpha_tilde) * (Se[mask]**(-1/self.m) - 1)**(1/self.n)
        return h_tilde

    def K_tilde(self, h_tilde):
        """Dimensionless relative conductivity K/Ks."""
        h_tilde = np.atleast_1d(np.asarray(h_tilde, dtype=float))
        Se = self.Se(h_tilde)
        Se_1m = Se**(1/self.m)
        inner = np.clip(1 - (1 - Se_1m)**self.m, 0, 1)
        kr = (Se**self.l) * (inner**2)
        return np.clip(kr, 1e-12, 1.0)

    def dSe_dh(self, h_tilde):
        """Derivative of effective saturation w.r.t. dimensionless head (capacity)."""
        h_tilde = np.atleast_1d(np.asarray(h_tilde, dtype=float))
        C = np.zeros_like(h_tilde)
        mask = h_tilde < 0
        if np.any(mask):
            ah = self.alpha_tilde * np.abs(h_tilde[mask])
            term = (1 + ah**self.n)**(-(self.m + 1))
            C[mask] = self.alpha_tilde * self.m * self.n * (ah**(self.n - 1)) * term
        return C


class ForwardSensitivityFEM:
    """
    Galerkin FEM solver for Richards equation with prescribed zb(t) and surface flux BC.

    Based on TransientRichardsFEM from fem_transient.py.
    Key difference: Neumann BC at surface instead of Dirichlet.
    """

    def __init__(self, vg, n_nodes=51):
        self.vg = vg
        self.n_nodes = n_nodes
        self.xi = np.linspace(-1, 0, n_nodes)
        self.dxi = self.xi[1] - self.xi[0]

    def _assemble_mass_matrix(self):
        """Assemble lumped mass matrix."""
        M = np.ones(self.n_nodes) * self.dxi
        M[0] = self.dxi / 2   # boundary
        M[-1] = self.dxi / 2  # boundary
        return M

    def _compute_flux(self, h_tilde, zb_tilde, K_interface=None):
        """
        Compute dimensionless flux q_tilde at interfaces.

        q = -K * [(1/zb) * dh/dxi + 1]

        Sign convention: q < 0 = downward (infiltration), q > 0 = upward (ET)
        """
        dh_dxi = (h_tilde[1:] - h_tilde[:-1]) / self.dxi

        if K_interface is None:
            h_interface = 0.5 * (h_tilde[:-1] + h_tilde[1:])
            K_interface = self.vg.K_tilde(h_interface)

        q = -K_interface * (dh_dxi / zb_tilde + 1.0)
        return q

    # Galerkin FEM Assembly (from fem_transient.py)

    def _assemble_stiffness_matrix(self, K_nodes, zb_tilde):
        """
        Assemble stiffness (diffusion) matrix for Galerkin FEM.

        Diffusion term in weak form (after integration by parts):
            ∫[(1/zb²) * K * (dv/dξ)(dh/dξ)] dξ

        For linear elements on element e with nodes i, i+1:
            K_e[i,i] = K_e[i+1,i+1] = (K_avg / zb²) * (1/dξ)
            K_e[i,i+1] = K_e[i+1,i] = -(K_avg / zb²) * (1/dξ)
        """
        n = self.n_nodes
        dxi = self.dxi

        diag_main = np.zeros(n)
        diag_upper = np.zeros(n - 1)
        diag_lower = np.zeros(n - 1)

        for e in range(n - 1):
            K_elem = 0.5 * (K_nodes[e] + K_nodes[e + 1])
            k_local = K_elem / (zb_tilde**2 * dxi)

            diag_main[e] += k_local
            diag_main[e + 1] += k_local
            diag_upper[e] -= k_local
            diag_lower[e] -= k_local

        A = diags([diag_lower, diag_main, diag_upper], [-1, 0, 1], format='csr')
        return A

    def _assemble_advection_matrix(self, zb_tilde, zb_dot_tilde):
        """
        Assemble advection matrix for moving boundary term.

        Advection term in weak form:
            -∫[v * (ξ/zb) * żb * (dSe/dξ)] dξ

        Standard Galerkin with linear elements.
        """
        n = self.n_nodes
        dxi = self.dxi
        xi = self.xi

        diag_main = np.zeros(n)
        diag_upper = np.zeros(n - 1)
        diag_lower = np.zeros(n - 1)

        coeff = -(zb_dot_tilde / zb_tilde)

        for e in range(n - 1):
            xi_c = 0.5 * (xi[e] + xi[e + 1])
            c_local = coeff * xi_c

            # Galerkin advection matrix using 1-point quadrature
            diag_main[e] += -0.5 * c_local
            diag_main[e + 1] += 0.5 * c_local
            diag_upper[e] += 0.5 * c_local
            diag_lower[e] += -0.5 * c_local

        C = diags([diag_lower, diag_main, diag_upper], [-1, 0, 1], format='csr')
        return C

    def _assemble_gravity_vector(self, K_nodes, zb_tilde):
        """
        Assemble gravity contribution to load vector.

        Gravity term from flux q = -K[(1/zb)(dh/dξ) + 1]:
        After integration by parts:
            ∫[(1/zb) * K * (dv/dξ)] dξ

        For element e:
            G_i = -K_avg / zb
            G_{i+1} = K_avg / zb
        """
        n = self.n_nodes
        G = np.zeros(n)

        for e in range(n - 1):
            K_elem = 0.5 * (K_nodes[e] + K_nodes[e + 1])
            g_local = K_elem / zb_tilde

            G[e] -= g_local
            G[e + 1] += g_local

        return G

    # Residual and Jacobian (with flux BC at surface)

    def _compute_residual(self, Se_new, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde,
                          dt_tilde, sink_tilde=None, K_interface=None):
        """
        Compute residual for implicit time stepping with flux BC at surface.

        R = M * (Se_new - Se_old) / dt + F(Se_new) = 0

        Boundary conditions:
            xi = -1 (water table): Se = 1 (Dirichlet)
            xi = 0 (surface): q = q_surf (Neumann)

        Sign convention: q < 0 = infiltration, q > 0 = ET
        """
        n = self.n_nodes

        h_tilde = self.vg.h_from_Se(Se_new)
        h_tilde[0] = 0.0  # water table BC

        # Compute flux (with optional frozen K for Picard)
        q = self._compute_flux(h_tilde, zb_tilde, K_interface=K_interface)

        flux_div = np.zeros(n)
        flux_div[1:-1] = (q[1:] - q[:-1]) / (self.dxi * zb_tilde)
        flux_div[0] = q[0] / (0.5 * self.dxi * zb_tilde)  # half cell at water table

        # Surface: Neumann BC
        # Conservation: V·dθ/dt = q[-1] - q_surf
        # So flux_div = (q_surf - q[-1]) / V
        flux_div[-1] = (q_surf_tilde - q[-1]) / (0.5 * self.dxi * zb_tilde)

        dSe_dxi = np.zeros(n)
        dSe_dxi[1:-1] = (Se_new[2:] - Se_new[:-2]) / (2 * self.dxi)
        dSe_dxi[0] = (Se_new[1] - Se_new[0]) / self.dxi
        dSe_dxi[-1] = (Se_new[-1] - Se_new[-2]) / self.dxi

        advection = -(self.xi / zb_tilde) * zb_dot_tilde * dSe_dxi

        M = self._assemble_mass_matrix()

        R = M * (Se_new - Se_old) / dt_tilde + flux_div + advection

        if sink_tilde is not None:
            R += sink_tilde

        R[0] = Se_new[0] - 1.0

        # Surface: Neumann BC already in flux_div, no need to modify R[-1]

        return R

    def _assemble_picard_system(self, Se_k, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde,
                                 dt_tilde, sink_tilde=None):
        """
        Assemble the Picard linear system with flux BC.

        Linearization around Se^k:
            h^{k+1} = h^k + (1/C^k) * (Se^{k+1} - Se^k)

        System: (M/dt + D + C_adv) * Se^{k+1} = RHS

        where D = A * diag(1/C) handles the h-Se conversion.
        """
        n = self.n_nodes

        # Get h and K from current iterate
        h_k = self.vg.h_from_Se(Se_k)
        h_k[0] = 0.0  # water table BC
        K_k = self.vg.K_tilde(h_k)

        # Capacity C = dSe/dh
        C_k = self.vg.dSe_dh(h_k)
        C_k = np.clip(C_k, 1e-8, None)

        M = self._assemble_mass_matrix()

        # Stiffness matrix (diffusion in h)
        A = self._assemble_stiffness_matrix(K_k, zb_tilde)

        # Convert to Se using dh/dSe = 1/C
        # Column scaling: D = A @ diag(1/C) so D @ Se = A @ h
        inv_C = 1.0 / C_k
        D = A @ diags(inv_C, 0, format='csr')

        C_adv = self._assemble_advection_matrix(zb_tilde, zb_dot_tilde)

        G = self._assemble_gravity_vector(K_k, zb_tilde)

        A_sys = diags(M / dt_tilde, 0, format='csr') + D + C_adv

        # RHS: M/dt * Se^n + D * Se^k - A * h^k - G - M*S
        b_sys = (M / dt_tilde) * Se_old
        b_sys += D.dot(Se_k)
        b_sys -= A.dot(h_k)
        b_sys -= G

        if sink_tilde is not None:
            b_sys -= M * sink_tilde

        # Surface flux BC contribution
        # The Neumann BC: from weak form after integration by parts,
        # the boundary term at surface is -v(0) * q_surf (not +).
        # Sign convention: q < 0 = infiltration (rain), q > 0 = ET
        # So: rain (q<0) → -q_surf > 0 → adds to RHS → increases Se (more moisture) 
        #     ET (q>0) → -q_surf < 0 → subtracts from RHS → decreases Se (less moisture) 
        b_sys[-1] -= q_surf_tilde / zb_tilde

        return A_sys.toarray(), b_sys

    def _apply_dirichlet_bc(self, A, b, bc_nodes, bc_values):
        """Apply Dirichlet BC by row modification."""
        A_mod = A.copy()
        b_mod = b.copy()

        for node, value in zip(bc_nodes, bc_values):
            A_mod[node, :] = 0.0
            A_mod[node, node] = 1.0
            b_mod[node] = value

        return A_mod, b_mod


    def solve_timestep_picard(self, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                              t_tilde=None, sink_func=None, max_iter=100, tol=1e-6,
                              omega=0.5, verbose=False):
        """
        Solve one time step using Picard iteration with assembled Galerkin system.

        True Picard: K is frozen at previous iteration value.
        Uses assembled weak form matrices (no numerical Jacobian).
        """
        zb_tilde = float(np.asarray(zb_tilde).squeeze())
        zb_dot_tilde = float(np.asarray(zb_dot_tilde).squeeze())
        dt_tilde = float(np.asarray(dt_tilde).squeeze())
        q_surf_tilde = float(np.asarray(q_surf_tilde).squeeze())

        Se_k = Se_old.copy()
        Se_k[0] = 1.0  # water table BC

        # Sink term (explicit: use previous time step's h)
        sink_tilde = None
        if sink_func is not None:
            h_old_tilde = self.vg.h_from_Se(Se_old)
            sink_tilde = sink_func(self.xi, t_tilde, zb_tilde, h_old_tilde)

        for it in range(max_iter):
            # Assemble Galerkin system with current iterate (frozen K)
            A_sys, b_sys = self._assemble_picard_system(
                Se_k, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde
            )

            # Apply Dirichlet BC at water table (Se = 1)
            A_sys, b_sys = self._apply_dirichlet_bc(A_sys, b_sys, [0], [1.0])

            try:
                Se_new = np.linalg.solve(A_sys, b_sys)
            except np.linalg.LinAlgError:
                if verbose:
                    print(f"  Picard iter {it+1}: linear solve failed")
                return Se_k, False, it + 1, np.inf

            Se_new = np.clip(Se_new, 1e-6, 1 - 1e-6)
            Se_new[0] = 1.0  # enforce water table BC

            # Check convergence (change in Se)
            delta_Se = np.max(np.abs(Se_new - Se_k))

            if verbose:
                print(f"  Picard iter {it+1}: delta_Se = {delta_Se:.2e}")

            Se_k = Se_k + omega * (Se_new - Se_k)
            Se_k = np.clip(Se_k, 1e-6, 1 - 1e-6)
            Se_k[0] = 1.0

            if delta_Se < tol:
                return Se_k, True, it + 1, delta_Se

        return Se_k, False, max_iter, delta_Se

    def solve_timestep(self, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                       t_tilde=None, sink_func=None, max_iter=50, tol=1e-5,
                       method='picard', omega=0.5):
        """
        Solve one time step using Picard iteration with assembled Galerkin system.

        Args:
            method: Only 'picard' is supported (uses assembled weak form, no Jacobian)
        """
        # Always use Picard with assembled Galerkin system (no numerical Jacobian)
        return self.solve_timestep_picard(
            Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
            t_tilde=t_tilde, sink_func=sink_func, max_iter=max_iter,
            tol=tol, omega=omega
        )

    def solve(self, times_tilde, zb_tilde_array, q_surf_tilde_array, Se_initial=None,
              sink_func=None, verbose=False, method='picard', omega=0.5,
              max_iter=100, tol=1e-6):
        """
        Solve transient Richards equation with prescribed zb(t) and surface flux.

        Args:
            times_tilde: dimensionless time array
            zb_tilde_array: water table depth at each time (dimensionless)
            q_surf_tilde_array: surface flux at each time (dimensionless)
                               q < 0 = infiltration, q > 0 = ET
            Se_initial: initial Se profile
            sink_func: sink function
            verbose: print progress
            method: 'picard' or 'newton'
            omega: under-relaxation for Picard
            max_iter: max iterations per step
            tol: convergence tolerance

        Returns:
            dict with xi, times_tilde, Se, h_tilde, theta, theta_surf, etc.
        """
        n_times = len(times_tilde)
        n_nodes = self.n_nodes

        Se_out = np.zeros((n_times, n_nodes))
        h_out = np.zeros((n_times, n_nodes))
        n_iters = np.zeros(n_times, dtype=int)
        residuals = np.zeros(n_times)
        converged_flags = np.ones(n_times, dtype=bool)

        # Compute zb_dot
        zb_dot_out = np.zeros(n_times)
        zb_dot_out[1:-1] = (zb_tilde_array[2:] - zb_tilde_array[:-2]) / (times_tilde[2:] - times_tilde[:-2])
        zb_dot_out[0] = (zb_tilde_array[1] - zb_tilde_array[0]) / (times_tilde[1] - times_tilde[0]) if n_times > 1 else 0
        zb_dot_out[-1] = (zb_tilde_array[-1] - zb_tilde_array[-2]) / (times_tilde[-1] - times_tilde[-2]) if n_times > 1 else 0

        if Se_initial is None:
            Se_initial = np.linspace(1.0, 0.5, n_nodes)

        Se_out[0] = Se_initial
        h_out[0] = self.vg.h_from_Se(Se_initial)
        h_out[0, 0] = 0.0

        if verbose:
            print(f"Forward Sensitivity FEM: {n_times} steps, method={method}")
            print(f"  Initial zb_tilde = {zb_tilde_array[0]:.4f}")
            print(f"  Initial Se range: [{Se_out[0].min():.4f}, {Se_out[0].max():.4f}]")

        for i in range(1, n_times):
            dt_tilde = times_tilde[i] - times_tilde[i-1]

            Se_new, converged, n_it, res = self.solve_timestep(
                Se_out[i-1], q_surf_tilde_array[i], zb_tilde_array[i], zb_dot_out[i], dt_tilde,
                t_tilde=times_tilde[i], sink_func=sink_func,
                max_iter=max_iter, tol=tol, method=method, omega=omega
            )

            Se_out[i] = Se_new
            n_iters[i] = n_it
            residuals[i] = res
            converged_flags[i] = converged
            h_out[i] = self.vg.h_from_Se(Se_new)
            h_out[i, 0] = 0.0

            if verbose and i % max(1, n_times // 10) == 0:
                status = "conv" if converged else "FAIL"
                print(f"  t={times_tilde[i]:.2e}, zb={zb_tilde_array[i]:.4f}, "
                      f"Se_surf={Se_new[-1]:.4f}, iter={n_it}, {status}")

        theta_out = self.vg.theta_r + self.vg.theta_star * Se_out

        # Compute 0-5cm layer average (SMAP sensing depth)
        # With Landau transform, physical spacing varies with zb(t)
        # Physical: dz = dxi * zb_physical, nodes in 5cm = 0.05 / dz
        # zb_tilde = zb/L, so zb_physical = zb_tilde * L (assume L=8m)
        L_dim = 8.0  # domain depth [m]
        dxi = 1.0 / (self.n_nodes - 1)
        theta_surf = np.zeros(n_times)
        for i in range(n_times):
            zb_phys = zb_tilde_array[i] * L_dim  # physical zb [m]
            dz_phys = dxi * zb_phys  # physical node spacing [m]
            n_5cm = max(2, int(0.05 / dz_phys) + 1)  # nodes in 0-5cm
            n_5cm = min(n_5cm, self.n_nodes)  # don't exceed array
            theta_surf[i] = theta_out[i, -n_5cm:].mean()

        return {
            'xi': self.xi,
            'times_tilde': times_tilde,
            'Se': Se_out,
            'h_tilde': h_out,
            'theta': theta_out,
            'theta_surf': theta_surf,
            'zb_tilde': zb_tilde_array,
            'q_surf_tilde': q_surf_tilde_array,
            'n_iters': n_iters,
            'residuals': residuals,
            'converged': converged_flags,
            'method': method,
        }


class ForwardSensitivitySolver:
    """
    High-level solver with dimensional input/output.

    Wraps ForwardSensitivityFEM with normalization.
    """

    def __init__(self, soil_params, L, n_nodes=51):
        self.theta_s = soil_params['theta_s']
        self.theta_r = soil_params['theta_r']
        self.alpha = soil_params['alpha']
        self.n_vg = soil_params['n']
        self.Ks = soil_params['Ks']
        self.l = soil_params.get('l', 0.5)
        self.L = L

        self.theta_star = self.theta_s - self.theta_r
        self.alpha_tilde = self.alpha * L
        self.T = self.theta_star * L / self.Ks

        self.vg = VanGenuchtenNormalized(
            theta_s=self.theta_s,
            theta_r=self.theta_r,
            alpha_tilde=self.alpha_tilde,
            n=self.n_vg,
            l=self.l
        )

        self.fem = ForwardSensitivityFEM(self.vg, n_nodes)
        self.soil_params = soil_params

    def print_info(self):
        print("=" * 60)
        print("Forward Sensitivity FEM Solver (Galerkin-Picard)")
        print("=" * 60)
        print(f"  L = {self.L:.2f} m")
        print(f"  T = {self.T:.2e} s ({self.T/86400:.2f} days)")
        print(f"  alpha_tilde = {self.alpha_tilde:.2f}")
        print(f"  theta_star = {self.theta_star:.3f}")
        print(f"  Ks = {self.Ks:.2e} m/s")
        print("=" * 60)

    def solve(self, times, zb_array, q_surf_array, theta_initial=None,
              sink_func=None, verbose=False, method='picard', omega=0.5,
              max_iter=100, tol=1e-6):
        """
        Solve transient Richards equation with prescribed zb(t) and surface flux.

        Args:
            times: dimensional time array [s]
            zb_array: water table depth at each time [m]
            q_surf_array: surface flux at each time [m/s]
                         q < 0 = infiltration (rain), q > 0 = ET
            theta_initial: initial theta profile (optional)
            sink_func: function sink(z, t, h) -> sink rate [1/s]
            verbose: print progress
            method: 'picard' or 'newton'
            omega: under-relaxation for Picard
            max_iter: max iterations per step
            tol: convergence tolerance

        Returns:
            dict with dimensional results including theta_surf (key output)
        """
        times_tilde = times / self.T
        zb_tilde_array = np.array(zb_array) / self.L
        q_surf_tilde_array = np.array(q_surf_array) / self.Ks

        Se_initial = None
        if theta_initial is not None:
            Se_initial = (np.array(theta_initial) - self.theta_r) / self.theta_star

        sink_func_tilde = None
        if sink_func is not None:
            def sink_func_tilde(xi, t_tilde, zb_tilde, h_tilde):
                # Convert xi ∈ [-1, 0] to depth below surface ∈ [0, zb]
                # xi = -1 at water table → depth = zb
                # xi = 0 at surface → depth = 0
                z_depth = -xi * zb_tilde * self.L  # depth below surface [m]
                t = t_tilde * self.T
                h = h_tilde * self.L
                S_dim = sink_func(z_depth, t, h)
                return S_dim * self.T / self.theta_star

        result_tilde = self.fem.solve(
            times_tilde, zb_tilde_array, q_surf_tilde_array,
            Se_initial=Se_initial, sink_func=sink_func_tilde,
            verbose=verbose, method=method, omega=omega,
            max_iter=max_iter, tol=tol
        )

        n_times = len(times)
        n_nodes = self.fem.n_nodes

        z = np.zeros((n_times, n_nodes))
        for i in range(n_times):
            z[i] = result_tilde['xi'] * zb_array[i]

        h = result_tilde['h_tilde'] * self.L

        return {
            'xi': result_tilde['xi'],
            'times': times,
            'z': z,
            'Se': result_tilde['Se'],
            'h': h,
            'theta': result_tilde['theta'],
            'theta_surf': result_tilde['theta_surf'],
            'zb': np.array(zb_array),
            'q_surf': np.array(q_surf_array),
            'n_iters': result_tilde['n_iters'],
            'residuals': result_tilde['residuals'],
            'converged': result_tilde['converged'],
            'method': result_tilde['method'],
        }


# Convenience function for training data generation

def generate_training_sample(soil_params, L, times, zb_array, q_surf_array,
                             n_nodes=51, method='picard', verbose=False):
    """Generate one training sample."""
    solver = ForwardSensitivitySolver(soil_params, L, n_nodes)
    result = solver.solve(times, zb_array, q_surf_array, method=method, verbose=verbose)

    return {
        'times': times,
        'zb': zb_array,
        'q_surf': q_surf_array,
        'soil_params': soil_params,
        'L': L,
        'theta_surf': result['theta_surf'],
        'theta_profile': result['theta'],
        'h_profile': result['h'],
        'z_profile': result['z'],
        'converged': result['converged'],
        'n_iters': result['n_iters'],
    }


if __name__ == '__main__':
    print("Testing Forward Sensitivity FEM Solver")

    soil_params = {
        'theta_s': 0.43,
        'theta_r': 0.078,
        'alpha': 3.6,
        'n': 1.56,
        'Ks': 2.9e-6,
        'l': 0.5,
    }

    L = 5.0
    solver = ForwardSensitivitySolver(soil_params, L, n_nodes=51)
    solver.print_info()

    # Simple test: 30 days, constant zb, small constant flux
    times = np.linspace(0, 30 * 86400, 61)
    zb = np.ones_like(times) * 3.0
    q_surf = np.ones_like(times) * (-1e-8)  # small infiltration

    result = solver.solve(times, zb, q_surf, method='picard', verbose=True)

    print(f"\nResults:")
    print(f"  theta_surf range: [{result['theta_surf'].min():.4f}, {result['theta_surf'].max():.4f}]")
    print(f"  Convergence: {result['converged'].sum()}/{len(result['converged'])}")
    print(f"  Avg iterations: {result['n_iters'][1:].mean():.1f}")
