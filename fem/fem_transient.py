"""
Transient FEM Solver for Richards Equation with Landau Transformation

Solves the full transient Richards equation:
    dSe/dt = -dq/dz - S

Using Landau (front-fixing) transformation:
    xi = z_tilde / zb_tilde

This maps the moving domain z_tilde in [-zb_tilde, 0] to fixed domain xi in [-1, 0].

The transformed PDE becomes:
    dSe/dt|_xi - (xi/zb) * (dzb/dt) * dSe/dxi = -(1/zb) * dq/dxi - S

Where:
    q_tilde = -K_tilde * [(1/zb) * dh/dxi + 1]

Boundary conditions:
    xi = 0:  theta = theta_surface(t)  (prescribed surface moisture)
    xi = -1: h_tilde = 0               (water table, saturated)

Normalization:
    z_tilde = z / L
    t_tilde = t / T  where T = theta_star * L / Ks
    h_tilde = h / L
    alpha_tilde = alpha * L
"""

import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import interp1d


class VanGenuchtenNormalized:
    """
    Van Genuchten-Mualem hydraulic functions in dimensionless form.

    Uses normalized head h_tilde = h / L and alpha_tilde = alpha * L.
    """

    def __init__(self, theta_s, theta_r, alpha_tilde, n, l=0.5):
        """
        Args:
            theta_s: saturated water content [-]
            theta_r: residual water content [-]
            alpha_tilde: dimensionless inverse air entry pressure (alpha * L) [-]
            n: pore size distribution parameter [-]
            l: pore connectivity parameter [-]
        """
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
        """Dimensionless relative conductivity K/Ks from dimensionless head."""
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


class TransientRichardsFEM:
    """
    Transient FEM solver for Richards equation with Landau transformation.

    Uses method of lines:
    - FEM discretization in space (xi domain)
    - Implicit time stepping (backward Euler)

    The unknown is Se (effective saturation) on the fixed xi grid.
    """

    def __init__(self, vg, n_nodes=51):
        """
        Args:
            vg: VanGenuchtenNormalized instance
            n_nodes: number of spatial nodes in xi domain
        """
        self.vg = vg
        self.n_nodes = n_nodes

        # Fixed xi grid: [-1, 0]
        self.xi = np.linspace(-1, 0, n_nodes)
        self.dxi = self.xi[1] - self.xi[0]

    def _assemble_mass_matrix(self):
        """Assemble lumped mass matrix for FEM."""
        # Lumped mass: M_ii = sum of row of consistent mass
        # For uniform grid: M_ii = dxi
        M = np.ones(self.n_nodes) * self.dxi
        M[0] = self.dxi / 2  # boundary
        M[-1] = self.dxi / 2  # boundary
        return M

    def _compute_flux(self, h_tilde, zb_tilde):
        """
        Compute dimensionless flux q_tilde at node interfaces.

        q_tilde = -K_tilde * [(1/zb) * dh/dxi + 1]

        Returns flux at n_nodes-1 interfaces (between nodes).
        """
        # h at interfaces (average)
        h_interface = 0.5 * (h_tilde[:-1] + h_tilde[1:])
        K_interface = self.vg.K_tilde(h_interface)

        dh_dxi = (h_tilde[1:] - h_tilde[:-1]) / self.dxi

        # Flux: q = -K * [(1/zb)*dh/dxi + 1]
        q = -K_interface * (dh_dxi / zb_tilde + 1.0)

        return q

    def _compute_residual(self, Se_new, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                          sink_tilde=None):
        """
        Compute residual for implicit time stepping.

        R = M * (Se_new - Se_old) / dt + F(Se_new) = 0

        Where F includes:
        - Flux divergence: (1/zb) * dq/dxi
        - Advection from moving boundary: -(xi/zb) * zb_dot * dSe/dxi
        - Sink term: S_tilde (root uptake)
        """
        n = self.n_nodes

        h_tilde = self.vg.h_from_Se(Se_new)

        h_tilde[-1] = h_surf_tilde  # surface (xi=0)
        h_tilde[0] = 0.0  # water table (xi=-1)

        q = self._compute_flux(h_tilde, zb_tilde)

        # Flux divergence: (1/zb) * dq/dxi
        # Using finite volume approach
        flux_div = np.zeros(n)
        flux_div[1:-1] = (q[1:] - q[:-1]) / (self.dxi * zb_tilde)
        flux_div[0] = (q[0] - 0) / (self.dxi * zb_tilde)  # assume no flux at bottom boundary
        flux_div[-1] = (0 - q[-1]) / (self.dxi * zb_tilde)  # surface flux

        # Advection from moving boundary: -(xi/zb) * zb_dot * dSe/dxi
        dSe_dxi = np.zeros(n)
        dSe_dxi[1:-1] = (Se_new[2:] - Se_new[:-2]) / (2 * self.dxi)  # central diff
        dSe_dxi[0] = (Se_new[1] - Se_new[0]) / self.dxi  # forward
        dSe_dxi[-1] = (Se_new[-1] - Se_new[-2]) / self.dxi  # backward

        advection = -(self.xi / zb_tilde) * zb_dot_tilde * dSe_dxi

        M = self._assemble_mass_matrix()

        # Residual: M*(Se_new - Se_old)/dt + flux_div + advection + sink = 0
        # sink > 0 means water removal (transpiration)
        R = M * (Se_new - Se_old) / dt_tilde + flux_div + advection

        if sink_tilde is not None:
            R += sink_tilde

        # Enforce BCs: Se at boundaries is fixed
        R[0] = Se_new[0] - 1.0  # water table: Se = 1
        R[-1] = Se_new[-1] - float(self.vg.Se(h_surf_tilde).squeeze())  # surface: Se from h_surf

        return R

    def _compute_jacobian(self, Se, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                          sink_tilde=None, t_tilde=None, sink_func=None):
        """
        Compute Jacobian for Newton iteration.

        Using numerical differentiation for simplicity.
        Semi-implicit: sink_tilde is fixed (from current Se), not recomputed for perturbations.
        This is more stable than fully implicit Jacobian.
        """
        n = self.n_nodes
        eps = 1e-8

        R0 = self._compute_residual(Se, Se, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde)

        J = np.zeros((n, n))
        for j in range(n):
            Se_pert = Se.copy()
            Se_pert[j] += eps
            # Semi-implicit: use same sink_tilde for all perturbations (more stable)
            R_pert = self._compute_residual(Se_pert, Se, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde)
            J[:, j] = (R_pert - R0) / eps

        return J

    def solve_timestep(self, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                       t_tilde=None, sink_func=None, max_iter=50, tol=1e-5):
        """
        Solve one time step using Newton iteration.

        Args:
            Se_old: effective saturation at previous time
            h_surf_tilde: surface pressure head (dimensionless)
            zb_tilde: water table depth (dimensionless)
            zb_dot_tilde: water table velocity (dimensionless)
            dt_tilde: time step (dimensionless)
            t_tilde: current time (dimensionless), needed for sink_func
            sink_func: callable sink_func(xi, t_tilde, zb_tilde, h_tilde) -> sink array
                       Evaluated implicitly using current h estimate each Newton iteration
            max_iter: max Newton iterations
            tol: convergence tolerance

        Returns:
            Se_new: effective saturation at new time
            converged: bool
        """
        Se = Se_old.copy()

        h_surf_tilde = float(np.asarray(h_surf_tilde).squeeze())
        zb_tilde = float(np.asarray(zb_tilde).squeeze())
        zb_dot_tilde = float(np.asarray(zb_dot_tilde).squeeze())
        dt_tilde = float(np.asarray(dt_tilde).squeeze())

        # Initial guess: apply BCs
        Se[0] = 1.0  # water table
        Se[-1] = float(self.vg.Se(h_surf_tilde).squeeze())  # surface

        # EXPLICIT sink: compute once using PREVIOUS timestep's h, keep fixed during Newton
        # This is more stable than implicit (recomputing sink each iteration)
        sink_tilde = None
        if sink_func is not None:
            h_old_tilde = self.vg.h_from_Se(Se_old)
            sink_tilde = sink_func(self.xi, t_tilde, zb_tilde, h_old_tilde)

        for it in range(max_iter):
            R = self._compute_residual(Se, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde)

            res_norm = np.max(np.abs(R[1:-1]))  # ignore BC nodes
            if res_norm < tol:
                return Se, True, it + 1, res_norm

            J = self._compute_jacobian(Se, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde,
                                       sink_tilde, t_tilde, sink_func)

            # Solve J * dSe = -R
            try:
                dSe = np.linalg.solve(J, -R)
            except np.linalg.LinAlgError:
                return Se, False, it + 1, res_norm

            alpha = 1.0
            for _ in range(10):
                Se_trial = Se + alpha * dSe
                Se_trial = np.clip(Se_trial, 1e-6, 1 - 1e-6)
                # Use same fixed sink for line search (explicit)
                R_trial = self._compute_residual(Se_trial, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde)
                if np.max(np.abs(R_trial[1:-1])) < res_norm:
                    Se = Se_trial
                    break
                alpha *= 0.5
            else:
                Se = Se + 0.1 * dSe
                Se = np.clip(Se, 1e-6, 1 - 1e-6)

        R_final = self._compute_residual(Se, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde)
        res_final = np.max(np.abs(R_final[1:-1]))
        return Se, False, max_iter, res_final

    def solve(self, times_tilde, zb_tilde_func, theta_surf_func, Se_initial=None,
              sink_func=None, verbose=False):
        """
        Solve transient Richards equation over time.

        Args:
            times_tilde: dimensionless time array
            zb_tilde_func: function zb_tilde(t_tilde) -> dimensionless water table depth
            theta_surf_func: function theta_surf(t_tilde) -> surface water content
            Se_initial: initial Se profile (default: linear interpolation)
            sink_func: function sink_func(xi, t_tilde, zb_tilde) -> sink at each node (dimensionless)
                       Returns array of length n_nodes. If None, no sink term.
            verbose: print progress

        Returns:
            dict with:
                xi: spatial coordinate [-1, 0]
                times_tilde: time array
                Se: Se[time, space] array
                h_tilde: h_tilde[time, space] array
                theta: theta[time, space] array
                zb_tilde: zb_tilde[time] array
                q_wt_tilde: flux at water table [time] array
        """
        n_times = len(times_tilde)
        n_nodes = self.n_nodes

        Se_out = np.zeros((n_times, n_nodes))
        h_out = np.zeros((n_times, n_nodes))
        zb_out = np.zeros(n_times)
        q_wt_out = np.zeros(n_times)
        n_iters = np.zeros(n_times, dtype=int)
        residuals = np.zeros(n_times)
        converged_flags = np.ones(n_times, dtype=bool)

        for i, t in enumerate(times_tilde):
            zb_out[i] = zb_tilde_func(t)

        # Compute zb_dot using finite differences
        zb_dot_out = np.zeros(n_times)
        zb_dot_out[1:-1] = (zb_out[2:] - zb_out[:-2]) / (times_tilde[2:] - times_tilde[:-2])
        zb_dot_out[0] = (zb_out[1] - zb_out[0]) / (times_tilde[1] - times_tilde[0])
        zb_dot_out[-1] = (zb_out[-1] - zb_out[-2]) / (times_tilde[-1] - times_tilde[-2])

        if Se_initial is None:
            # Linear interpolation from saturated at water table to surface value
            h_surf = float(self.vg.h_from_theta(theta_surf_func(times_tilde[0])).squeeze())
            Se_surf = float(self.vg.Se(h_surf).squeeze())
            Se_initial = np.linspace(1.0, Se_surf, n_nodes)

        Se_out[0] = Se_initial
        h_out[0] = self.vg.h_from_Se(Se_initial)
        h_out[0, 0] = 0.0  # water table BC

        # Compute initial flux at water table
        q0 = self._compute_flux(h_out[0], zb_out[0])
        q_wt_out[0] = q0[0]  # flux at first interface (near water table)

        if verbose:
            print(f"Time stepping: {n_times} steps")
            print(f"  Initial zb_tilde = {zb_out[0]:.4f}")
            print(f"  Initial Se range: [{Se_out[0].min():.4f}, {Se_out[0].max():.4f}]")

        for i in range(1, n_times):
            dt_tilde = times_tilde[i] - times_tilde[i-1]
            h_surf_tilde = float(self.vg.h_from_theta(theta_surf_func(times_tilde[i])).squeeze())

            # Pass sink_func to solve_timestep for implicit evaluation inside Newton loop
            Se_new, converged, n_it, res = self.solve_timestep(
                Se_out[i-1], h_surf_tilde, zb_out[i], zb_dot_out[i], dt_tilde,
                t_tilde=times_tilde[i], sink_func=sink_func
            )

            Se_out[i] = Se_new
            n_iters[i] = n_it
            residuals[i] = res
            converged_flags[i] = converged
            h_out[i] = self.vg.h_from_Se(Se_new)
            h_out[i, 0] = 0.0  # enforce water table BC

            q = self._compute_flux(h_out[i], zb_out[i])
            q_wt_out[i] = q[0]

            if verbose and i % max(1, n_times // 10) == 0:
                status = "conv" if converged else "FAIL"
                print(f"  t={times_tilde[i]:.2e}, zb={zb_out[i]:.4f}, "
                      f"Se=[{Se_new.min():.4f}, {Se_new.max():.4f}], {status}")

        return {
            'xi': self.xi,
            'times_tilde': times_tilde,
            'Se': Se_out,
            'h_tilde': h_out,
            'theta': self.vg.theta_r + self.vg.theta_star * Se_out,
            'zb_tilde': zb_out,
            'q_wt_tilde': q_wt_out,
            'n_iters': n_iters,
            'residuals': residuals,
            'converged': converged_flags,
        }


class TransientRichardsSolver:
    """
    High-level solver with dimensional input/output.

    Wraps TransientRichardsFEM with normalization.
    """

    def __init__(self, soil_params, L, n_nodes=51):
        """
        Args:
            soil_params: dict with theta_s, theta_r, alpha, n, Ks, l
            L: characteristic length scale [m]
            n_nodes: number of spatial nodes
        """
        self.theta_s = soil_params['theta_s']
        self.theta_r = soil_params['theta_r']
        self.alpha = soil_params['alpha']
        self.n = soil_params['n']
        self.Ks = soil_params['Ks']
        self.l = soil_params.get('l', 0.5)
        self.L = L

        self.theta_star = self.theta_s - self.theta_r
        self.alpha_tilde = self.alpha * L
        self.T = self.theta_star * L / self.Ks  # time scale [s]

        self.vg = VanGenuchtenNormalized(
            theta_s=self.theta_s,
            theta_r=self.theta_r,
            alpha_tilde=self.alpha_tilde,
            n=self.n,
            l=self.l
        )

        self.fem = TransientRichardsFEM(self.vg, n_nodes)

        print("="*60)
        print("Transient Richards FEM Solver")
        print("="*60)
        print(f"  L = {L:.2f} m")
        print(f"  T = {self.T:.2e} s ({self.T/86400:.2f} days)")
        print(f"  alpha_tilde = {self.alpha_tilde:.2f}")
        print(f"  theta_star = {self.theta_star:.3f}")
        print("="*60)

    def solve(self, times, zb_func, theta_surf_func, sink_func=None, verbose=False):
        """
        Solve transient Richards equation.

        Args:
            times: dimensional time array [s]
            zb_func: function zb(t) -> water table depth [m]
            theta_surf_func: function theta_surf(t) -> surface water content [-]
            sink_func: function sink(z, t) -> sink rate [1/s] at each depth (dimensional)
                       If None, no sink term.
            verbose: print progress

        Returns:
            dict with dimensional results:
                xi: spatial coordinate [-1, 0]
                times: time array [s]
                z: z[time, space] dimensional depth [m]
                Se: effective saturation [time, space]
                h: pressure head [time, space] [m]
                theta: water content [time, space]
                zb: water table depth [time] [m]
                q_wt: flux at water table [time] [m/s]
        """
        times_tilde = times / self.T

        def zb_tilde_func(t_tilde):
            return zb_func(t_tilde * self.T) / self.L

        def theta_surf_func_wrapped(t_tilde):
            return theta_surf_func(t_tilde * self.T)

        # Wrap sink function to dimensionless form
        sink_func_tilde = None
        if sink_func is not None:
            def sink_func_tilde(xi, t_tilde, zb_tilde, h_tilde):
                # Convert to dimensional: z = xi * zb_tilde * L, t = t_tilde * T, h = h_tilde * L
                z = xi * zb_tilde * self.L
                t = t_tilde * self.T
                h = h_tilde * self.L  # Convert dimensionless h to dimensional [m]
                # Sink in dimensional units [1/s], convert to dimensionless
                # S_tilde = S * T / theta_star
                S_dim = sink_func(z, t, h)
                return S_dim * self.T / self.theta_star

        result_tilde = self.fem.solve(times_tilde, zb_tilde_func, theta_surf_func_wrapped,
                                      sink_func=sink_func_tilde, verbose=verbose)

        n_times = len(times)
        n_nodes = self.fem.n_nodes

        # z[time, space] = xi * zb(t)
        z = np.zeros((n_times, n_nodes))
        for i in range(n_times):
            z[i] = result_tilde['xi'] * (result_tilde['zb_tilde'][i] * self.L)

        h = result_tilde['h_tilde'] * self.L

        # Set unphysical h values (< -1000 m) to NaN
        H_MIN = -1000.0  # threshold for unphysical h [m]
        h = np.where(h < H_MIN, np.nan, h)

        return {
            'xi': result_tilde['xi'],
            'times': times,
            'z': z,
            'Se': result_tilde['Se'],
            'h': h,
            'theta': result_tilde['theta'],
            'zb': result_tilde['zb_tilde'] * self.L,
            'q_wt': result_tilde['q_wt_tilde'] * self.Ks,
            'n_iters': result_tilde['n_iters'],
            'residuals': result_tilde['residuals'],
            'converged': result_tilde['converged'],
        }


def test_transient_fem():
    """Test the transient FEM solver."""
    print("="*60)
    print("Testing Transient Richards FEM")
    print("="*60)

    soil_params = {
        'theta_s': 0.4,
        'theta_r': 0.05,
        'alpha': 4.0,
        'n': 1.6,
        'Ks': 4e-7,
        'l': 0.5,
    }

    L = 4.0  # characteristic length [m]

    solver = TransientRichardsSolver(soil_params, L, n_nodes=51)

    # Test case: constant zb, oscillating surface moisture
    zb_initial = 2.5  # m

    def zb_func(t):
        return zb_initial  # constant water table

    def theta_surf_func(t):
        t_days = t / 86400
        return 0.25 + 0.05 * np.sin(2 * np.pi * t_days / 7)

    # Solve for 30 days
    times = np.linspace(0, 30 * 86400, 31)

    result = solver.solve(times, zb_func, theta_surf_func, verbose=True)

    print("\nResults:")
    print(f"  Time range: {times[0]/86400:.1f} to {times[-1]/86400:.1f} days")
    print(f"  zb range: {result['zb'].min():.3f} to {result['zb'].max():.3f} m")
    print(f"  Se range: {result['Se'].min():.4f} to {result['Se'].max():.4f}")
    print(f"  q_wt range: {result['q_wt'].min()*86400*1000:.4f} to {result['q_wt'].max()*86400*1000:.4f} mm/day")

    print("\nProfile at final time:")
    print("  z [m]      Se [-]     theta [-]   h [m]")
    print("-" * 50)
    for j in range(0, solver.fem.n_nodes, 10):
        print(f"  {result['z'][-1, j]:7.3f}   {result['Se'][-1, j]:.4f}     "
              f"{result['theta'][-1, j]:.4f}      {result['h'][-1, j]:.4f}")

    print("\nTransient FEM test complete")


if __name__ == '__main__':
    test_transient_fem()
