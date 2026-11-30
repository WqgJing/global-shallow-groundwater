"""
Groundwater recharge computation with SMAP surface soil moisture BC.

*** SURFACE BC: SMAP θ_surf (Dirichlet moisture BC) ***

Same transient FEM solver as recharge.py, but with surface Dirichlet BC
instead of Neumann (flux) BC.

Physics (identical to qfluxbc version):
    ∂θ/∂t = ∂/∂z[K(∂h/∂z + 1)] - S(z,t)     (Richards equation)

Boundary conditions:
    qfluxbc:  q(0,t) = qsurf(t)              (Neumann - prescribed flux)
    smapbc:   θ(0,t) = θ_smap(t)             (Dirichlet - prescribed moisture)

    Both:     h(-zb,t) = 0                   (Dirichlet - saturated at WT)

The recharge is extracted as the Darcy flux at the water table, same as qfluxbc.

Core function: compute_recharge_smap_bc(zb, theta_surf_obs, tp, soil_params, ...)
"""

import numpy as np
import torch
from typing import Dict, Optional, Union, Tuple, Callable

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fem.fem_pytorch import VanGenuchtenPyTorch
from fem.root_water_uptake import RootWaterUptakeTorch


class FEMSolverTransientSmapBC:
    """
    Transient FEM solver for Richards equation with surface Dirichlet BC.

    Same structure as ForwardSensitivitySolverPyTorch, but applies Dirichlet BC
    at the surface (prescribed θ_surf from SMAP) instead of Neumann BC (flux).
    """

    def __init__(
        self,
        soil_params: Dict[str, Union[float, np.ndarray]],
        L: float = 6.0,
        n_nodes: int = 101,
        device: str = 'cuda'
    ):
        self.L = L
        self.n_nodes = n_nodes
        self.device = device
        self.dxi = 1.0 / (n_nodes - 1)

        # Node positions in ξ space: [-1, 0]
        self.xi = torch.linspace(-1.0, 0.0, n_nodes, dtype=torch.float64, device=device)

        self.soil_params = soil_params

        self.theta_s = self._to_tensor(soil_params['theta_s'])
        self.theta_r = self._to_tensor(soil_params['theta_r'])
        self.alpha = self._to_tensor(soil_params['alpha'])
        self.n_vg = self._to_tensor(soil_params['n'])
        self.Ks = self._to_tensor(soil_params['Ks'])

        alpha_tilde = self.alpha * L
        self.vg = VanGenuchtenPyTorch(
            soil_params['theta_s'], soil_params['theta_r'],
            alpha_tilde, soil_params['n'], device=device
        )

        # Reference time scale T = L² / Ks (for nondimensionalization)
        self.T = L * L / self.Ks

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        elif isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float64, device=self.device)
        else:
            return torch.tensor(x, dtype=torch.float64, device=self.device)

    def theta_to_Se(self, theta: torch.Tensor) -> torch.Tensor:
        """Convert volumetric water content to effective saturation.

        IMPORTANT: Clamps theta to at least theta_r + epsilon to prevent
        negative or very small Se values that cause h to blow up.
        SMAP can report theta < theta_r in very dry deserts (e.g., 0.02 < 0.08).
        """
        theta_s = self.theta_s
        theta_r = self.theta_r

        if theta_s.dim() == 1 and theta.dim() > 1:
            theta_s = theta_s.view(-1, 1)
            theta_r = theta_r.view(-1, 1)

        # CRITICAL: Clamp theta to be at least theta_r + reasonable margin
        # This prevents Se from going negative or very small, which causes
        # extreme pressure gradients and numerical instability.
        # Minimum Se = 0.15 corresponds to moderately dry soil.
        # For very dry deserts (SMAP ~0.02), this represents the physical limit
        # of what the unsaturated flow model can resolve stably.
        theta_min = theta_r + 0.15 * (theta_s - theta_r)  # Se_min = 0.15
        theta_clamped = torch.clamp(theta, min=theta_min, max=theta_s - 1e-6)

        Se = (theta_clamped - theta_r) / (theta_s - theta_r)
        return torch.clamp(Se, min=0.15, max=0.99)

    def _assemble_mass_matrix_diag(self, batch_size: int) -> torch.Tensor:
        """Lumped mass matrix (diagonal)."""
        M = torch.zeros(batch_size, self.n_nodes, dtype=torch.float64, device=self.device)
        M[:, 0] = self.dxi / 2
        M[:, 1:-1] = self.dxi
        M[:, -1] = self.dxi / 2
        return M

    def _assemble_stiffness_matrix(
        self, K: torch.Tensor, zb_tilde: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble stiffness matrix as tridiagonal."""
        batch_size = K.shape[0]
        n = self.n_nodes

        K_elem = 0.5 * (K[:, :-1] + K[:, 1:])  # [batch, n-1]

        # Coefficient: K_elem / (zb² * dξ)
        zb2 = (zb_tilde ** 2).view(-1, 1)
        coef = K_elem / (zb2 * self.dxi)  # [batch, n-1]

        lower = torch.zeros(batch_size, n - 1, dtype=torch.float64, device=self.device)
        diag = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        upper = torch.zeros(batch_size, n - 1, dtype=torch.float64, device=self.device)

        lower[:, :] = -coef
        upper[:, :] = -coef
        diag[:, 0] = coef[:, 0]
        diag[:, 1:-1] = coef[:, :-1] + coef[:, 1:]
        diag[:, -1] = coef[:, -1]

        return lower, diag, upper

    def _assemble_advection_matrix(
        self, zb_tilde: torch.Tensor, zb_dot_tilde: torch.Tensor, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble advection matrix for moving boundary term."""
        n = self.n_nodes

        # Coefficient: -ξ * żb / zb
        coef = -self.xi.view(1, -1) * zb_dot_tilde.view(-1, 1) / zb_tilde.view(-1, 1)

        lower = torch.zeros(batch_size, n - 1, dtype=torch.float64, device=self.device)
        diag = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        upper = torch.zeros(batch_size, n - 1, dtype=torch.float64, device=self.device)

        for i in range(1, n - 1):
            c = coef[:, i]
            c_pos = torch.clamp(c, min=0)
            c_neg = torch.clamp(c, max=0)
            lower[:, i - 1] += -c_pos / self.dxi
            diag[:, i] += (c_pos - c_neg) / self.dxi
            upper[:, i] += c_neg / self.dxi

        return lower, diag, upper

    def _assemble_gravity_vector(
        self, K: torch.Tensor, zb_tilde: torch.Tensor
    ) -> torch.Tensor:
        """Assemble gravity term."""
        batch_size = K.shape[0]
        n = self.n_nodes

        K_elem = 0.5 * (K[:, :-1] + K[:, 1:])
        zb = zb_tilde.view(-1, 1)

        G = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        G[:, 0] = -K_elem[:, 0] / zb.squeeze()
        G[:, 1:-1] = (K_elem[:, 1:] - K_elem[:, :-1]) / zb
        G[:, -1] = K_elem[:, -1] / zb.squeeze()

        return G

    def _tridiag_matvec(
        self, lower: torch.Tensor, diag: torch.Tensor, upper: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """Tridiagonal matrix-vector product."""
        y = diag * x
        y[:, 1:] += lower * x[:, :-1]
        y[:, :-1] += upper * x[:, 1:]
        return y

    def _solve_tridiag(
        self, lower: torch.Tensor, diag: torch.Tensor, upper: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        """Solve tridiagonal system using Thomas algorithm."""
        batch_size = diag.shape[0]
        n = diag.shape[1]

        c_prime = torch.zeros(batch_size, n - 1, dtype=torch.float64, device=self.device)
        d_prime = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)

        c_prime[:, 0] = upper[:, 0] / diag[:, 0]
        d_prime[:, 0] = b[:, 0] / diag[:, 0]

        for i in range(1, n - 1):
            denom = diag[:, i] - lower[:, i - 1] * c_prime[:, i - 1]
            c_prime[:, i] = upper[:, i] / denom
            d_prime[:, i] = (b[:, i] - lower[:, i - 1] * d_prime[:, i - 1]) / denom

        denom = diag[:, -1] - lower[:, -1] * c_prime[:, -1]
        d_prime[:, -1] = (b[:, -1] - lower[:, -1] * d_prime[:, -2]) / denom

        x = torch.zeros_like(b)
        x[:, -1] = d_prime[:, -1]

        for i in range(n - 2, -1, -1):
            x[:, i] = d_prime[:, i] - c_prime[:, i] * x[:, i + 1]

        return x

    def _apply_dirichlet_bc(
        self, lower: torch.Tensor, diag: torch.Tensor, upper: torch.Tensor,
        b: torch.Tensor, node: int, value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Dirichlet BC with proper row AND column modification.

        For node `node` with BC value `value`:
        1. Row modification: set row to identity equation (1 * Se[node] = value)
        2. Column modification: move BC contribution to RHS for neighboring rows

        Without column modification, neighboring equations don't "see" the BC value,
        causing the interior to decouple from the boundary.
        """
        lower = lower.clone()
        diag = diag.clone()
        upper = upper.clone()
        b = b.clone()

        n = diag.shape[1]

        # Ensure value is properly shaped for broadcasting
        if value.dim() == 0:
            value = value.unsqueeze(0)
        value = value.view(-1)  # [batch]

        # === COLUMN MODIFICATION (must do BEFORE zeroing) ===
        # Move BC contribution from neighboring rows to RHS

        # Row (node-1) has upper[node-1] connecting to column `node`
        if node > 0:
            b[:, node - 1] -= upper[:, node - 1] * value

        # Row (node+1) has lower[node] connecting to column `node`
        if node < n - 1:
            b[:, node + 1] -= lower[:, node] * value

        # === ROW MODIFICATION ===
        # Zero out row connections (sub-diagonal and super-diagonal of row `node`)
        if node > 0:
            lower[:, node - 1] = 0  # row `node` connection to column node-1
        if node < n - 1:
            upper[:, node] = 0      # row `node` connection to column node+1

        # === COLUMN ZEROING ===
        # Zero out column connections from neighboring rows
        if node > 0:
            upper[:, node - 1] = 0  # row node-1 connection to column `node`
        if node < n - 1:
            lower[:, node] = 0      # row node+1 connection to column `node`

        # Set diagonal and RHS for BC equation
        diag[:, node] = 1.0
        b[:, node] = value

        return lower, diag, upper, b

    def _assemble_picard_system_smapbc(
        self,
        Se_k: torch.Tensor,
        Se_old: torch.Tensor,
        Se_surf: torch.Tensor,  # Surface Dirichlet BC value
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble Picard system with SURFACE DIRICHLET BC (not Neumann).

        Same as fem_pytorch._assemble_picard_system but WITHOUT the flux term
        at surface. Instead, Dirichlet BC is applied after assembly.
        """
        batch_size = Se_k.shape[0]
        n = self.n_nodes

        zb_tilde = zb_tilde.view(batch_size)
        zb_dot_tilde = zb_dot_tilde.view(batch_size)

        if isinstance(dt_tilde, (int, float)):
            dt_tilde = torch.tensor(dt_tilde, dtype=torch.float64, device=self.device)
        dt_tilde = dt_tilde.view(-1)
        if dt_tilde.shape[0] == 1:
            dt_tilde = dt_tilde.expand(batch_size)

        # Get h and K from current iterate
        h_k = self.vg.h_from_Se(Se_k)

        # CRITICAL FIX: Apply h BCs BEFORE computing K and flux!
        # The working solver (fem_transient.py) does this at lines 183-184.
        # Without this, the stiffness matrix doesn't "see" the boundary h values.
        h_k[:, 0] = 0.0  # Water table BC: h = 0 (saturated)

        # Surface BC: h from prescribed Se_surf
        h_surf = self.vg.h_from_Se(Se_surf.view(-1, 1)).squeeze(-1)  # [batch]
        h_k[:, -1] = h_surf  # Surface BC: h = h(Se_surf)

        # Clamp h to reasonable range to prevent numerical instability
        h_k = torch.clamp(h_k, min=-100.0, max=0.0)
        K_k = self.vg.K_tilde(h_k)

        # Capacity - use higher minimum to prevent 1/C from blowing up
        # For very dry soils (h=-100*L), dSe/dh can be ~1e-10 or smaller
        # Clamping to 1e-4 keeps inv_C < 10000, which is numerically stable
        C_k = self.vg.dSe_dh(h_k)
        C_k = torch.clamp(C_k, min=1e-4, max=10.0)

        M_diag = self._assemble_mass_matrix_diag(batch_size)

        A_lower, A_diag, A_upper = self._assemble_stiffness_matrix(K_k, zb_tilde)

        # Column scaling D = A @ diag(1/C)
        inv_C = 1.0 / C_k
        D_diag = A_diag * inv_C
        D_upper = A_upper * inv_C[:, 1:]
        D_lower = A_lower * inv_C[:, :-1]

        Cadv_lower, Cadv_diag, Cadv_upper = self._assemble_advection_matrix(
            zb_tilde, zb_dot_tilde, batch_size)

        G = self._assemble_gravity_vector(K_k, zb_tilde)

        M_over_dt = M_diag / dt_tilde.unsqueeze(1)
        sys_diag = D_diag + Cadv_diag + M_over_dt
        sys_lower = D_lower + Cadv_lower
        sys_upper = D_upper + Cadv_upper

        b_sys = M_over_dt * Se_old
        b_sys += self._tridiag_matvec(D_lower, D_diag, D_upper, Se_k)
        b_sys -= self._tridiag_matvec(A_lower, A_diag, A_upper, h_k)
        b_sys -= G

        if sink_tilde is not None:
            b_sys -= M_diag * sink_tilde

        # NOTE: NO surface flux term here (that's the difference from qfluxbc)
        # Instead, we apply Dirichlet BC at surface node

        return sys_lower, sys_diag, sys_upper, b_sys

    def _compute_residual_newton(
        self,
        Se: torch.Tensor,
        Se_old: torch.Tensor,
        h_surf_tilde: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute residual for Newton iteration (same approach as working solver).

        R = M * (Se - Se_old) / dt + flux_div + advection + sink = 0

        Key difference from Picard: h BCs are applied BEFORE computing flux.
        """
        batch_size = Se.shape[0]
        n = self.n_nodes

        h_tilde = self.vg.h_from_Se(Se)

        # Apply h BCs DIRECTLY (this is the key fix!)
        h_tilde[:, 0] = 0.0  # Water table: h = 0
        h_tilde[:, -1] = h_surf_tilde.view(-1)  # Surface: h = h_surf

        h_tilde = torch.clamp(h_tilde, min=-100.0, max=0.0)

        h_interface = 0.5 * (h_tilde[:, :-1] + h_tilde[:, 1:])  # [batch, n-1]
        K_interface = self.vg.K_tilde(h_interface)

        # Compute flux at interfaces: q = -K * [(1/zb)*dh/dxi + 1]
        dh_dxi = (h_tilde[:, 1:] - h_tilde[:, :-1]) / self.dxi  # [batch, n-1]
        zb = zb_tilde.view(-1, 1)
        q = -K_interface * (dh_dxi / zb + 1.0)  # [batch, n-1]

        # Flux divergence: (1/zb) * dq/dxi
        flux_div = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        flux_div[:, 1:-1] = (q[:, 1:] - q[:, :-1]) / (self.dxi * zb)
        flux_div[:, 0] = q[:, 0] / (self.dxi * zb.squeeze())  # At WT
        flux_div[:, -1] = -q[:, -1] / (self.dxi * zb.squeeze())  # At surface

        # Advection from moving boundary: -(xi/zb) * zb_dot * dSe/dxi
        dSe_dxi = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        dSe_dxi[:, 1:-1] = (Se[:, 2:] - Se[:, :-2]) / (2 * self.dxi)
        dSe_dxi[:, 0] = (Se[:, 1] - Se[:, 0]) / self.dxi
        dSe_dxi[:, -1] = (Se[:, -1] - Se[:, -2]) / self.dxi

        zb_dot = zb_dot_tilde.view(-1, 1)
        advection = -(self.xi.view(1, -1) / zb) * zb_dot * dSe_dxi

        # Mass matrix (lumped)
        M = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        M[:, 0] = self.dxi / 2
        M[:, 1:-1] = self.dxi
        M[:, -1] = self.dxi / 2

        dt = dt_tilde.view(-1, 1)
        R = M * (Se - Se_old) / dt + flux_div + advection

        if sink_tilde is not None:
            R += sink_tilde

        Se_surf_target = self.vg.Se(h_surf_tilde.view(-1, 1)).squeeze(-1)
        R[:, 0] = Se[:, 0] - 1.0  # WT: Se = 1
        R[:, -1] = Se[:, -1] - Se_surf_target  # Surface: Se = Se(h_surf)

        return R

    def solve_timestep_newton(
        self,
        Se_old: torch.Tensor,
        Se_surf: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-5,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Solve one timestep with Newton iteration and numerical Jacobian."""
        batch_size = Se_old.shape[0]
        n = self.n_nodes
        eps = 1e-8

        # Compute h_surf from Se_surf
        h_surf_tilde = self.vg.h_from_Se(Se_surf.view(-1, 1)).squeeze(-1)

        # Initial guess: linear interpolation
        Se = Se_old.clone()
        Se_surf_val = self.vg.Se(h_surf_tilde.view(-1, 1)).squeeze(-1)
        for i in range(n):
            weight = (self.xi[i] + 1.0)  # 0 at WT, 1 at surface
            Se[:, i] = (1.0 - weight) * 1.0 + weight * Se_surf_val

        converged = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for it in range(max_iter):
            R = self._compute_residual_newton(
                Se, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde
            )

            res_norm = torch.max(torch.abs(R[:, 1:-1]), dim=1)[0]  # Ignore BC nodes
            converged = res_norm < tol

            if converged.all():
                break

            # Compute Jacobian numerically (only for interior nodes, BCs are fixed)
            # For efficiency, use banded structure - only compute near-diagonal entries
            J = torch.zeros(batch_size, n, n, dtype=torch.float64, device=self.device)

            for j in range(n):
                Se_pert = Se.clone()
                Se_pert[:, j] += eps
                R_pert = self._compute_residual_newton(
                    Se_pert, Se_old, h_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde
                )
                J[:, :, j] = (R_pert - R) / eps

            # Solve J @ dSe = -R for each batch element
            dSe = torch.zeros_like(Se)
            for b in range(batch_size):
                try:
                    dSe[b] = torch.linalg.solve(J[b], -R[b])
                except:
                    dSe[b] = 0  # If solve fails, don't update

            # Line search (simple backtracking)
            alpha = 1.0
            Se_new = Se + alpha * dSe
            Se_new = torch.clamp(Se_new, min=0.01, max=1.0)
            Se_new[:, 0] = 1.0
            Se_new[:, -1] = Se_surf_val

            Se = Se_new

        return Se, converged, it + 1

    def solve_timestep_picard(
        self,
        Se_old: torch.Tensor,
        Se_surf: torch.Tensor,  # Surface Dirichlet BC
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-5,
        omega: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Solve one timestep with Picard iteration (DEPRECATED - use Newton)."""
        return self.solve_timestep_newton(
            Se_old, Se_surf, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde, max_iter, tol
        )

    def solve(
        self,
        times: np.ndarray,
        zb_array: np.ndarray,
        theta_surf_array: np.ndarray,
        sink_func: Optional[Callable] = None,
        max_iter: int = 50,
        tol: float = 1e-5,
        omega: float = 0.5,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Solve transient Richards equation with surface Dirichlet BC.

        Args:
            times: Time array [s], shape [n_times]
            zb_array: Water table depth [m], shape [batch, n_times]
            theta_surf_array: Surface soil moisture from SMAP [m³/m³], shape [batch, n_times]
            sink_func: Root water uptake function
            max_iter, tol, omega: Picard iteration parameters
            verbose: Print progress

        Returns:
            dict with recharge, theta_surf, Se, h, converged, etc.
        """
        times = torch.tensor(times, dtype=torch.float64, device=self.device)
        zb_array = torch.tensor(zb_array, dtype=torch.float64, device=self.device)
        theta_surf_array = torch.tensor(theta_surf_array, dtype=torch.float64, device=self.device)

        if zb_array.dim() == 1:
            zb_array = zb_array.unsqueeze(0)
        if theta_surf_array.dim() == 1:
            theta_surf_array = theta_surf_array.unsqueeze(0)

        batch_size = zb_array.shape[0]
        n_times = times.shape[0]
        n = self.n_nodes

        T_batch = self.T.view(-1) if self.T.dim() > 0 else self.T.expand(batch_size)
        times_tilde = times.unsqueeze(0) / T_batch.unsqueeze(1)  # [batch, n_times]
        zb_tilde_array = zb_array / self.L

        # Convert theta_surf to Se_surf
        Se_surf_array = self.theta_to_Se(theta_surf_array)

        Se_out = torch.zeros(batch_size, n_times, n, dtype=torch.float64, device=self.device)
        h_out = torch.zeros(batch_size, n_times, n, dtype=torch.float64, device=self.device)
        converged_out = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)
        zb_dot_out = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)

        # Initial condition: linear profile from Se=1 at WT to Se_surf at surface
        Se_init = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        for i in range(n):
            weight = (self.xi[i] + 1.0)  # 0 at ξ=-1, 1 at ξ=0
            Se_init[:, i] = (1.0 - weight) * 1.0 + weight * Se_surf_array[:, 0]
        Se_out[:, 0, :] = Se_init
        h_out[:, 0, :] = self.vg.h_from_Se(Se_init)
        h_out[:, 0, 0] = 0.0  # Enforce WT BC (h=0 at saturation)
        h_out[:, 0, :] = torch.clamp(h_out[:, 0, :], min=-100.0, max=0.0)

        # Compute zb_dot (time derivative of water table)
        for i in range(1, n_times):
            dt = times[i] - times[i - 1]
            zb_dot_out[:, i] = (zb_array[:, i] - zb_array[:, i - 1]) / dt
        zb_dot_out[:, 0] = zb_dot_out[:, 1]  # Copy for first step
        zb_dot_tilde = zb_dot_out * T_batch.unsqueeze(1) / self.L

        Ks_batch = self.Ks.view(-1, 1) if self.Ks.dim() > 0 else self.Ks.expand(batch_size, 1)

        for i in range(1, n_times):
            dt_tilde = times_tilde[:, i] - times_tilde[:, i - 1]

            sink_tilde = None
            if sink_func is not None:
                # Physical depth below surface: z = -xi * zb [m]
                # xi ∈ [-1, 0], so -xi ∈ [0, 1], z_depth ∈ [0, zb]
                zb_i = zb_array[:, i]  # [batch]
                z_depth = -self.xi.unsqueeze(0) * zb_i.unsqueeze(1)  # [batch, n_nodes]

                # Dimensional pressure head from previous timestep
                h_prev = self.vg.h_from_Se(Se_out[:, i - 1, :])
                h_dim = h_prev * self.L  # [batch, n_nodes]

                # Compute dimensional sink S [1/s]
                S_dim = sink_func.compute_sink(z_depth, i, h_dim)

                # Normalize: sink_tilde = S_dim * L / Ks
                sink_tilde = S_dim * self.L / Ks_batch

            Se_new, conv, n_iter = self.solve_timestep_picard(
                Se_out[:, i - 1, :],
                Se_surf_array[:, i],
                zb_tilde_array[:, i],
                zb_dot_tilde[:, i],
                dt_tilde,
                sink_tilde=sink_tilde,
                max_iter=max_iter,
                tol=tol,
                omega=omega,
            )

            Se_out[:, i, :] = Se_new
            h_out[:, i, :] = self.vg.h_from_Se(Se_new)
            h_out[:, i, 0] = 0.0  # Enforce WT BC (h=0 at saturation)
            # Clamp h to reasonable range for numerical stability
            h_out[:, i, :] = torch.clamp(h_out[:, i, :], min=-100.0, max=0.0)
            converged_out[:, i] = conv.float()

            if verbose and (i % 10 == 0 or i == n_times - 1):
                # Debug: verify BCs are correctly enforced
                Se_wt = Se_new[:, 0].mean().item()     # Should be 1.0
                Se_surf_actual = Se_new[:, -1].mean().item()  # Should match Se_surf_array[:, i]
                Se_surf_target = Se_surf_array[:, i].mean().item()
                print(f"  Timestep {i}/{n_times-1}, iter={n_iter}, conv={conv.float().mean():.1%}, "
                      f"Se[WT]={Se_wt:.4f}, Se[surf]={Se_surf_actual:.4f} (target={Se_surf_target:.4f})")

        theta_out = self.vg.theta(self.vg.h_from_Se(Se_out))

        # Surface theta (0-5cm average, ~top 5 nodes for 101-node mesh with L=12m)
        n_surf = max(1, int(0.05 / self.L * (n - 1)))
        theta_surf_out = theta_out[:, :, -n_surf:].mean(dim=2)

        return {
            'Se': Se_out,
            'h': h_out * self.L,  # Convert back to dimensional
            'theta': theta_out,
            'theta_surf': theta_surf_out,
            'zb': zb_array,
            'converged': converged_out,
        }


def _extract_bottom_flux(result, soil_params, n_nodes, L):
    """
    Extract Darcy flux at water table from FEM solution.

    For RECHARGE estimation, we need the flux AT THE WATER TABLE (bottom of domain).
    This is where water enters the saturated zone.

    Sign convention:
        q > 0: upward (exfiltration, capillary rise)
        q < 0: downward (recharge into aquifer)
    """
    h = result['h']
    Se = result['Se']
    zb = result['zb']

    if isinstance(h, torch.Tensor):
        h = h.cpu().numpy()
    if isinstance(Se, torch.Tensor):
        Se = Se.cpu().numpy()
    if isinstance(zb, torch.Tensor):
        zb = zb.cpu().numpy()

    Ks = np.atleast_1d(np.asarray(soil_params['Ks'], dtype=np.float64))
    n_vg = np.atleast_1d(np.asarray(soil_params['n'], dtype=np.float64))
    m = 1.0 - 1.0 / n_vg

    dxi = 1.0 / (n_nodes - 1)

    # RECHARGE = flux at WATER TABLE (node 0)
    # Use forward difference at WT boundary
    # dh/dz = (1/zb) * dh/dxi
    dh_dxi_wt = (h[:, :, 1] - h[:, :, 0]) / dxi  # [batch, n_times]

    # At WT, soil is saturated: Se = 1, K = Ks
    # (We enforce h[0] = 0 as BC, so Se[0] = 1)
    K_wt = Ks[:, None]  # Saturated conductivity at WT

    # Darcy flux: q = -K * (dh/dz + 1) = -K * ((1/zb)*dh/dξ + 1)
    # Positive = upward, Negative = downward (recharge)
    q_flux = -K_wt * (dh_dxi_wt / zb + 1.0)

    # Clamp to physically reasonable bounds (can't exceed Ks)
    Ks_max = Ks[:, None] * 1.0
    q_flux = np.clip(q_flux, -Ks_max, Ks_max)

    return q_flux


def compute_recharge_smap_bc(
    zb: np.ndarray,
    theta_surf_obs: np.ndarray,
    tp: np.ndarray,
    soil_params: Dict[str, Union[float, np.ndarray]],
    L: float = 6.0,
    n_nodes: int = 101,
    device: str = 'cuda',
    max_iter: int = 50,
    tol: float = 1e-5,
    omega: float = 0.5,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute groundwater recharge with SMAP surface moisture as BC.

    *** SURFACE BC: θ_surf from SMAP (Dirichlet) ***

    Full transient solve, same as qfluxbc version but with surface
    Dirichlet BC instead of Neumann BC.

    Parameters
    ----------
    zb : np.ndarray, shape [batch, n_times] or [n_times]
        Water table depth [m].
    theta_surf_obs : np.ndarray, shape [batch, n_times] or [n_times]
        Observed surface soil moisture from SMAP [m³/m³].
    tp : np.ndarray, shape [batch, n_times] or [n_times]
        Potential transpiration [mm/day].
    soil_params : dict
        Keys: 'theta_s', 'theta_r', 'alpha', 'n', 'Ks'.
    L : float
        Domain depth scale [m].
    n_nodes : int
        Number of FEM nodes.
    device : str
        'cuda' or 'cpu'.
    max_iter, tol, omega : Picard iteration parameters.
    verbose : bool
        Print progress.

    Returns
    -------
    dict with:
        'recharge' : np.ndarray [batch, n_times]
            Darcy flux at water table [m/s]. Positive = upward.
        'theta_surf' : np.ndarray [batch, n_times]
            Surface soil moisture (should be close to input).
        'converged' : np.ndarray [batch, n_times]
            Convergence flags.
        'times' : np.ndarray [n_times]
            Time array [s].
    """
    # Ensure 2D
    zb = np.atleast_2d(zb)
    theta_surf_obs = np.atleast_2d(theta_surf_obs)
    tp = np.atleast_2d(tp)

    batch_size = zb.shape[0]
    n_times = zb.shape[1]

    # Time array: daily timesteps
    times = np.arange(n_times) * 86400.0

    solver = FEMSolverTransientSmapBC(soil_params, L=L, n_nodes=n_nodes, device=device)

    root_uptake = RootWaterUptakeTorch(tp, device=device, Tp_units='mm/day')

    result = solver.solve(
        times, zb, theta_surf_obs,
        sink_func=root_uptake,
        max_iter=max_iter, tol=tol, omega=omega,
        verbose=verbose,
    )

    # Debug: check h values and FULL PROFILE
    if verbose:
        h = result['h']
        Se = result['Se']
        if isinstance(h, torch.Tensor):
            h_np = h.cpu().numpy()
        else:
            h_np = h
        if isinstance(Se, torch.Tensor):
            Se_np = Se.cpu().numpy()
        else:
            Se_np = Se

        zb_last = float(result['zb'][0, -1]) if hasattr(result['zb'], '__getitem__') else float(result['zb'])
        print(f"  DEBUG h values:")
        print(f"    h[0] (WT, should be 0): {h_np[0, -1, 0]:.4f} m")
        print(f"    h[1] (near WT): {h_np[0, -1, 1]:.4f} m")
        print(f"    h[-1] (surface): {h_np[0, -1, -1]:.4f} m")
        print(f"    h range: {h_np.min():.4f} to {h_np.max():.4f} m")
        print(f"    zb: {zb_last:.4f} m")

        # Print full h profile at last timestep
        print(f"\n  FULL h PROFILE (last timestep, zb={zb_last:.2f}m):")
        print(f"  {'Node':>4}  {'ξ':>6}  {'z[m]':>7}  {'h[m]':>9}  {'Se':>7}  {'h_eq[m]':>9}  {'dh/dz':>8}")
        n_prof = h_np.shape[2]
        dxi = 1.0 / (n_prof - 1)
        for i in range(0, n_prof, max(1, n_prof // 10)):  # ~10 points
            xi = -1.0 + i * dxi
            z = xi * zb_last
            h_eq = -(z + zb_last)  # Equilibrium h at this depth
            if i == 0:
                dh_dz = (h_np[0, -1, 1] - h_np[0, -1, 0]) / (dxi * zb_last)
            elif i == n_prof - 1:
                dh_dz = (h_np[0, -1, -1] - h_np[0, -1, -2]) / (dxi * zb_last)
            else:
                dh_dz = (h_np[0, -1, i+1] - h_np[0, -1, i-1]) / (2 * dxi * zb_last)
            print(f"  {i:4d}  {xi:6.3f}  {z:7.3f}  {h_np[0, -1, i]:9.4f}  {Se_np[0, -1, i]:7.4f}  {h_eq:9.4f}  {dh_dz:8.3f}")

    q_recharge = _extract_bottom_flux(result, soil_params, n_nodes, L)

    if verbose:
        print(f"  DEBUG recharge (at WT):")
        print(f"    q_recharge[0,:5]: {q_recharge[0, :5]}")
        print(f"    q_recharge range: {q_recharge.min():.6e} to {q_recharge.max():.6e} m/s")
        print(f"    q_recharge mean: {q_recharge.mean()*86400*1000:.2f} mm/day")

    theta_surf = result['theta_surf']
    if isinstance(theta_surf, torch.Tensor):
        theta_surf = theta_surf.cpu().numpy()
    converged = result['converged']
    if isinstance(converged, torch.Tensor):
        converged = converged.cpu().numpy()

    return {
        'recharge': q_recharge,
        'theta_surf': theta_surf,
        'converged': converged,
        'times': times,
    }
