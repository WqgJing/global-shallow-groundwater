"""
PyTorch GPU-Batched Transient Richards FEM Solver with Dirichlet Surface BC

This is a GPU port of fem_transient.py using the batching framework from fem_pytorch.py.

Key features:
- Batch dimension for running many simulations simultaneously
- GPU acceleration via PyTorch tensors
- Dirichlet BC at surface: theta_surf(t) prescribed
- Computes recharge flux at water table as output

Coordinate system:
    z positive upward, z=0 at surface, z=-zb at water table
    xi = z / zb(t)  maps moving domain to fixed [-1, 0]

Boundary conditions:
    xi = 0 (surface):   theta = theta_surf(t)  (Dirichlet, prescribed moisture)
    xi = -1 (water table): h = 0               (Dirichlet, saturated)

This solver is designed for computing groundwater recharge from SMAP observations:
    Given: theta_surf(t) from SMAP, zb (water table depth)
    Output: q_wt(t) recharge flux at water table

Author: Forward Sensitivity Library
Date: February 2026
"""

import torch
import numpy as np
from typing import Dict, Optional, Union, Tuple


class VanGenuchtenPyTorch:
    """
    Van Genuchten-Mualem hydraulic functions in PyTorch.

    Supports batched parameters for running multiple simulations with
    different soil types simultaneously.

    Parameters can be:
    - Scalar (same for all batches)
    - 1D tensor [batch] (different per batch)

    All methods accept [batch, n_nodes] tensors and return same shape.
    """

    def __init__(
        self,
        theta_s: Union[float, torch.Tensor],
        theta_r: Union[float, torch.Tensor],
        alpha_tilde: Union[float, torch.Tensor],
        n: Union[float, torch.Tensor],
        l: float = 0.5,
        device: str = 'cuda'
    ):
        """
        Initialize Van Genuchten parameters.

        Args:
            theta_s: Saturated water content [-] (scalar or [batch])
            theta_r: Residual water content [-] (scalar or [batch])
            alpha_tilde: Dimensionless alpha = alpha * L (scalar or [batch])
            n: Van Genuchten n parameter (scalar or [batch])
            l: Mualem tortuosity parameter (default 0.5)
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.l = l

        # Convert to tensors and ensure correct device
        self.theta_s = self._to_tensor(theta_s)
        self.theta_r = self._to_tensor(theta_r)
        self.alpha_tilde = self._to_tensor(alpha_tilde)
        self.n = self._to_tensor(n)

        self.m = 1.0 - 1.0 / self.n
        self.theta_star = self.theta_s - self.theta_r

    def _to_tensor(self, x: Union[float, torch.Tensor, np.ndarray]) -> torch.Tensor:
        """Convert input to tensor on correct device."""
        if isinstance(x, torch.Tensor):
            return x.to(dtype=torch.float64, device=self.device)
        elif isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float64, device=self.device)
        else:
            return torch.tensor(x, dtype=torch.float64, device=self.device)

    def _expand_param(self, param: torch.Tensor, target_shape: Tuple) -> torch.Tensor:
        """
        Expand parameter to match target shape for broadcasting.
        """
        if param.dim() == 0:
            return param
        elif param.dim() == 1 and len(target_shape) > 1:
            for _ in range(len(target_shape) - 1):
                param = param.unsqueeze(-1)
            return param
        return param

    def Se(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """Effective saturation from dimensionless pressure head."""
        alpha = self._expand_param(self.alpha_tilde, h_tilde.shape)
        n = self._expand_param(self.n, h_tilde.shape)
        m = self._expand_param(self.m, h_tilde.shape)

        Se = torch.ones_like(h_tilde)
        mask = h_tilde < 0
        if mask.any():
            ah = alpha * torch.abs(h_tilde)
            Se_unsaturated = torch.pow(1.0 + torch.pow(ah, n), -m)
            Se = torch.where(mask, Se_unsaturated, Se)

        Se = torch.clamp(Se, min=1e-10, max=1.0 - 1e-10)
        return Se

    def theta(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """Water content from dimensionless pressure head."""
        theta_r = self._expand_param(self.theta_r, h_tilde.shape)
        theta_star = self._expand_param(self.theta_star, h_tilde.shape)
        return theta_r + theta_star * self.Se(h_tilde)

    def Se_from_theta(self, theta: torch.Tensor) -> torch.Tensor:
        """Effective saturation from water content."""
        theta_r = self._expand_param(self.theta_r, theta.shape)
        theta_star = self._expand_param(self.theta_star, theta.shape)
        Se = (theta - theta_r) / theta_star
        return torch.clamp(Se, min=1e-10, max=1.0 - 1e-10)

    def h_from_Se(self, Se: torch.Tensor) -> torch.Tensor:
        """Dimensionless pressure head from effective saturation."""
        alpha = self._expand_param(self.alpha_tilde, Se.shape)
        n = self._expand_param(self.n, Se.shape)
        m = self._expand_param(self.m, Se.shape)

        Se = torch.clamp(Se, min=1e-10, max=1.0 - 1e-10)
        h_tilde = torch.zeros_like(Se)

        mask = Se < (1.0 - 1e-10)
        if mask.any():
            term1 = torch.pow(Se, -1.0 / m) - 1.0
            term1 = torch.clamp(term1, min=1e-20)
            term2 = torch.pow(term1, 1.0 / n)
            h_unsaturated = -(1.0 / alpha) * term2
            h_tilde = torch.where(mask, h_unsaturated, h_tilde)

        return h_tilde

    def h_from_theta(self, theta: torch.Tensor) -> torch.Tensor:
        """Dimensionless pressure head from water content."""
        Se = self.Se_from_theta(theta)
        return self.h_from_Se(Se)

    def K_tilde(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """Dimensionless relative hydraulic conductivity K/Ks."""
        m = self._expand_param(self.m, h_tilde.shape)
        Se = self.Se(h_tilde)
        Se_1m = torch.pow(Se, 1.0 / m)
        inner = torch.clamp(1.0 - torch.pow(1.0 - Se_1m, m), min=0.0, max=1.0)
        Kr = torch.pow(Se, self.l) * torch.pow(inner, 2.0)
        Kr = torch.clamp(Kr, min=1e-12, max=1.0)
        return Kr

    def dSe_dh(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """Derivative of effective saturation w.r.t. dimensionless head (capacity)."""
        alpha = self._expand_param(self.alpha_tilde, h_tilde.shape)
        n = self._expand_param(self.n, h_tilde.shape)
        m = self._expand_param(self.m, h_tilde.shape)

        C = torch.zeros_like(h_tilde)
        mask = h_tilde < 0
        if mask.any():
            ah = alpha * torch.abs(h_tilde)
            term1 = torch.pow(ah, n - 1.0)
            term2 = torch.pow(1.0 + torch.pow(ah, n), -(m + 1.0))
            C_unsaturated = alpha * m * n * term1 * term2
            C = torch.where(mask, C_unsaturated, C)

        return C


class TransientRichardsFEMPyTorch:
    """
    Batched Galerkin FEM solver for Richards equation with Dirichlet surface BC.

    Solves multiple simulations simultaneously on GPU.
    Uses Picard iteration with tridiagonal Thomas solver.

    Boundary conditions:
        xi = 0 (surface):   theta = theta_surf(t) → Se_surf  (Dirichlet)
        xi = -1 (water table): h = 0 → Se = 1               (Dirichlet)

    Shape conventions:
    - Batch dimension first: [batch, n_nodes]
    - Time is handled externally (loop over time steps)
    """

    def __init__(
        self,
        vg: VanGenuchtenPyTorch,
        n_nodes: int = 51,
        device: str = 'cuda',
        L: float = 8.0
    ):
        """
        Initialize FEM solver.

        Args:
            vg: Van Genuchten parameter object (batched)
            n_nodes: Number of spatial nodes
            device: 'cuda' or 'cpu'
            L: Physical domain depth [m]
        """
        self.vg = vg
        self.n_nodes = n_nodes
        self.device = device
        self.L = L

        # Fixed grid in xi coordinates: [-1, 0]
        self.xi = torch.linspace(-1.0, 0.0, n_nodes, dtype=torch.float64, device=device)
        self.dxi = self.xi[1] - self.xi[0]

    def _assemble_mass_matrix_diag(self, batch_size: int) -> torch.Tensor:
        """Assemble lumped mass matrix (diagonal)."""
        M = torch.ones(batch_size, self.n_nodes, dtype=torch.float64, device=self.device)
        M = M * self.dxi
        M[:, 0] = self.dxi / 2.0
        M[:, -1] = self.dxi / 2.0
        return M

    def _tridiag_solve(
        self,
        lower: torch.Tensor,
        diag: torch.Tensor,
        upper: torch.Tensor,
        rhs: torch.Tensor
    ) -> torch.Tensor:
        """
        Solve tridiagonal system using Thomas algorithm (batched).
        O(n) per system instead of O(n^3) for dense LU solve.
        """
        n = diag.shape[1]
        d = diag.clone()
        b = rhs.clone()

        for i in range(1, n):
            m = lower[:, i - 1] / d[:, i - 1]
            d[:, i] -= m * upper[:, i - 1]
            b[:, i] -= m * b[:, i - 1]

        x = torch.empty_like(rhs)
        x[:, n - 1] = b[:, n - 1] / d[:, n - 1]
        for i in range(n - 2, -1, -1):
            x[:, i] = (b[:, i] - upper[:, i] * x[:, i + 1]) / d[:, i]

        return x

    @staticmethod
    def _tridiag_matvec(
        lower: torch.Tensor,
        diag: torch.Tensor,
        upper: torch.Tensor,
        x: torch.Tensor
    ) -> torch.Tensor:
        """Tridiagonal matrix-vector product y = A @ x (batched)."""
        y = diag * x
        y[:, 1:] += lower * x[:, :-1]
        y[:, :-1] += upper * x[:, 1:]
        return y

    def _assemble_stiffness_matrix(
        self,
        K_nodes: torch.Tensor,
        zb_tilde: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble stiffness (diffusion) matrix as tridiagonal vectors.
        """
        batch_size = K_nodes.shape[0]
        n = self.n_nodes
        zb_tilde = zb_tilde.view(batch_size)

        K_elem = 0.5 * (K_nodes[:, :-1] + K_nodes[:, 1:])
        k_local = K_elem / (zb_tilde.unsqueeze(1) ** 2 * self.dxi)

        diag_main = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        diag_main[:, 0] = k_local[:, 0]
        diag_main[:, 1:-1] = k_local[:, :-1] + k_local[:, 1:]
        diag_main[:, -1] = k_local[:, -1]

        diag_off = -k_local
        return diag_off, diag_main, diag_off

    def _assemble_advection_matrix(
        self,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble advection matrix for moving boundary term.
        """
        n = self.n_nodes
        zb_tilde = zb_tilde.view(batch_size)
        zb_dot_tilde = zb_dot_tilde.view(batch_size)

        coeff = -(zb_dot_tilde / zb_tilde)
        xi_centers = 0.5 * (self.xi[:-1] + self.xi[1:])
        c_local = coeff.unsqueeze(1) * xi_centers.unsqueeze(0)

        diag_main = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        diag_main[:, 0] = -0.5 * c_local[:, 0]
        diag_main[:, 1:-1] = 0.5 * c_local[:, :-1] + (-0.5 * c_local[:, 1:])
        diag_main[:, -1] = 0.5 * c_local[:, -1]

        diag_upper = 0.5 * c_local
        diag_lower = -0.5 * c_local

        return diag_lower, diag_main, diag_upper

    def _assemble_gravity_vector(
        self,
        K_nodes: torch.Tensor,
        zb_tilde: torch.Tensor
    ) -> torch.Tensor:
        """Assemble gravity contribution to load vector."""
        batch_size = K_nodes.shape[0]
        n = self.n_nodes
        zb_tilde = zb_tilde.view(batch_size)

        K_elem = 0.5 * (K_nodes[:, :-1] + K_nodes[:, 1:])
        g_local = K_elem / zb_tilde.unsqueeze(1)

        G = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        G[:, 0] = -g_local[:, 0]
        G[:, 1:-1] = g_local[:, :-1] - g_local[:, 1:]
        G[:, -1] = g_local[:, -1]

        return G

    def _compute_flux_at_wt(
        self,
        h_tilde: torch.Tensor,
        zb_tilde: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute dimensionless flux at water table (recharge).

        q_tilde = -K_tilde * [(1/zb) * dh/dxi + 1]

        Positive q = upward (discharge), Negative q = downward (recharge)

        Args:
            h_tilde: Pressure head [batch, n_nodes]
            zb_tilde: Water table depth [batch]

        Returns:
            q_wt_tilde: Flux at water table [batch]
        """
        batch_size = h_tilde.shape[0]
        zb_tilde = zb_tilde.view(batch_size)

        # Interface between nodes 0 and 1 (near water table)
        h_interface = 0.5 * (h_tilde[:, 0] + h_tilde[:, 1])
        K_interface = self.vg.K_tilde(h_interface.unsqueeze(1)).squeeze(1)

        dh_dxi = (h_tilde[:, 1] - h_tilde[:, 0]) / self.dxi

        # Flux: q = -K * [(1/zb)*dh/dxi + 1]
        q_wt_tilde = -K_interface * (dh_dxi / zb_tilde + 1.0)

        return q_wt_tilde

    def _assemble_picard_system_dirichlet(
        self,
        Se_k: torch.Tensor,
        Se_old: torch.Tensor,
        Se_surf: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble the Picard linear system with Dirichlet BC at both ends.

        System: (M/dt + D + C_adv) * Se^{k+1} = RHS

        BCs applied after assembly:
        - Node 0 (water table): Se = 1
        - Node -1 (surface): Se = Se_surf

        Args:
            Se_k: Current iterate [batch, n_nodes]
            Se_old: Previous time step [batch, n_nodes]
            Se_surf: Surface effective saturation [batch]
            zb_tilde: Water table depth [batch]
            zb_dot_tilde: dz_b/dt [batch]
            dt_tilde: Time step [batch] or scalar
            sink_tilde: Sink term [batch, n_nodes] or None

        Returns:
            sys_lower, sys_diag, sys_upper, b_sys: Tridiagonal system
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
        h_k[:, 0] = 0.0  # Water table BC
        K_k = self.vg.K_tilde(h_k)

        # Capacity C = dSe/dh
        C_k = self.vg.dSe_dh(h_k)
        C_k = torch.clamp(C_k, min=1e-8)

        # Mass matrix (diagonal)
        M_diag = self._assemble_mass_matrix_diag(batch_size)

        # Stiffness matrix (tridiagonal)
        A_lower, A_diag, A_upper = self._assemble_stiffness_matrix(K_k, zb_tilde)

        # Column scaling D = A @ diag(1/C)
        inv_C = 1.0 / C_k
        D_diag = A_diag * inv_C
        D_upper = A_upper * inv_C[:, 1:]
        D_lower = A_lower * inv_C[:, :-1]

        # Advection matrix (tridiagonal)
        Cadv_lower, Cadv_diag, Cadv_upper = self._assemble_advection_matrix(
            zb_tilde, zb_dot_tilde, batch_size)

        G = self._assemble_gravity_vector(K_k, zb_tilde)

        # System matrix: M/dt + D + C_adv
        M_over_dt = M_diag / dt_tilde.unsqueeze(1)
        sys_diag = D_diag + Cadv_diag + M_over_dt
        sys_lower = D_lower + Cadv_lower
        sys_upper = D_upper + Cadv_upper

        # RHS: M/dt * Se_old + D @ Se_k - A @ h_k - G
        b_sys = M_over_dt * Se_old
        b_sys += self._tridiag_matvec(D_lower, D_diag, D_upper, Se_k)
        b_sys -= self._tridiag_matvec(A_lower, A_diag, A_upper, h_k)
        b_sys -= G

        if sink_tilde is not None:
            b_sys -= M_diag * sink_tilde

        # No surface flux term for Dirichlet BC (handled by BC enforcement)

        return sys_lower, sys_diag, sys_upper, b_sys

    def _apply_dirichlet_bc(
        self,
        lower: torch.Tensor,
        diag: torch.Tensor,
        upper: torch.Tensor,
        b: torch.Tensor,
        node: int,
        value: Union[float, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Dirichlet BC to tridiagonal system by row modification.
        """
        lower_mod = lower.clone()
        diag_mod = diag.clone()
        upper_mod = upper.clone()
        b_mod = b.clone()

        diag_mod[:, node] = 1.0
        if node > 0:
            lower_mod[:, node - 1] = 0.0
        if node < diag.shape[1] - 1:
            upper_mod[:, node] = 0.0

        if isinstance(value, torch.Tensor):
            b_mod[:, node] = value
        else:
            b_mod[:, node] = value

        return lower_mod, diag_mod, upper_mod, b_mod

    def solve_timestep_picard(
        self,
        Se_old: torch.Tensor,
        Se_surf: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: Union[float, torch.Tensor],
        sink_tilde: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Solve one time step using Picard iteration with Dirichlet BCs.

        Args:
            Se_old: Previous time step [batch, n_nodes]
            Se_surf: Surface effective saturation [batch]
            zb_tilde: Water table depth [batch]
            zb_dot_tilde: dz_b/dt [batch]
            dt_tilde: Time step (scalar or [batch])
            sink_tilde: Sink term [batch, n_nodes] or None
            max_iter: Maximum Picard iterations
            tol: Convergence tolerance
            omega: Under-relaxation factor

        Returns:
            Se_new: Solution [batch, n_nodes]
            converged: Convergence flag [batch]
            n_iters: Number of iterations [batch]
        """
        batch_size = Se_old.shape[0]

        Se_k = Se_old.clone()
        Se_k[:, 0] = 1.0  # Water table BC
        Se_k[:, -1] = Se_surf  # Surface BC

        converged = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        n_iters = torch.zeros(batch_size, dtype=torch.int32, device=self.device)

        for it in range(max_iter):
            sys_lower, sys_diag, sys_upper, b_sys = self._assemble_picard_system_dirichlet(
                Se_k, Se_old, Se_surf, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde
            )

            # Apply Dirichlet BC at water table (node 0, Se = 1)
            sys_lower, sys_diag, sys_upper, b_sys = self._apply_dirichlet_bc(
                sys_lower, sys_diag, sys_upper, b_sys, node=0, value=1.0
            )

            # Apply Dirichlet BC at surface (node -1, Se = Se_surf)
            sys_lower, sys_diag, sys_upper, b_sys = self._apply_dirichlet_bc(
                sys_lower, sys_diag, sys_upper, b_sys, node=self.n_nodes - 1, value=Se_surf
            )

            try:
                Se_new = self._tridiag_solve(sys_lower, sys_diag, sys_upper, b_sys)
            except RuntimeError:
                return Se_k, converged, n_iters

            Se_new = torch.clamp(Se_new, min=1e-6, max=1.0 - 1e-6)
            Se_new[:, 0] = 1.0
            Se_new[:, -1] = Se_surf

            delta_Se = torch.abs(Se_new - Se_k).max(dim=1).values

            newly_converged = (delta_Se < tol) & (~converged)
            n_iters[newly_converged] = it + 1
            converged = converged | (delta_Se < tol)

            Se_k = Se_k + omega * (Se_new - Se_k)
            Se_k = torch.clamp(Se_k, min=1e-6, max=1.0 - 1e-6)
            Se_k[:, 0] = 1.0
            Se_k[:, -1] = Se_surf

            if converged.all():
                break

        n_iters[~converged] = max_iter
        return Se_k, converged, n_iters

    def solve(
        self,
        times_tilde: torch.Tensor,
        zb_tilde_array: torch.Tensor,
        theta_surf_array: torch.Tensor,
        Se_initial: Optional[torch.Tensor] = None,
        sink_tilde_array: Optional[torch.Tensor] = None,
        sink_func: Optional[callable] = None,
        T_batch: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5,
        verbose: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Solve transient Richards equation with Dirichlet surface BC.

        Args:
            times_tilde: Dimensionless time array [n_times]
            zb_tilde_array: Water table depth [batch, n_times]
            theta_surf_array: Surface soil moisture [batch, n_times]
            Se_initial: Initial Se profile [batch, n_nodes] or None
            sink_tilde_array: Sink term [batch, n_times, n_nodes] or None
            sink_func: Callable(time_idx, h_tilde_prev) -> sink_tilde
            T_batch: Time scale per batch [batch]
            max_iter: Max Picard iterations per step
            tol: Convergence tolerance
            omega: Under-relaxation factor
            verbose: Print progress

        Returns:
            Dict with results including q_wt_tilde (recharge flux)
        """
        n_times = len(times_tilde)
        batch_size = zb_tilde_array.shape[0]
        n_nodes = self.n_nodes

        times_tilde = times_tilde.view(-1)

        Se_out = torch.zeros(batch_size, n_times, n_nodes, dtype=torch.float64, device=self.device)
        h_out = torch.zeros(batch_size, n_times, n_nodes, dtype=torch.float64, device=self.device)
        q_wt_out = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)
        n_iters_out = torch.zeros(batch_size, n_times, dtype=torch.int32, device=self.device)
        converged_out = torch.ones(batch_size, n_times, dtype=torch.bool, device=self.device)

        # Compute zb_dot
        zb_dot_out = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)
        if n_times > 1:
            dt_forward = times_tilde[2:] - times_tilde[:-2]
            dzb_forward = zb_tilde_array[:, 2:] - zb_tilde_array[:, :-2]
            zb_dot_out[:, 1:-1] = dzb_forward / dt_forward.unsqueeze(0)
            dt0 = times_tilde[1] - times_tilde[0]
            zb_dot_out[:, 0] = (zb_tilde_array[:, 1] - zb_tilde_array[:, 0]) / dt0
            dt_last = times_tilde[-1] - times_tilde[-2]
            zb_dot_out[:, -1] = (zb_tilde_array[:, -1] - zb_tilde_array[:, -2]) / dt_last

        # Convert theta_surf to Se_surf
        Se_surf_array = self.vg.Se_from_theta(theta_surf_array)

        if Se_initial is None:
            Se_surf_init = Se_surf_array[:, 0]
            Se_initial = torch.zeros(batch_size, n_nodes, dtype=torch.float64, device=self.device)
            for j in range(n_nodes):
                Se_initial[:, j] = 1.0 + (Se_surf_init - 1.0) * (j / (n_nodes - 1))

        Se_out[:, 0, :] = Se_initial
        h_out[:, 0, :] = self.vg.h_from_Se(Se_initial)
        h_out[:, 0, 0] = 0.0

        q_wt_out[:, 0] = self._compute_flux_at_wt(h_out[:, 0, :], zb_tilde_array[:, 0])

        if verbose:
            print(f"PyTorch Dirichlet FEM: {batch_size} batches, {n_times} steps, {n_nodes} nodes")
            print(f"  Device: {self.device}")

        for i in range(1, n_times):
            dt_tilde_base = times_tilde[i] - times_tilde[i - 1]

            if T_batch is not None:
                T_ref = T_batch[0] if T_batch.dim() > 0 else T_batch
                dt_tilde = dt_tilde_base * T_ref / T_batch
            else:
                dt_tilde = dt_tilde_base

            sink_tilde = None
            if sink_func is not None:
                sink_tilde = sink_func(i, h_out[:, i - 1, :])
            elif sink_tilde_array is not None:
                sink_tilde = sink_tilde_array[:, i, :]

            Se_new, converged, n_iter = self.solve_timestep_picard(
                Se_out[:, i - 1, :],
                Se_surf_array[:, i],
                zb_tilde_array[:, i],
                zb_dot_out[:, i],
                dt_tilde,
                sink_tilde=sink_tilde,
                max_iter=max_iter,
                tol=tol,
                omega=omega
            )

            Se_out[:, i, :] = Se_new
            n_iters_out[:, i] = n_iter
            converged_out[:, i] = converged
            h_out[:, i, :] = self.vg.h_from_Se(Se_new)
            h_out[:, i, 0] = 0.0

            # Compute flux at water table (recharge)
            q_wt_out[:, i] = self._compute_flux_at_wt(h_out[:, i, :], zb_tilde_array[:, i])

            if verbose and (i % max(1, n_times // 10) == 0):
                pct_conv = converged.float().mean().item() * 100
                avg_iter = n_iter.float().mean().item()
                print(f"  Step {i}/{n_times}: {pct_conv:.0f}% converged, avg iter={avg_iter:.1f}")

        theta_out = self.vg.theta(h_out)

        return {
            'xi': self.xi,
            'times_tilde': times_tilde,
            'Se': Se_out,
            'h_tilde': h_out,
            'theta': theta_out,
            'theta_surf': theta_surf_array,
            'zb_tilde': zb_tilde_array,
            'q_wt_tilde': q_wt_out,
            'n_iters': n_iters_out,
            'converged': converged_out,
        }


class TransientRichardsSolverPyTorch:
    """
    High-level batched solver with dimensional input/output.

    Wraps TransientRichardsFEMPyTorch with normalization.
    Designed for computing recharge from SMAP surface moisture observations.
    """

    def __init__(
        self,
        soil_params: Dict[str, Union[float, np.ndarray, torch.Tensor]],
        L: float,
        n_nodes: int = 51,
        device: str = 'cuda'
    ):
        """
        Initialize solver with soil parameters.

        Args:
            soil_params: Dict with keys 'theta_s', 'theta_r', 'alpha', 'n', 'Ks'
            L: Domain depth scale [m]
            n_nodes: Number of spatial nodes
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.L = L
        self.n_nodes = n_nodes

        self.theta_s = self._to_tensor(soil_params['theta_s'])
        self.theta_r = self._to_tensor(soil_params['theta_r'])
        self.alpha = self._to_tensor(soil_params['alpha'])
        self.n_vg = self._to_tensor(soil_params['n'])
        self.Ks = self._to_tensor(soil_params['Ks'])
        self.l = soil_params.get('l', 0.5)

        self.theta_star = self.theta_s - self.theta_r
        self.alpha_tilde = self.alpha * L
        self.T = self.theta_star * L / self.Ks

        self.vg = VanGenuchtenPyTorch(
            theta_s=self.theta_s,
            theta_r=self.theta_r,
            alpha_tilde=self.alpha_tilde,
            n=self.n_vg,
            l=self.l,
            device=device
        )

        self.fem = TransientRichardsFEMPyTorch(self.vg, n_nodes, device, L=L)

        self.soil_params = soil_params

    def _to_tensor(self, x: Union[float, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert input to tensor on correct device."""
        if isinstance(x, torch.Tensor):
            return x.to(dtype=torch.float64, device=self.device)
        elif isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float64, device=self.device)
        else:
            return torch.tensor(x, dtype=torch.float64, device=self.device)

    def _get_batch_size(self) -> int:
        """Determine batch size from soil parameters."""
        if self.theta_s.dim() == 0:
            return 1
        return self.theta_s.shape[0]

    def _expand_T_for_batch(self, batch_size: int) -> torch.Tensor:
        """Get time scale T for each batch element."""
        if self.T.dim() == 0:
            return self.T.expand(batch_size)
        return self.T

    def print_info(self):
        """Print solver information."""
        print("=" * 60)
        print("PyTorch Transient Richards FEM Solver (Dirichlet Surface BC)")
        print("=" * 60)
        print(f"  Device: {self.device}")
        print(f"  L = {self.L:.2f} m")
        print(f"  n_nodes = {self.n_nodes}")

        if self.T.dim() == 0:
            print(f"  T = {self.T.item():.2e} s ({self.T.item()/86400:.2f} days)")
            print(f"  alpha_tilde = {self.alpha_tilde.item():.2f}")
            print(f"  Ks = {self.Ks.item():.2e} m/s")
        else:
            batch_size = self.T.shape[0]
            print(f"  Batch size = {batch_size}")
            print(f"  T range = [{self.T.min().item():.2e}, {self.T.max().item():.2e}] s")
        print("=" * 60)

    def solve(
        self,
        times: Union[np.ndarray, torch.Tensor],
        zb_array: Union[np.ndarray, torch.Tensor],
        theta_surf_array: Union[np.ndarray, torch.Tensor],
        sink_func: Optional[object] = None,
        verbose: bool = False,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """
        Solve transient Richards equation with Dirichlet surface BC.

        Args:
            times: Dimensional time array [s], shape [n_times]
            zb_array: Water table depth [m], shape [batch, n_times]
            theta_surf_array: Surface soil moisture [-], shape [batch, n_times]
            sink_func: RootWaterUptakeTorch instance or similar
            verbose: Print progress
            max_iter: Max Picard iterations
            tol: Convergence tolerance
            omega: Under-relaxation factor

        Returns:
            Dict with dimensional results:
                - q_wt: Recharge flux at water table [m/s], [batch, n_times]
                - theta: Water content profile, [batch, n_times, n_nodes]
                - h: Pressure head [m], [batch, n_times, n_nodes]
                - converged: Convergence flags
        """
        times = self._to_tensor(times)
        zb_array = self._to_tensor(zb_array)
        theta_surf_array = self._to_tensor(theta_surf_array)

        # Ensure 2D arrays
        if zb_array.dim() == 1:
            zb_array = zb_array.unsqueeze(0)
        if theta_surf_array.dim() == 1:
            theta_surf_array = theta_surf_array.unsqueeze(0)

        batch_size = zb_array.shape[0]
        n_times = times.shape[0]

        # Get T for each batch element
        T_batch = self._expand_T_for_batch(batch_size)
        Ks_batch = self.Ks if self.Ks.dim() > 0 else self.Ks.expand(batch_size)

        T_ref = T_batch[0] if T_batch.dim() > 0 else T_batch
        times_tilde = times / T_ref
        zb_tilde_array = zb_array / self.L

        # Create dimensionless sink wrapper if sink_func provided
        sink_func_tilde = None
        if sink_func is not None:
            xi = self.fem.xi
            L = self.L
            Ks_batch_col = Ks_batch.unsqueeze(1)

            def sink_func_tilde(time_idx, h_tilde_prev):
                zb_i = zb_array[:, time_idx]
                z_depth = -xi.unsqueeze(0) * zb_i.unsqueeze(1)
                h_dim = h_tilde_prev * L
                S_dim = sink_func.compute_sink(z_depth, time_idx, h_dim)
                return S_dim * L / Ks_batch_col

        result_tilde = self.fem.solve(
            times_tilde, zb_tilde_array, theta_surf_array,
            sink_func=sink_func_tilde,
            T_batch=T_batch,
            max_iter=max_iter, tol=tol, omega=omega,
            verbose=verbose
        )

        h = result_tilde['h_tilde'] * self.L

        # q_wt dimensional: q_wt = q_wt_tilde * Ks
        q_wt = result_tilde['q_wt_tilde'] * Ks_batch.unsqueeze(1)

        z = torch.zeros(batch_size, n_times, self.n_nodes, dtype=torch.float64, device=self.device)
        xi = result_tilde['xi']
        for i in range(n_times):
            z[:, i, :] = xi.unsqueeze(0) * zb_array[:, i:i+1]

        return {
            'xi': result_tilde['xi'],
            'times': times,
            'z': z,
            'Se': result_tilde['Se'],
            'h': h,
            'theta': result_tilde['theta'],
            'theta_surf': theta_surf_array,
            'zb': zb_array,
            'q_wt': q_wt,
            'n_iters': result_tilde['n_iters'],
            'converged': result_tilde['converged'],
        }


def compute_recharge_batch(
    soil_params_list: list,
    L: float,
    times: np.ndarray,
    zb_array: np.ndarray,
    theta_surf_array: np.ndarray,
    n_nodes: int = 51,
    device: str = 'cuda',
    verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Compute groundwater recharge from SMAP surface moisture.

    Args:
        soil_params_list: List of soil param dicts, one per pixel
        L: Domain depth [m]
        times: Time array [s], shape [n_times]
        zb_array: Water table depths [m], shape [batch, n_times]
        theta_surf_array: Surface moisture from SMAP [-], shape [batch, n_times]
        n_nodes: Number of spatial nodes
        device: 'cuda' or 'cpu'
        verbose: Print progress

    Returns:
        Dict with numpy arrays:
            'q_wt': Recharge flux [m/s], [batch, n_times]
            'converged': Convergence flags [batch, n_times]
    """
    batch_size = len(soil_params_list)

    soil_params_batched = {
        'theta_s': np.array([sp['theta_s'] for sp in soil_params_list]),
        'theta_r': np.array([sp['theta_r'] for sp in soil_params_list]),
        'alpha': np.array([sp['alpha'] for sp in soil_params_list]),
        'n': np.array([sp['n'] for sp in soil_params_list]),
        'Ks': np.array([sp['Ks'] for sp in soil_params_list]),
        'l': soil_params_list[0].get('l', 0.5),
    }

    # Ensure 2D
    zb_array = np.atleast_2d(zb_array)
    theta_surf_array = np.atleast_2d(theta_surf_array)

    if zb_array.shape[0] == 1 and batch_size > 1:
        zb_array = np.tile(zb_array, (batch_size, 1))
    if theta_surf_array.shape[0] == 1 and batch_size > 1:
        theta_surf_array = np.tile(theta_surf_array, (batch_size, 1))

    solver = TransientRichardsSolverPyTorch(
        soil_params_batched, L, n_nodes, device
    )

    if verbose:
        solver.print_info()

    result = solver.solve(
        times, zb_array, theta_surf_array,
        verbose=verbose
    )

    return {
        'times': times,
        'zb': zb_array,
        'theta_surf': theta_surf_array,
        'q_wt': result['q_wt'].cpu().numpy(),
        'h': result['h'].cpu().numpy(),
        'theta': result['theta'].cpu().numpy(),
        'converged': result['converged'].cpu().numpy(),
        'n_iters': result['n_iters'].cpu().numpy(),
    }


if __name__ == '__main__':
    print("Testing PyTorch Transient Richards FEM Solver (Dirichlet Surface BC)")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Test 1: Single simulation
    print("\n--- Test 1: Single simulation ---")

    soil_params = {
        'theta_s': 0.43,
        'theta_r': 0.078,
        'alpha': 3.6,
        'n': 1.56,
        'Ks': 2.9e-6,
        'l': 0.5,
    }

    L = 5.0
    n_nodes = 51

    # 30 days, constant zb, oscillating surface moisture
    n_days = 30
    times = np.linspace(0, n_days * 86400, n_days + 1)
    zb = np.ones_like(times) * 2.0

    # Surface moisture: oscillating between 0.20 and 0.35
    theta_surf = 0.275 + 0.075 * np.sin(2 * np.pi * np.arange(len(times)) / 7)

    result = compute_recharge_batch(
        [soil_params], L, times,
        zb.reshape(1, -1),
        theta_surf.reshape(1, -1),
        n_nodes=n_nodes, device=device, verbose=True
    )

    print(f"\nResults:")
    print(f"  theta_surf range: [{theta_surf.min():.4f}, {theta_surf.max():.4f}]")
    print(f"  q_wt range: [{result['q_wt'][0].min()*86400*1000:.4f}, {result['q_wt'][0].max()*86400*1000:.4f}] mm/day")
    print(f"  Convergence: {result['converged'][0].sum()}/{len(result['converged'][0])}")

    # Test 2: Batched simulation (4 different soils)
    print("\n--- Test 2: Batched simulation (4 different soils) ---")

    soil_params_list = [
        {'theta_s': 0.43, 'theta_r': 0.045, 'alpha': 14.5, 'n': 2.68, 'Ks': 7.1e-5, 'l': 0.5},
        {'theta_s': 0.41, 'theta_r': 0.065, 'alpha': 7.5, 'n': 1.89, 'Ks': 1.2e-5, 'l': 0.5},
        {'theta_s': 0.43, 'theta_r': 0.078, 'alpha': 3.6, 'n': 1.56, 'Ks': 2.9e-6, 'l': 0.5},
        {'theta_s': 0.38, 'theta_r': 0.068, 'alpha': 0.8, 'n': 1.09, 'Ks': 5.6e-7, 'l': 0.5},
    ]

    batch_size = len(soil_params_list)
    zb_batch = np.tile(zb, (batch_size, 1))
    theta_surf_batch = np.tile(theta_surf, (batch_size, 1))

    result_batch = compute_recharge_batch(
        soil_params_list, L, times, zb_batch, theta_surf_batch,
        n_nodes=n_nodes, device=device, verbose=True
    )

    print(f"\nBatch results:")
    soil_names = ['Sand', 'Sandy loam', 'Loam', 'Clay']
    for i, name in enumerate(soil_names):
        q_range = f"[{result_batch['q_wt'][i].min()*86400*1000:.2f}, {result_batch['q_wt'][i].max()*86400*1000:.2f}]"
        conv_rate = result_batch['converged'][i].sum() / len(result_batch['converged'][i]) * 100
        print(f"  {name}: q_wt {q_range} mm/day, {conv_rate:.0f}% converged")

    print("\n" + "=" * 70)
    print("All tests completed!")
