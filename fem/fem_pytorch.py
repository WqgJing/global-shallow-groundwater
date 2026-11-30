"""
PyTorch GPU-Batched Forward Sensitivity FEM Solver for Richards Equation

This is a PyTorch port of fem_forward_sensitivity.py for GPU acceleration.
All physics and numerics are identical to the NumPy version.

Key features:
- Batch dimension for running many simulations simultaneously
- GPU acceleration via PyTorch tensors
- Vectorized matrix assembly (no Python loops over elements)

Coordinate system (same as NumPy version):
    z positive upward, z=0 at surface, z=-zb at water table
    xi = z / zb(t)  maps moving domain to fixed [-1, 0]

Sign convention for flux:
    q < 0 = downward = infiltration (rain)
    q > 0 = upward = evaporation (ET)

Boundary conditions:
    xi = 0 (surface):  q = q_surf(t)  (prescribed flux, Neumann)
    xi = -1 (water table): h = 0       (saturated, Dirichlet)

Batch convention:
    - First dimension is always batch: [batch, ...]
    - Soil parameters can be [batch] or scalar (broadcast)
    - State variables: [batch, n_nodes]
    - Matrices stored as tridiagonal: (lower[batch,n-1], diag[batch,n], upper[batch,n-1])
"""

import torch
import numpy as np
from typing import Callable, Dict, Optional, Union, Tuple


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
            return x.to(self.device)
        elif isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float64, device=self.device)
        else:
            return torch.tensor(x, dtype=torch.float64, device=self.device)

    def _expand_param(self, param: torch.Tensor, target_shape: Tuple) -> torch.Tensor:
        """
        Expand parameter to match target shape for broadcasting.

        If param is scalar or 1D [batch], expand to [batch, 1, 1, ...]
        to broadcast with [batch, n_nodes, ...] tensors.
        """
        if param.dim() == 0:
            # Scalar - no expansion needed, PyTorch will broadcast
            return param
        elif param.dim() == 1 and len(target_shape) > 1:
            # [batch] -> [batch, 1] or [batch, 1, 1] etc.
            for _ in range(len(target_shape) - 1):
                param = param.unsqueeze(-1)
            return param
        return param

    def Se(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """
        Effective saturation from dimensionless pressure head.

        Args:
            h_tilde: Dimensionless pressure head [batch, n_nodes]

        Returns:
            Se: Effective saturation [batch, n_nodes], range (0, 1)
        """
        alpha = self._expand_param(self.alpha_tilde, h_tilde.shape)
        n = self._expand_param(self.n, h_tilde.shape)
        m = self._expand_param(self.m, h_tilde.shape)

        # Se = 1 for h >= 0 (saturated)
        Se = torch.ones_like(h_tilde)

        # Se = (1 + (alpha * |h|)^n)^(-m) for h < 0
        mask = h_tilde < 0
        if mask.any():
            ah = alpha * torch.abs(h_tilde)
            Se_unsaturated = torch.pow(1.0 + torch.pow(ah, n), -m)
            Se = torch.where(mask, Se_unsaturated, Se)

        # Clip to valid range (avoid numerical issues)
        Se = torch.clamp(Se, min=1e-10, max=1.0 - 1e-10)

        return Se

    def theta(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """
        Water content from dimensionless pressure head.

        Args:
            h_tilde: Dimensionless pressure head [batch, n_nodes]

        Returns:
            theta: Volumetric water content [batch, n_nodes]
        """
        theta_r = self._expand_param(self.theta_r, h_tilde.shape)
        theta_star = self._expand_param(self.theta_star, h_tilde.shape)

        return theta_r + theta_star * self.Se(h_tilde)

    def h_from_Se(self, Se: torch.Tensor, h_min_tilde: float = -100.0) -> torch.Tensor:
        """
        Dimensionless pressure head from effective saturation.

        Inverse of Se(h) function.

        Args:
            Se: Effective saturation [batch, n_nodes]
            h_min_tilde: Minimum dimensionless h (default -100, = -100*L meters)
                         This prevents numerical instability from very dry conditions.

        Returns:
            h_tilde: Dimensionless pressure head [batch, n_nodes], clamped to [h_min_tilde, 0]
        """
        alpha = self._expand_param(self.alpha_tilde, Se.shape)
        n = self._expand_param(self.n, Se.shape)
        m = self._expand_param(self.m, Se.shape)

        # Clip Se to valid range - use higher minimum to prevent h blowup
        # Se=0.01 corresponds to extremely dry soil, adequate for any real scenario
        Se = torch.clamp(Se, min=0.01, max=1.0 - 1e-10)

        # h = 0 for Se = 1 (saturated)
        h_tilde = torch.zeros_like(Se)

        # h = -(1/alpha) * (Se^(-1/m) - 1)^(1/n) for Se < 1
        mask = Se < (1.0 - 1e-10)
        if mask.any():
            # Se^(-1/m) - 1
            term1 = torch.pow(Se, -1.0 / m) - 1.0
            term1 = torch.clamp(term1, min=1e-20)
            # (term1)^(1/n)
            term2 = torch.pow(term1, 1.0 / n)
            h_unsaturated = -(1.0 / alpha) * term2
            h_tilde = torch.where(mask, h_unsaturated, h_tilde)

        # CRITICAL: Clamp h to reasonable minimum to prevent numerical instability
        # h_min_tilde = -100 corresponds to about -1200m for L=12m, more than extreme enough
        h_tilde = torch.clamp(h_tilde, min=h_min_tilde, max=0.0)

        return h_tilde

    def h_from_theta(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Dimensionless pressure head from water content.

        Args:
            theta: Volumetric water content [batch, n_nodes]

        Returns:
            h_tilde: Dimensionless pressure head [batch, n_nodes]
        """
        theta_r = self._expand_param(self.theta_r, theta.shape)
        theta_star = self._expand_param(self.theta_star, theta.shape)

        Se = torch.clamp((theta - theta_r) / theta_star, min=1e-10, max=1.0 - 1e-10)
        return self.h_from_Se(Se)

    def K_tilde(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """
        Dimensionless relative hydraulic conductivity K/Ks.

        Uses Mualem model: Kr = Se^l * (1 - (1 - Se^(1/m))^m)^2

        Args:
            h_tilde: Dimensionless pressure head [batch, n_nodes]

        Returns:
            K_tilde: Relative conductivity [batch, n_nodes], range (0, 1)
        """
        m = self._expand_param(self.m, h_tilde.shape)

        Se = self.Se(h_tilde)

        # Se^(1/m)
        Se_1m = torch.pow(Se, 1.0 / m)

        # 1 - (1 - Se^(1/m))^m
        inner = torch.clamp(1.0 - torch.pow(1.0 - Se_1m, m), min=0.0, max=1.0)

        # Kr = Se^l * inner^2
        Kr = torch.pow(Se, self.l) * torch.pow(inner, 2.0)

        Kr = torch.clamp(Kr, min=1e-12, max=1.0)

        return Kr

    def dSe_dh(self, h_tilde: torch.Tensor) -> torch.Tensor:
        """
        Derivative of effective saturation w.r.t. dimensionless head (capacity).

        C = dSe/dh = alpha * m * n * (alpha*|h|)^(n-1) * (1 + (alpha*|h|)^n)^(-(m+1))

        Args:
            h_tilde: Dimensionless pressure head [batch, n_nodes]

        Returns:
            C: Capacity dSe/dh [batch, n_nodes]
        """
        alpha = self._expand_param(self.alpha_tilde, h_tilde.shape)
        n = self._expand_param(self.n, h_tilde.shape)
        m = self._expand_param(self.m, h_tilde.shape)

        # C = 0 for h >= 0
        C = torch.zeros_like(h_tilde)

        mask = h_tilde < 0
        if mask.any():
            ah = alpha * torch.abs(h_tilde)
            # (alpha*|h|)^(n-1)
            term1 = torch.pow(ah, n - 1.0)
            # (1 + (alpha*|h|)^n)^(-(m+1))
            term2 = torch.pow(1.0 + torch.pow(ah, n), -(m + 1.0))
            # C = alpha * m * n * term1 * term2
            C_unsaturated = alpha * m * n * term1 * term2
            C = torch.where(mask, C_unsaturated, C)

        return C


class ForwardSensitivityFEMPyTorch:
    """
    Batched Galerkin FEM solver for Richards equation in PyTorch.

    Solves multiple simulations simultaneously on GPU.
    All matrix assembly is fully vectorized (no Python loops).

    Shape conventions:
    - Batch dimension first: [batch, n_nodes]
    - Matrices: [batch, n_nodes, n_nodes]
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
            L: Physical domain depth [m] for theta_surf computation
        """
        self.vg = vg
        self.n_nodes = n_nodes
        self.device = device
        self.L = L

        self.xi = torch.linspace(-1.0, 0.0, n_nodes, dtype=torch.float64, device=device)
        self.dxi = self.xi[1] - self.xi[0]  # Uniform spacing

    def _assemble_mass_matrix_diag(self, batch_size: int) -> torch.Tensor:
        """
        Assemble lumped mass matrix (diagonal).

        Returns diagonal vector, not full matrix.

        Args:
            batch_size: Number of simulations in batch

        Returns:
            M_diag: [batch, n_nodes] diagonal of mass matrix
        """
        M = torch.ones(batch_size, self.n_nodes, dtype=torch.float64, device=self.device)
        M = M * self.dxi
        M[:, 0] = self.dxi / 2.0    # Half cell at water table
        M[:, -1] = self.dxi / 2.0   # Half cell at surface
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
        For n=101, batch=72000: ~200 batched vector ops vs 72K matrix solves.

        Args:
            lower: Sub-diagonal [batch, n-1] where lower[i] = A[i+1, i]
            diag: Main diagonal [batch, n]
            upper: Super-diagonal [batch, n-1] where upper[i] = A[i, i+1]
            rhs: Right-hand side [batch, n]

        Returns:
            x: Solution [batch, n]
        """
        n = diag.shape[1]

        # Clone to preserve inputs (modified during elimination)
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
        """
        Tridiagonal matrix-vector product y = A @ x (batched).

        Args:
            lower: Sub-diagonal [batch, n-1]
            diag: Main diagonal [batch, n]
            upper: Super-diagonal [batch, n-1]
            x: Vector [batch, n]

        Returns:
            y: Result [batch, n]
        """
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

        Diffusion term: ∫[(1/zb²) * K * (dv/dξ)(dh/dξ)] dξ

        Args:
            K_nodes: Conductivity at nodes [batch, n_nodes]
            zb_tilde: Water table depth [batch] or [batch, 1]

        Returns:
            lower: Sub-diagonal [batch, n-1] (A[i+1, i])
            diag:  Main diagonal [batch, n]
            upper: Super-diagonal [batch, n-1] (A[i, i+1])
        """
        batch_size = K_nodes.shape[0]
        n = self.n_nodes

        # Ensure zb_tilde is [batch] shaped
        zb_tilde = zb_tilde.view(batch_size)

        # Element conductivity (average of adjacent nodes)
        K_elem = 0.5 * (K_nodes[:, :-1] + K_nodes[:, 1:])  # [batch, n-1]

        # Local stiffness coefficient: k_local = K_elem / (zb^2 * dxi)
        k_local = K_elem / (zb_tilde.unsqueeze(1) ** 2 * self.dxi)  # [batch, n-1]

        # Main diagonal: sum of contributions from adjacent elements
        diag_main = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        diag_main[:, 0] = k_local[:, 0]
        diag_main[:, 1:-1] = k_local[:, :-1] + k_local[:, 1:]
        diag_main[:, -1] = k_local[:, -1]

        # Off-diagonals: -k_local (symmetric)
        diag_off = -k_local  # [batch, n-1]

        return diag_off, diag_main, diag_off

    def _assemble_advection_matrix(
        self,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble advection matrix for moving boundary term as tridiagonal vectors.

        Advection term: -∫[v * (ξ/zb) * żb * (dSe/dξ)] dξ

        Args:
            zb_tilde: Water table depth [batch]
            zb_dot_tilde: Time derivative of zb [batch]
            batch_size: Number of simulations

        Returns:
            lower: Sub-diagonal [batch, n-1]
            diag:  Main diagonal [batch, n]
            upper: Super-diagonal [batch, n-1]
        """
        n = self.n_nodes

        zb_tilde = zb_tilde.view(batch_size)
        zb_dot_tilde = zb_dot_tilde.view(batch_size)

        # Coefficient: -(zb_dot / zb)
        coeff = -(zb_dot_tilde / zb_tilde)  # [batch]

        xi_centers = 0.5 * (self.xi[:-1] + self.xi[1:])  # [n-1]

        # c_local = coeff * xi_center for each element
        c_local = coeff.unsqueeze(1) * xi_centers.unsqueeze(0)  # [batch, n-1]

        diag_main = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)
        diag_main[:, 0] = -0.5 * c_local[:, 0]
        diag_main[:, 1:-1] = 0.5 * c_local[:, :-1] + (-0.5 * c_local[:, 1:])
        diag_main[:, -1] = 0.5 * c_local[:, -1]

        diag_upper = 0.5 * c_local     # [batch, n-1]
        diag_lower = -0.5 * c_local    # [batch, n-1]

        return diag_lower, diag_main, diag_upper

    def _assemble_gravity_vector(
        self,
        K_nodes: torch.Tensor,
        zb_tilde: torch.Tensor
    ) -> torch.Tensor:
        """
        Assemble gravity contribution to load vector - fully vectorized.

        Gravity term: ∫[(1/zb) * K * (dv/dξ)] dξ

        For element e: G[i] -= K_elem/zb, G[i+1] += K_elem/zb

        Args:
            K_nodes: Conductivity at nodes [batch, n_nodes]
            zb_tilde: Water table depth [batch]

        Returns:
            G: Gravity vector [batch, n_nodes]
        """
        batch_size = K_nodes.shape[0]
        n = self.n_nodes

        zb_tilde = zb_tilde.view(batch_size)

        K_elem = 0.5 * (K_nodes[:, :-1] + K_nodes[:, 1:])  # [batch, n-1]

        # g_local = K_elem / zb
        g_local = K_elem / zb_tilde.unsqueeze(1)  # [batch, n-1]

        # Assemble: G[i] -= g_local, G[i+1] += g_local
        G = torch.zeros(batch_size, n, dtype=torch.float64, device=self.device)

        # Node 0: only contribution from element 0
        G[:, 0] = -g_local[:, 0]

        # Interior nodes: contributions from two elements
        G[:, 1:-1] = g_local[:, :-1] - g_local[:, 1:]

        # Node n-1: only contribution from element n-2
        G[:, -1] = g_local[:, -1]

        return G

    def _assemble_picard_system(
        self,
        Se_k: torch.Tensor,
        Se_old: torch.Tensor,
        q_surf_tilde: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: torch.Tensor,
        sink_tilde: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble the Picard linear system with flux BC - tridiagonal.

        System: (M/dt + D + C_adv) * Se^{k+1} = RHS

        Args:
            Se_k: Current iterate [batch, n_nodes]
            Se_old: Previous time step [batch, n_nodes]
            q_surf_tilde: Surface flux [batch]
            zb_tilde: Water table depth [batch]
            zb_dot_tilde: dz_b/dt [batch]
            dt_tilde: Time step [batch] or scalar
            sink_tilde: Sink term [batch, n_nodes] or None

        Returns:
            sys_lower: Sub-diagonal [batch, n-1]
            sys_diag:  Main diagonal [batch, n]
            sys_upper: Super-diagonal [batch, n-1]
            b_sys: RHS vector [batch, n]
        """
        batch_size = Se_k.shape[0]
        n = self.n_nodes

        zb_tilde = zb_tilde.view(batch_size)
        zb_dot_tilde = zb_dot_tilde.view(batch_size)
        q_surf_tilde = q_surf_tilde.view(batch_size)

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
        M_diag = self._assemble_mass_matrix_diag(batch_size)  # [batch, n]

        # Stiffness matrix (tridiagonal)
        A_lower, A_diag, A_upper = self._assemble_stiffness_matrix(K_k, zb_tilde)

        # Column scaling D = A @ diag(1/C): converts stiffness to Se coordinates
        # D_diag[i] = A_diag[i] / C[i]           (column i)
        # D_upper[i] = A_upper[i] / C[i+1]       (column i+1)
        # D_lower[i] = A_lower[i] / C[i]         (column i)
        inv_C = 1.0 / C_k  # [batch, n]
        D_diag = A_diag * inv_C                   # [batch, n]
        D_upper = A_upper * inv_C[:, 1:]          # [batch, n-1]
        D_lower = A_lower * inv_C[:, :-1]         # [batch, n-1]

        # Advection matrix (tridiagonal)
        Cadv_lower, Cadv_diag, Cadv_upper = self._assemble_advection_matrix(
            zb_tilde, zb_dot_tilde, batch_size)

        G = self._assemble_gravity_vector(K_k, zb_tilde)  # [batch, n]

        # System matrix: M/dt + D + C_adv (tridiagonal)
        M_over_dt = M_diag / dt_tilde.unsqueeze(1)  # [batch, n]
        sys_diag = D_diag + Cadv_diag + M_over_dt   # [batch, n]
        sys_lower = D_lower + Cadv_lower             # [batch, n-1]
        sys_upper = D_upper + Cadv_upper             # [batch, n-1]

        # RHS: M/dt * Se_old + D @ Se_k - A @ h_k - G
        b_sys = M_over_dt * Se_old
        b_sys += self._tridiag_matvec(D_lower, D_diag, D_upper, Se_k)
        b_sys -= self._tridiag_matvec(A_lower, A_diag, A_upper, h_k)
        b_sys -= G

        if sink_tilde is not None:
            b_sys -= M_diag * sink_tilde

        # Surface flux BC: add -q_surf/zb to RHS at surface node
        b_sys[:, -1] -= q_surf_tilde / zb_tilde

        return sys_lower, sys_diag, sys_upper, b_sys

    def _apply_dirichlet_bc(
        self,
        lower: torch.Tensor,
        diag: torch.Tensor,
        upper: torch.Tensor,
        b: torch.Tensor,
        node: int,
        value: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Dirichlet BC to tridiagonal system by row modification.

        Args:
            lower: Sub-diagonal [batch, n-1]
            diag: Main diagonal [batch, n]
            upper: Super-diagonal [batch, n-1]
            b: RHS vector [batch, n]
            node: Node index for BC
            value: BC value

        Returns:
            lower_mod, diag_mod, upper_mod, b_mod
        """
        lower_mod = lower.clone()
        diag_mod = diag.clone()
        upper_mod = upper.clone()
        b_mod = b.clone()

        # Set diagonal to 1, zero off-diagonals in this row
        diag_mod[:, node] = 1.0
        if node > 0:
            lower_mod[:, node - 1] = 0.0   # A[node, node-1]
        if node < diag.shape[1] - 1:
            upper_mod[:, node] = 0.0        # A[node, node+1]

        b_mod[:, node] = value

        return lower_mod, diag_mod, upper_mod, b_mod

    def solve_timestep_picard(
        self,
        Se_old: torch.Tensor,
        q_surf_tilde: torch.Tensor,
        zb_tilde: torch.Tensor,
        zb_dot_tilde: torch.Tensor,
        dt_tilde: Union[float, torch.Tensor],
        sink_tilde: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Solve one time step using Picard iteration with tridiagonal Thomas solver.

        Uses O(n) Thomas algorithm instead of O(n^3) dense LU factorization.
        All batches run same number of iterations for simplicity.

        Args:
            Se_old: Previous time step [batch, n_nodes]
            q_surf_tilde: Surface flux [batch]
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

        converged = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        n_iters = torch.zeros(batch_size, dtype=torch.int32, device=self.device)

        for it in range(max_iter):
            sys_lower, sys_diag, sys_upper, b_sys = self._assemble_picard_system(
                Se_k, Se_old, q_surf_tilde, zb_tilde, zb_dot_tilde, dt_tilde, sink_tilde
            )

            # Apply Dirichlet BC at water table (node 0, Se = 1)
            sys_lower, sys_diag, sys_upper, b_sys = self._apply_dirichlet_bc(
                sys_lower, sys_diag, sys_upper, b_sys, node=0, value=1.0
            )

            # Solve tridiagonal system using Thomas algorithm: O(n) per batch
            try:
                Se_new = self._tridiag_solve(sys_lower, sys_diag, sys_upper, b_sys)
            except RuntimeError:
                # Singular system - return current iterate
                return Se_k, converged, n_iters

            Se_new = torch.clamp(Se_new, min=1e-6, max=1.0 - 1e-6)
            Se_new[:, 0] = 1.0  # Enforce water table BC

            # Check convergence (max change in Se)
            delta_Se = torch.abs(Se_new - Se_k).max(dim=1).values  # [batch]

            newly_converged = (delta_Se < tol) & (~converged)
            n_iters[newly_converged] = it + 1
            converged = converged | (delta_Se < tol)

            Se_k = Se_k + omega * (Se_new - Se_k)
            Se_k = torch.clamp(Se_k, min=1e-6, max=1.0 - 1e-6)
            Se_k[:, 0] = 1.0

            if converged.all():
                break

        # For non-converged batches, set n_iters to max_iter
        n_iters[~converged] = max_iter

        return Se_k, converged, n_iters

    def solve(
        self,
        times_tilde: torch.Tensor,
        zb_tilde_array: torch.Tensor,
        q_surf_tilde_array: torch.Tensor,
        Se_initial: Optional[torch.Tensor] = None,
        sink_tilde_array: Optional[torch.Tensor] = None,
        sink_func: Optional[Callable] = None,
        T_batch: Optional[torch.Tensor] = None,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5,
        verbose: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Solve transient Richards equation - batched over multiple simulations.

        Time stepping is sequential (each step depends on previous).
        Batching is over different simulations (different zb, q_surf, soil).

        Args:
            times_tilde: Dimensionless time array [n_times] (using reference T)
            zb_tilde_array: Water table depth [batch, n_times]
            q_surf_tilde_array: Surface flux [batch, n_times]
            Se_initial: Initial Se profile [batch, n_nodes] or None
            sink_tilde_array: Sink term [batch, n_times, n_nodes] or None
            sink_func: Callable(time_idx, h_tilde_prev) -> sink_tilde [batch, n_nodes]
                      Computes dimensionless sink at each timestep using previous h.
                      Takes priority over sink_tilde_array if both provided.
            T_batch: Time scale per batch [batch] - used for per-batch dt normalization
                    If provided, dt_tilde = dt * T_ref / T_batch for each batch
            max_iter: Max Picard iterations per step
            tol: Convergence tolerance
            omega: Under-relaxation factor
            verbose: Print progress

        Returns:
            Dict with results (all torch tensors)
        """
        n_times = len(times_tilde)
        batch_size = zb_tilde_array.shape[0]
        n_nodes = self.n_nodes

        # Ensure times is 1D
        times_tilde = times_tilde.view(-1)

        Se_out = torch.zeros(batch_size, n_times, n_nodes, dtype=torch.float64, device=self.device)
        h_out = torch.zeros(batch_size, n_times, n_nodes, dtype=torch.float64, device=self.device)
        n_iters_out = torch.zeros(batch_size, n_times, dtype=torch.int32, device=self.device)
        converged_out = torch.ones(batch_size, n_times, dtype=torch.bool, device=self.device)

        # Compute zb_dot (time derivative of zb)
        zb_dot_out = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)
        if n_times > 1:
            dt_forward = times_tilde[2:] - times_tilde[:-2]
            dzb_forward = zb_tilde_array[:, 2:] - zb_tilde_array[:, :-2]
            zb_dot_out[:, 1:-1] = dzb_forward / dt_forward.unsqueeze(0)

            dt0 = times_tilde[1] - times_tilde[0]
            zb_dot_out[:, 0] = (zb_tilde_array[:, 1] - zb_tilde_array[:, 0]) / dt0

            dt_last = times_tilde[-1] - times_tilde[-2]
            zb_dot_out[:, -1] = (zb_tilde_array[:, -1] - zb_tilde_array[:, -2]) / dt_last

        if Se_initial is None:
            # Linear profile from 1.0 (water table) to 0.5 (surface)
            Se_initial = torch.linspace(1.0, 0.5, n_nodes, dtype=torch.float64, device=self.device)
            Se_initial = Se_initial.unsqueeze(0).expand(batch_size, -1).clone()

        Se_out[:, 0, :] = Se_initial
        h_out[:, 0, :] = self.vg.h_from_Se(Se_initial)
        h_out[:, 0, 0] = 0.0  # Water table BC

        if verbose:
            print(f"PyTorch FEM: {batch_size} batches, {n_times} steps, {n_nodes} nodes")
            print(f"  Device: {self.device}")

        for i in range(1, n_times):
            # Compute per-batch dt_tilde
            dt_tilde_base = times_tilde[i] - times_tilde[i - 1]

            if T_batch is not None:
                # T_batch is time scale per batch [batch]
                # times_tilde was normalized by T_ref (first batch)
                # For batch b: true_dt_tilde = dt_tilde_base * T_ref / T_batch[b]
                # Since T = theta_star * L / Ks, and T_ref = T_batch[0]:
                # dt_tilde_batch = dt_tilde_base * T_batch[0] / T_batch  # [batch]
                T_ref = T_batch[0] if T_batch.dim() > 0 else T_batch
                dt_tilde = dt_tilde_base * T_ref / T_batch  # [batch]
            else:
                dt_tilde = dt_tilde_base

            # Get sink term for this time step
            sink_tilde = None
            if sink_func is not None:
                # Compute sink on-the-fly using previous timestep's h (explicit)
                sink_tilde = sink_func(i, h_out[:, i - 1, :])
            elif sink_tilde_array is not None:
                sink_tilde = sink_tilde_array[:, i, :]

            Se_new, converged, n_iter = self.solve_timestep_picard(
                Se_out[:, i - 1, :],
                q_surf_tilde_array[:, i],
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
            h_out[:, i, 0] = 0.0  # Water table BC

            if verbose and (i % max(1, n_times // 10) == 0):
                pct_conv = converged.float().mean().item() * 100
                avg_iter = n_iter.float().mean().item()
                print(f"  Step {i}/{n_times}: {pct_conv:.0f}% converged, avg iter={avg_iter:.1f}")

        theta_out = self.vg.theta(h_out)

        # Compute 0-5cm layer average (SMAP sensing depth)
        # Per-batch: each batch element has different zb, so different physical spacing.
        # Node n-1 = surface (xi=0), node 0 = water table (xi=-1).
        # Depth from surface for node j: (n-1-j) * dxi * zb_phys
        dxi = 1.0 / (n_nodes - 1)

        # Pre-compute node distances from surface (reversed index)
        # k_from_surface[j] = n-1-j: how many nodes below the surface
        k_from_surface = torch.arange(n_nodes - 1, -1, -1,
                                       dtype=torch.float64, device=self.device)  # [n_nodes]

        theta_surf = torch.zeros(batch_size, n_times, dtype=torch.float64, device=self.device)
        for i in range(n_times):
            # Physical zb for each batch element
            zb_phys = zb_tilde_array[:, i] * self.L  # [batch]

            # Depth from surface for each node and batch: [batch, n_nodes]
            depth = k_from_surface.unsqueeze(0) * dxi * zb_phys.unsqueeze(1)

            # Mask: nodes within top 5cm
            mask = (depth < 0.05).float()  # [batch, n_nodes]

            # Ensure at least top 2 nodes always included
            mask[:, -1] = 1.0  # surface node
            mask[:, -2] = 1.0  # node just below surface

            # Weighted average (uniform weights within mask)
            n_masked = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            theta_surf[:, i] = (theta_out[:, i, :] * mask).sum(dim=1) / n_masked.squeeze(1)

        return {
            'xi': self.xi,
            'times_tilde': times_tilde,
            'Se': Se_out,
            'h_tilde': h_out,
            'theta': theta_out,
            'theta_surf': theta_surf,
            'zb_tilde': zb_tilde_array,
            'q_surf_tilde': q_surf_tilde_array,
            'n_iters': n_iters_out,
            'converged': converged_out,
        }


class ForwardSensitivitySolverPyTorch:
    """
    High-level batched solver with dimensional input/output.

    Wraps ForwardSensitivityFEMPyTorch with normalization.
    Handles conversion between dimensional and dimensionless quantities.

    This class supports batched soil parameters for running simulations
    with different soil types simultaneously.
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
                        Values can be scalar (same for all batches) or
                        array [batch] (different per batch)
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
        self.T = self.theta_star * L / self.Ks  # Time scale

        self.vg = VanGenuchtenPyTorch(
            theta_s=self.theta_s,
            theta_r=self.theta_r,
            alpha_tilde=self.alpha_tilde,
            n=self.n_vg,
            l=self.l,
            device=device
        )

        self.fem = ForwardSensitivityFEMPyTorch(self.vg, n_nodes, device, L=L)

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
        print("PyTorch Forward Sensitivity FEM Solver (Batched)")
        print("=" * 60)
        print(f"  Device: {self.device}")
        print(f"  L = {self.L:.2f} m")
        print(f"  n_nodes = {self.n_nodes}")

        if self.T.dim() == 0:
            print(f"  T = {self.T.item():.2e} s ({self.T.item()/86400:.2f} days)")
            print(f"  alpha_tilde = {self.alpha_tilde.item():.2f}")
            print(f"  theta_star = {self.theta_star.item():.3f}")
            print(f"  Ks = {self.Ks.item():.2e} m/s")
        else:
            batch_size = self.T.shape[0]
            print(f"  Batch size = {batch_size}")
            print(f"  T range = [{self.T.min().item():.2e}, {self.T.max().item():.2e}] s")
            print(f"  alpha_tilde range = [{self.alpha_tilde.min().item():.2f}, {self.alpha_tilde.max().item():.2f}]")
        print("=" * 60)

    def solve(
        self,
        times: Union[np.ndarray, torch.Tensor],
        zb_array: Union[np.ndarray, torch.Tensor],
        q_surf_array: Union[np.ndarray, torch.Tensor],
        theta_initial: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sink_func: Optional[object] = None,
        verbose: bool = False,
        max_iter: int = 50,
        tol: float = 1e-6,
        omega: float = 0.5,
        return_full: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Solve transient Richards equation - batched.

        Args:
            times: Dimensional time array [s], shape [n_times]
            zb_array: Water table depth [m], shape [batch, n_times]
            q_surf_array: Surface flux [m/s], shape [batch, n_times]
                         q < 0 = infiltration, q > 0 = ET
            theta_initial: Initial theta profile [batch, n_nodes] or None
            sink_func: RootWaterUptakeTorch instance or similar callable.
                      Must have compute_sink(z_depth, time_idx, h) method
                      returning S [batch, n_nodes] in [1/s].
                      The sink is evaluated explicitly using previous timestep's h.
            verbose: Print progress
            max_iter: Max Picard iterations
            tol: Convergence tolerance
            omega: Under-relaxation factor
            return_full: If True, return all arrays (Se, h, theta, z).
                        If False, return only theta_surf and converged,
                        freeing GPU memory from large intermediate arrays.

        Returns:
            Dict with dimensional results including theta_surf
        """
        times = self._to_tensor(times)
        zb_array = self._to_tensor(zb_array)
        q_surf_array = self._to_tensor(q_surf_array)

        # Ensure 2D arrays
        if zb_array.dim() == 1:
            zb_array = zb_array.unsqueeze(0)
        if q_surf_array.dim() == 1:
            q_surf_array = q_surf_array.unsqueeze(0)

        batch_size = zb_array.shape[0]
        n_times = times.shape[0]

        # Get T for each batch element
        T_batch = self._expand_T_for_batch(batch_size)
        Ks_batch = self.Ks if self.Ks.dim() > 0 else self.Ks.expand(batch_size)

        # Normalize inputs
        # times_tilde = times / T_ref (use first T as reference for time array)
        # The FEM solver corrects for per-batch T using T_batch
        T_ref = T_batch[0] if T_batch.dim() > 0 else T_batch
        times_tilde = times / T_ref

        # Note: We pass T_batch to FEM solver for per-batch dt correction
        # This ensures each batch gets correct dt_tilde = dt / T_batch[b]

        # zb_tilde = zb / L
        zb_tilde_array = zb_array / self.L

        # q_surf_tilde = q_surf / Ks
        q_surf_tilde_array = q_surf_array / Ks_batch.unsqueeze(1)

        Se_initial = None
        if theta_initial is not None:
            theta_initial = self._to_tensor(theta_initial)
            theta_r = self.theta_r if self.theta_r.dim() == 0 else self.theta_r.unsqueeze(1)
            theta_star = self.theta_star if self.theta_star.dim() == 0 else self.theta_star.unsqueeze(1)
            Se_initial = (theta_initial - theta_r) / theta_star

        # Create dimensionless sink wrapper if sink_func provided
        sink_func_tilde = None
        if sink_func is not None:
            xi = self.fem.xi  # [n_nodes], in [-1, 0]
            L = self.L
            Ks_batch_col = Ks_batch.unsqueeze(1)  # [batch, 1] for broadcasting

            def sink_func_tilde(time_idx, h_tilde_prev):
                """Convert dimensional sink to dimensionless at each timestep."""
                # Physical depth below surface: z = -xi * zb [m]
                # xi ∈ [-1, 0], so -xi ∈ [0, 1], z_depth ∈ [0, zb]
                zb_i = zb_array[:, time_idx]  # [batch]
                z_depth = -xi.unsqueeze(0) * zb_i.unsqueeze(1)  # [batch, n_nodes]

                h_dim = h_tilde_prev * L  # [batch, n_nodes]

                # Compute dimensional sink S [1/s]
                S_dim = sink_func.compute_sink(z_depth, time_idx, h_dim)  # [batch, n_nodes]

                # Normalize: sink_tilde = S_dim * T / theta_star = S_dim * L / Ks
                return S_dim * L / Ks_batch_col

        # Solve - pass T_batch for per-batch time normalization
        result_tilde = self.fem.solve(
            times_tilde, zb_tilde_array, q_surf_tilde_array,
            Se_initial=Se_initial,
            sink_func=sink_func_tilde,
            T_batch=T_batch,
            max_iter=max_iter, tol=tol, omega=omega,
            verbose=verbose
        )

        # Lightweight mode: only return theta_surf and converged
        if not return_full:
            theta_surf = result_tilde['theta_surf']
            converged = result_tilde['converged']
            n_iters = result_tilde['n_iters']
            del result_tilde
            torch.cuda.empty_cache()
            return {
                'theta_surf': theta_surf,
                'converged': converged,
                'n_iters': n_iters,
            }

        h = result_tilde['h_tilde'] * self.L

        # z coordinates (physical depth) - varies with time and batch
        z = torch.zeros(batch_size, n_times, self.n_nodes, dtype=torch.float64, device=self.device)
        xi = result_tilde['xi']  # [n_nodes]
        for i in range(n_times):
            z[:, i, :] = xi.unsqueeze(0) * zb_array[:, i:i+1]  # [batch, n_nodes]

        return {
            'xi': result_tilde['xi'],
            'times': times,
            'z': z,
            'Se': result_tilde['Se'],
            'h': h,
            'theta': result_tilde['theta'],
            'theta_surf': result_tilde['theta_surf'],
            'zb': zb_array,
            'q_surf': q_surf_array,
            'n_iters': result_tilde['n_iters'],
            'converged': result_tilde['converged'],
        }


# Convenience functions for batch training data generation

def generate_training_batch_pytorch(
    soil_params_list: list,
    L: float,
    times: np.ndarray,
    zb_array: np.ndarray,
    q_surf_array: np.ndarray,
    n_nodes: int = 51,
    device: str = 'cuda',
    verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Generate batch of training samples using GPU.

    Args:
        soil_params_list: List of soil param dicts, one per simulation
        L: Domain depth [m]
        times: Time array [s], shape [n_times]
        zb_array: Water table depths [m], shape [batch, n_times]
        q_surf_array: Surface flux [m/s], shape [batch, n_times]
        n_nodes: Number of spatial nodes
        device: 'cuda' or 'cpu'
        verbose: Print progress

    Returns:
        Dict with numpy arrays:
            'theta_surf': [batch, n_times]
            'theta_profile': [batch, n_times, n_nodes]
            'converged': [batch, n_times]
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

    # Ensure zb and q_surf are 2D
    zb_array = np.atleast_2d(zb_array)
    q_surf_array = np.atleast_2d(q_surf_array)

    # If single zb/q_surf pattern, broadcast to all batches
    if zb_array.shape[0] == 1 and batch_size > 1:
        zb_array = np.tile(zb_array, (batch_size, 1))
    if q_surf_array.shape[0] == 1 and batch_size > 1:
        q_surf_array = np.tile(q_surf_array, (batch_size, 1))

    solver = ForwardSensitivitySolverPyTorch(
        soil_params_batched, L, n_nodes, device
    )

    if verbose:
        solver.print_info()

    result = solver.solve(
        times, zb_array, q_surf_array,
        verbose=verbose
    )

    return {
        'times': times,
        'zb': zb_array,
        'q_surf': q_surf_array,
        'soil_params_list': soil_params_list,
        'L': L,
        'theta_surf': result['theta_surf'].cpu().numpy(),
        'theta_profile': result['theta'].cpu().numpy(),
        'h_profile': result['h'].cpu().numpy(),
        'converged': result['converged'].cpu().numpy(),
        'n_iters': result['n_iters'].cpu().numpy(),
    }


def run_single_simulation_pytorch(
    soil_params: Dict,
    L: float,
    times: np.ndarray,
    zb_array: np.ndarray,
    q_surf_array: np.ndarray,
    n_nodes: int = 51,
    device: str = 'cuda',
    verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Run single simulation using PyTorch (for testing/validation).

    This is a convenience wrapper that matches the NumPy version interface.

    Args:
        soil_params: Dict with soil parameters
        L: Domain depth [m]
        times: Time array [s]
        zb_array: Water table depth [m] (1D)
        q_surf_array: Surface flux [m/s] (1D)
        n_nodes: Number of nodes
        device: 'cuda' or 'cpu'
        verbose: Print progress

    Returns:
        Dict with results (numpy arrays)
    """
    result = generate_training_batch_pytorch(
        [soil_params], L, times,
        zb_array.reshape(1, -1),
        q_surf_array.reshape(1, -1),
        n_nodes, device, verbose
    )

    return {
        'times': result['times'],
        'zb': result['zb'][0],
        'q_surf': result['q_surf'][0],
        'soil_params': soil_params,
        'L': L,
        'theta_surf': result['theta_surf'][0],
        'theta_profile': result['theta_profile'][0],
        'h_profile': result['h_profile'][0],
        'converged': result['converged'][0],
        'n_iters': result['n_iters'][0],
    }


if __name__ == '__main__':
    print("Testing PyTorch Forward Sensitivity FEM Solver")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Test 1: Single simulation (compare with NumPy version)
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

    # 30 days, constant zb, small infiltration
    n_days = 30
    times = np.linspace(0, n_days * 86400, n_days + 1)
    zb = np.ones_like(times) * 2.0  # 2m water table
    q_surf = np.ones_like(times) * (-1e-8)  # Small infiltration

    result = run_single_simulation_pytorch(
        soil_params, L, times, zb, q_surf,
        n_nodes=n_nodes, device=device, verbose=True
    )

    print(f"\nResults:")
    print(f"  theta_surf range: [{result['theta_surf'].min():.4f}, {result['theta_surf'].max():.4f}]")
    print(f"  Convergence: {result['converged'].sum()}/{len(result['converged'])}")
    print(f"  Avg iterations: {result['n_iters'][1:].mean():.1f}")

    # Test 2: Batched simulation
    print("\n--- Test 2: Batched simulation (4 different soils) ---")

    soil_params_list = [
        {'theta_s': 0.43, 'theta_r': 0.045, 'alpha': 14.5, 'n': 2.68, 'Ks': 7.1e-5, 'l': 0.5},  # Sand
        {'theta_s': 0.41, 'theta_r': 0.065, 'alpha': 7.5, 'n': 1.89, 'Ks': 1.2e-5, 'l': 0.5},   # Sandy loam
        {'theta_s': 0.43, 'theta_r': 0.078, 'alpha': 3.6, 'n': 1.56, 'Ks': 2.9e-6, 'l': 0.5},   # Loam
        {'theta_s': 0.38, 'theta_r': 0.068, 'alpha': 0.8, 'n': 1.09, 'Ks': 5.6e-7, 'l': 0.5},   # Clay
    ]

    batch_size = len(soil_params_list)

    zb_batch = np.tile(zb, (batch_size, 1))
    q_surf_batch = np.tile(q_surf, (batch_size, 1))

    result_batch = generate_training_batch_pytorch(
        soil_params_list, L, times, zb_batch, q_surf_batch,
        n_nodes=n_nodes, device=device, verbose=True
    )

    print(f"\nBatch results:")
    for i, sp in enumerate(soil_params_list):
        soil_name = ['Sand', 'Sandy loam', 'Loam', 'Clay'][i]
        theta_range = f"[{result_batch['theta_surf'][i].min():.4f}, {result_batch['theta_surf'][i].max():.4f}]"
        conv_rate = result_batch['converged'][i].sum() / len(result_batch['converged'][i]) * 100
        print(f"  {soil_name}: theta_surf {theta_range}, {conv_rate:.0f}% converged")

    print("\n" + "=" * 60)
    print("All tests completed!")
