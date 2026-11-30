"""
Groundwater recharge computation from Richards equation FEM solver.

Identical physics to fem_pytorch.py — same Richards equation, same BCs,
same Picard iteration, same sink term.  The only difference is the output:
instead of theta_surf (0-5 cm average), we extract the Darcy flux at the
water table (bottom boundary, ξ = -1).

Coordinate system (same as fem_pytorch.py):
    z positive upward, z = 0 at surface, z = -zb at water table
    ξ = z / zb  maps moving domain to fixed [-1, 0]

Sign convention for flux (same as fem_pytorch.py):
    q < 0 = downward = infiltration / drainage (recharge into aquifer)
    q > 0 = upward   = evaporation / capillary rise

Recharge at the water table:
    q_wt = -K_elem * [(1/zb) * ∂h/∂ξ + 1]     positive upward

    To get recharge in the hydrology convention (positive = into aquifer),
    negate q_wt:  R = -q_wt

Core function: compute_recharge(zb, qsurf, tp, soil_params, ...)
    Inputs:
        zb     : water table depth [m], shape [batch, n_times] or [n_times]
        qsurf  : surface flux [m/s], shape [batch, n_times] or [n_times]
                 (negative = infiltration, positive = ET)
        tp     : potential transpiration [mm/day], shape [batch, n_times] or [n_times]
        soil_params : dict with theta_s, theta_r, alpha, n, Ks
    Output:
        recharge : Darcy flux at water table [m/s], shape [batch, n_times]
                   positive = upward (capillary rise)
"""

import numpy as np
import torch
from typing import Dict, Optional, Union

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fem.fem_pytorch import (
    ForwardSensitivitySolverPyTorch,
    VanGenuchtenPyTorch,
)
from fem.root_water_uptake import RootWaterUptakeTorch


def _extract_bottom_flux(result, soil_params, n_nodes):
    """
    Extract Darcy flux at the water table from FEM solution.

    Uses 2nd-order forward difference for ∂h/∂ξ at ξ = -1 (node 0),
    and element-averaged hydraulic conductivity between nodes 0 and 1.

    Parameters
    ----------
    result : dict
        FEM solver output (return_full=True) with:
            'h'  : [batch, n_times, n_nodes] pressure head [m]
            'Se' : [batch, n_times, n_nodes] effective saturation [-]
            'zb' : [batch, n_times] water table depth [m]
    soil_params : dict
        Must contain 'Ks' (m/s) and 'n' (van Genuchten n).
        Values: float or array [batch].
    n_nodes : int
        Number of spatial nodes.

    Returns
    -------
    q_wt : np.ndarray, shape [batch, n_times]
        Darcy flux at water table [m/s]. Positive = upward.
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

    # 2nd-order forward difference: ∂h/∂ξ|_0 ≈ (-3h[0] + 4h[1] - h[2]) / (2dξ)
    # h[0] = 0 (Dirichlet BC at water table), so:
    dh_dxi = (4.0 * h[:, :, 1] - h[:, :, 2]) / (2.0 * dxi)   # [batch, n_times]

    # Mualem relative conductivity K_r at node 1
    Se1 = np.clip(Se[:, :, 1], 1e-10, 1.0 - 1e-10)
    Se_1m = np.power(Se1, 1.0 / m[:, None])
    inner = np.clip(1.0 - np.power(1.0 - Se_1m, m[:, None]), 0, 1)
    Kr1 = np.power(Se1, 0.5) * np.power(inner, 2.0)

    # Element-averaged K between node 0 (K_r = 1, saturated) and node 1
    # K_elem = Ks * (K_r0 + K_r1) / 2 = Ks * (1 + Kr1) / 2
    K_elem = Ks[:, None] * (1.0 + Kr1) / 2.0               # [batch, n_times]

    # Darcy flux: q = -K * [(1/zb) * ∂h/∂ξ + 1], positive upward
    q_wt = -K_elem * (dh_dxi / zb + 1.0)                    # [batch, n_times]

    return q_wt


def compute_recharge(
    zb: np.ndarray,
    qsurf: np.ndarray,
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
    Compute groundwater recharge by solving Richards equation forward.

    Identical to the theta_surf pipeline: runs the FEM solver with
    prescribed zb(t), surface flux, and transpiration via the existing
    ForwardSensitivitySolverPyTorch, then extracts the Darcy flux at the
    water table from the full solution profiles.

    Parameters
    ----------
    zb : np.ndarray, shape [batch, n_times] or [n_times]
        Water table depth [m].
    qsurf : np.ndarray, shape [batch, n_times] or [n_times]
        Surface flux [m/s]. Negative = infiltration, positive = evaporation.
    tp : np.ndarray, shape [batch, n_times] or [n_times]
        Potential transpiration [mm/day].
    soil_params : dict
        Keys: 'theta_s', 'theta_r', 'alpha', 'n', 'Ks'.
        Values: float (same for all batches) or array [batch].
    L : float
        Domain depth scale [m]. Must be > max(zb).
    n_nodes : int
        Number of FEM nodes (default 101).
    device : str
        'cuda' or 'cpu'.
    max_iter : int
        Max Picard iterations per timestep.
    tol : float
        Picard convergence tolerance.
    omega : float
        Under-relaxation factor.
    verbose : bool
        Print solver progress.

    Returns
    -------
    dict with:
        'recharge' : np.ndarray [batch, n_times]
            Darcy flux at water table [m/s]. Positive = upward.
            Negate for hydrology convention (positive = into aquifer).
        'theta_surf' : np.ndarray [batch, n_times]
            Surface (0-5 cm) soil moisture [-].
        'converged' : np.ndarray [batch, n_times]
            Convergence flags per timestep.
        'times' : np.ndarray [n_times]
            Time array [s].
    """
    # Ensure 2D
    zb = np.atleast_2d(zb)
    qsurf = np.atleast_2d(qsurf)
    tp = np.atleast_2d(tp)

    batch_size = zb.shape[0]
    n_times = zb.shape[1]

    # Time array: daily timesteps [seconds]
    times = np.arange(n_times) * 86400.0

    # Create solver (unchanged FEM code)
    solver = ForwardSensitivitySolverPyTorch(
        soil_params, L=L, n_nodes=n_nodes, device=device)

    # Create sink term (transpiration)
    root_uptake = RootWaterUptakeTorch(tp, device=device, Tp_units='mm/day')

    # Solve forward — need return_full=True to get h and Se profiles
    result = solver.solve(
        times, zb, qsurf,
        sink_func=root_uptake,
        max_iter=max_iter, tol=tol, omega=omega,
        return_full=True,
        verbose=verbose,
    )

    # Extract Darcy flux at water table from the full solution
    q_recharge = _extract_bottom_flux(result, soil_params, n_nodes)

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
