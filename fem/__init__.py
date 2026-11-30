"""
FEM Forward Solver for Richards Equation

Solves the 1D Richards equation with prescribed water table depth zb(t)
and surface flux q_surf(t) to compute surface soil moisture theta_surf(t).

Modules:
- fem_forward_sensitivity_numpy: Main FEM solver with Landau transform (NumPy/CPU)
- fem_pytorch: GPU-batched solver using PyTorch (for large-scale generation)
- root_water_uptake: Feddes sink term for transpiration

Usage:
    # NumPy version (single simulation)
    from fem import ForwardSensitivitySolver
    solver = ForwardSensitivitySolver(soil_params, L=6.0)
    result = solver.solve(times, zb, q_surf)

    # PyTorch version (batched on GPU)
    from fem import ForwardSensitivitySolverPyTorch
    solver = ForwardSensitivitySolverPyTorch(soil_params, L=6.0, n_nodes=101, device='cuda')
    result = solver.solve(times, zb_batch, q_surf_batch)
"""

from .fem_forward_sensitivity_numpy import (
    ForwardSensitivitySolver,
    ForwardSensitivityFEM,
    VanGenuchtenNormalized,
    generate_training_sample,
)

from .root_water_uptake import (
    RootWaterUptake,
    RootWaterUptakeTorch,
    FeddesParameters,
    RootDistributionParameters,
    create_root_uptake_from_data,
)

# PyTorch version (optional, requires torch)
try:
    from .fem_pytorch import (
        VanGenuchtenPyTorch,
        ForwardSensitivityFEMPyTorch,
        ForwardSensitivitySolverPyTorch,
        generate_training_batch_pytorch,
        run_single_simulation_pytorch,
    )
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

__all__ = [
    'ForwardSensitivitySolver',
    'ForwardSensitivityFEM',
    'VanGenuchtenNormalized',
    'generate_training_sample',
    'RootWaterUptake',
    'RootWaterUptakeTorch',
    'FeddesParameters',
    'RootDistributionParameters',
    'create_root_uptake_from_data',
    'VanGenuchtenPyTorch',
    'ForwardSensitivityFEMPyTorch',
    'ForwardSensitivitySolverPyTorch',
    'generate_training_batch_pytorch',
    'run_single_simulation_pytorch',
    'PYTORCH_AVAILABLE',
]
