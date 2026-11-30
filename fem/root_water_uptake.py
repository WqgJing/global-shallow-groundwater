#!/usr/bin/env python3
"""
Root Water Uptake Module for Richards Equation FEM Solver
==========================================================

Implements the Feddes root water uptake model for the sink term S(z,t,h)
in the Richards equation:

    ∂θ/∂t = ∂/∂z[K(∂h/∂z + 1)] - S(z,t,h)

Physical Model (Feddes et al., 1978):
--------------------------------------
    S(z,t,h) = α(h) × Tp(t) × b(z)

Where:
    - S: volumetric sink rate [1/s]
    - α(h): water stress reduction function (0-1), dimensionless
    - Tp(t): potential transpiration rate [m/s]
    - b(z): normalized root distribution [1/m], ∫b(z)dz = 1

Root Distribution (Gale & Grigal, 1987):
-----------------------------------------
    Y = 1 - β^d     (cumulative root fraction)
    b(d) = dY/dd = -ln(β) × β^d  [1/cm]

Where:
    - Y: cumulative root fraction from surface to depth d
    - β: extinction coefficient (0.96 = global average for all ecosystems)
    - d: soil depth in centimeters

Converting to SI units (z in meters):
    b(z) = -ln(β) × 100 × β^(100z)  [1/m]

For β=0.96: b(z) ≈ 4.08 × 0.96^(100z) [1/m]

Water Stress Function α(h) (Feddes):
------------------------------------
    α = 0           for h > h1  (anaerobic, too wet)
    α = ramp        for h1 ≥ h > h2
    α = 1           for h2 ≥ h > h3  (optimal)
    α = ramp        for h3 ≥ h > h4
    α = 0           for h ≤ h4  (wilting point, too dry)

References:
-----------
    Feddes, R.A., et al. (1978). Simulation of field water use and crop yield.
    Gale, M.R., & Grigal, D.F. (1987). Vertical root distributions.
    Jackson, R.B., et al. (1996). A global analysis of root distributions.
    Soylu, M.E., & Bras, R.L. (2022). EVI-based ET partitioning.

Author: Forward Sensitivity Library
Date: December 2025
"""

import numpy as np
from scipy.interpolate import interp1d
from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import warnings


@dataclass
class FeddesParameters:
    """
    Feddes water stress function parameters.

    All pressure heads in meters (negative for unsaturated).

    Typical values for different vegetation types:

    Grass/Pasture:
        h1=-0.10, h2=-0.25, h3_low=-6.0, h3_high=-3.0, h4=-80.0

    Crops (corn, wheat):
        h1=-0.15, h2=-0.30, h3_low=-5.0, h3_high=-2.5, h4=-150.0

    Trees/Forest:
        h1=-0.10, h2=-0.25, h3_low=-8.0, h3_high=-4.0, h4=-160.0
    """
    h1: float = -0.10       # Anaerobic point (too wet) [m]
    h2: float = -0.25       # Start of optimal range [m]
    h3_low: float = -6.0    # End of optimal (low Tp) [m]
    h3_high: float = -3.0   # End of optimal (high Tp) [m]
    h4: float = -80.0       # Wilting point [m]
    Tp_threshold: float = 5e-8  # Tp threshold for h3 selection [m/s]


@dataclass
class RootDistributionParameters:
    """
    Root distribution parameters using Gale & Grigal (1987) model.

    The cumulative root fraction Y at depth d (cm) is:
        Y = 1 - β^d

    where β is the extinction coefficient.

    From Jackson et al. (1996):
        β = 0.96 is the globally averaged value for all ecosystems

    The root density b(z) in SI units (z in meters) is:
        b(z) = -ln(β) × 100 × β^(100z)  [1/m]
    """
    beta: float = 0.96      # Root extinction coefficient [-]
    z_root_max: float = 3.0 # Maximum rooting depth cutoff [m]


class RootWaterUptake:
    """
    Root water uptake model for Richards equation FEM solver.

    Computes the sink term S(z, t, h) using:
        - Potential transpiration Tp(t) from EVI-partitioned PET
        - Root distribution b(z) from Gale & Grigal (1987) with β=0.96
        - Feddes water stress function α(h)

    Root Distribution (Soylu & Bras, 2022):
    ---------------------------------------
    Uses the Gale & Grigal (1987) asymptotic equation with globally averaged
    extinction coefficient β=0.96 from Jackson et al. (1996):

        Y = 1 - β^d         (cumulative fraction)
        b(z) = -ln(β) × 100 × β^(100z)  [1/m]

    Usage:
    ------
        # Initialize with time series data
        uptake = RootWaterUptake(
            times=times_seconds,
            Tp=Tp_m_per_s
        )

        # Use as sink function in FEM solver
        result = solver.solve(times, zb, q_surf, sink_func=uptake)

    The class is callable: uptake(z, t, h) returns S [1/s]
    """

    def __init__(
        self,
        times: np.ndarray,
        Tp: np.ndarray,
        feddes_params: Optional[FeddesParameters] = None,
        root_params: Optional[RootDistributionParameters] = None,
        Tp_units: str = 'm/s',
        # Deprecated parameters (kept for backward compatibility)
        EVI: Optional[np.ndarray] = None,
        Lr: Optional[float] = None
    ):
        """
        Initialize root water uptake model.

        Parameters
        ----------
        times : np.ndarray
            Time values [seconds] for Tp data
        Tp : np.ndarray
            Potential transpiration time series
            Units specified by Tp_units parameter
        feddes_params : FeddesParameters, optional
            Feddes stress function parameters
        root_params : RootDistributionParameters, optional
            Root distribution parameters (contains beta=0.96 by default)
        Tp_units : str
            Units of input Tp: 'm/s', 'mm/day', 'mm/8day'
        EVI : np.ndarray, optional
            DEPRECATED - no longer used (β is constant)
        Lr : float, optional
            DEPRECATED - no longer used (using Gale & Grigal formula)
        """
        self.feddes = feddes_params or FeddesParameters()
        self.root_params = root_params or RootDistributionParameters()

        self.times = np.asarray(times, dtype=float)

        Tp = np.asarray(Tp, dtype=float)
        self.Tp = self._convert_Tp_to_m_s(Tp, Tp_units)

        if len(self.times) != len(self.Tp):
            raise ValueError(f"times and Tp must have same length: {len(self.times)} vs {len(self.Tp)}")

        self._Tp_interp = interp1d(
            self.times, self.Tp,
            kind='linear',
            bounds_error=False,
            fill_value=(self.Tp[0], self.Tp[-1])
        )

        # Warn if deprecated parameters are used
        if EVI is not None:
            warnings.warn(
                "EVI parameter is deprecated - root distribution now uses "
                "Gale & Grigal (1987) formula with constant β=0.96",
                DeprecationWarning
            )
        if Lr is not None:
            warnings.warn(
                "Lr parameter is deprecated - root distribution now uses "
                "Gale & Grigal (1987) formula with constant β=0.96",
                DeprecationWarning
            )

    def _convert_Tp_to_m_s(self, Tp: np.ndarray, units: str) -> np.ndarray:
        """Convert Tp to m/s."""
        if units == 'm/s':
            return Tp
        elif units == 'mm/day':
            # 1 mm/day = 0.001 m / 86400 s = 1.157e-8 m/s
            return Tp * 1.157e-8
        elif units == 'mm/8day':
            # 1 mm/8day = 0.001 m / (8 * 86400 s) = 1.447e-9 m/s
            return Tp * 1.447e-9
        else:
            raise ValueError(f"Unknown Tp units: {units}. Use 'm/s', 'mm/day', or 'mm/8day'")

    def get_beta(self) -> float:
        """Get root extinction coefficient β."""
        return self.root_params.beta

    def get_Tp(self, t: float) -> float:
        """Get potential transpiration at time t [m/s]."""
        return float(self._Tp_interp(t))

    def root_distribution(self, z: np.ndarray) -> np.ndarray:
        """
        Compute normalized root distribution b(z) using Gale & Grigal (1987).

        The cumulative root fraction Y at depth d (cm) is:
            Y = 1 - β^d

        The root density (derivative) is:
            b(d) = dY/dd = -ln(β) × β^d  [1/cm]

        Converting to SI units (z in meters, d = 100z):
            b(z) = -ln(β) × 100 × β^(100z)  [1/m]

        For β = 0.96:
            b(z) ≈ 4.08 × 0.96^(100z) [1/m]

        Parameters
        ----------
        z : np.ndarray
            Depth below surface [m], z >= 0

        Returns
        -------
        b : np.ndarray
            Root distribution [1/m]
        """
        z = np.asarray(z)
        beta = self.root_params.beta

        # Ensure z is non-negative (depth below surface)
        z_positive = np.maximum(z, 0)

        # Convert z (meters) to d (cm) for Gale & Grigal formula
        d_cm = z_positive * 100.0

        # Gale & Grigal formula: b(z) = -ln(β) × 100 × β^(100z)
        # Factor of 100 converts from 1/cm to 1/m
        b = -np.log(beta) * 100.0 * np.power(beta, d_cm)

        b = np.where(z_positive > self.root_params.z_root_max, 0.0, b)

        # Renormalize to account for cutoff
        # ∫₀^z_max b(z) dz = 1 - β^(100*z_max)
        z_max_cm = self.root_params.z_root_max * 100.0
        cumulative_at_zmax = 1.0 - np.power(beta, z_max_cm)
        if cumulative_at_zmax > 0:
            b = b / cumulative_at_zmax

        return b

    def feddes_stress(self, h: np.ndarray, Tp: float) -> np.ndarray:
        """
        Compute Feddes water stress reduction factor α(h).

        Parameters
        ----------
        h : np.ndarray
            Pressure head [m], negative for unsaturated
        Tp : float
            Current potential transpiration [m/s]
            Used to select h3 (higher Tp = higher h3/more stress)

        Returns
        -------
        alpha : np.ndarray
            Stress reduction factor, 0 ≤ α ≤ 1
        """
        h = np.asarray(h)
        alpha = np.zeros_like(h)

        # Select h3 based on Tp (linear interpolation)
        # High Tp -> plants stress earlier (h3 closer to 0)
        # Low Tp -> plants can extract water at lower h
        if Tp > self.feddes.Tp_threshold:
            h3 = self.feddes.h3_high
        else:
            # Interpolate between h3_low and h3_high
            ratio = Tp / self.feddes.Tp_threshold
            h3 = self.feddes.h3_low + (self.feddes.h3_high - self.feddes.h3_low) * ratio

        h1 = self.feddes.h1
        h2 = self.feddes.h2
        h4 = self.feddes.h4

        # Region 1: h > h1 (too wet, anaerobic)
        # alpha = 0

        # Region 2: h1 >= h > h2 (ramp up)
        mask2 = (h <= h1) & (h > h2)
        if h1 != h2:
            alpha[mask2] = (h[mask2] - h1) / (h2 - h1)

        # Region 3: h2 >= h > h3 (optimal, no stress)
        mask3 = (h <= h2) & (h > h3)
        alpha[mask3] = 1.0

        # Region 4: h3 >= h > h4 (ramp down)
        mask4 = (h <= h3) & (h > h4)
        if h3 != h4:
            alpha[mask4] = (h[mask4] - h4) / (h3 - h4)

        # Region 5: h <= h4 (wilting point)
        # alpha = 0

        alpha = np.clip(alpha, 0, 1)

        return alpha

    def __call__(self, z: np.ndarray, t: float, h: np.ndarray) -> np.ndarray:
        """
        Compute sink term S(z, t, h).

        This is the interface expected by the FEM solver.

        Parameters
        ----------
        z : np.ndarray
            Depth below surface [m]
        t : float
            Time [s]
        h : np.ndarray
            Pressure head at each z [m]

        Returns
        -------
        S : np.ndarray
            Volumetric sink rate [1/s]
        """
        z = np.asarray(z)
        h = np.asarray(h)

        Tp = self.get_Tp(t)

        # No uptake if Tp is negligible
        if Tp < 1e-12:
            return np.zeros_like(z)

        # Root distribution b(z) [1/m] - uses constant β
        b = self.root_distribution(z)

        # Water stress α(h) [-]
        alpha = self.feddes_stress(h, Tp)

        # Sink term S = α × Tp × b [1/s]
        S = alpha * Tp * b

        return S

    def potential_uptake(self, z: np.ndarray, t: float) -> np.ndarray:
        """
        Compute potential (unstressed) root water uptake Sp(z,t).

        Sp = Tp × b(z)

        Useful for diagnostics.
        """
        Tp = self.get_Tp(t)
        b = self.root_distribution(z)
        return Tp * b

    def total_actual_uptake(
        self,
        z: np.ndarray,
        t: float,
        h: np.ndarray
    ) -> float:
        """
        Compute total actual transpiration rate at time t.

        Ta = ∫ S(z,t,h) dz

        If Ta < Tp, the plant is water-stressed.
        """
        S = self(z, t, h)

        if len(z) > 1:
            Ta = np.trapz(S, z)
        else:
            Ta = 0.0

        return Ta

    def stress_ratio(self, z: np.ndarray, t: float, h: np.ndarray) -> float:
        """
        Compute overall water stress ratio.

        stress_ratio = Ta / Tp

        1.0 = no stress (actual = potential)
        0.0 = complete stress (no uptake)
        """
        Tp = self.get_Tp(t)
        if Tp < 1e-12:
            return 1.0  # No demand, no stress

        Ta = self.total_actual_uptake(z, t, h)
        return Ta / Tp


class RootWaterUptakeTorch:
    """
    GPU-batched root water uptake for PyTorch FEM solver.

    Computes the Feddes sink term S(z, t, h) = α(h) × Tp(t) × b(z)
    using PyTorch tensor operations for GPU-batched FEM simulations.

    Matches the CPU RootWaterUptake implementation exactly, but operates
    on batched tensors [batch, n_nodes] instead of 1D numpy arrays.

    Usage:
        import torch
        # Tp_daily: [batch, n_times] in mm/day
        sink = RootWaterUptakeTorch(Tp_daily, device='cuda')
        # Called internally by ForwardSensitivitySolverPyTorch
        S = sink.compute_sink(z_depth, time_idx, h)
    """

    def __init__(
        self,
        Tp_daily: 'np.ndarray or torch.Tensor',
        device: str = 'cuda',
        feddes_params: Optional[FeddesParameters] = None,
        root_params: Optional[RootDistributionParameters] = None,
        Tp_units: str = 'mm/day',
    ):
        """
        Initialize GPU-batched root water uptake model.

        Parameters
        ----------
        Tp_daily : array-like, shape [batch, n_times] or [n_times]
            Potential transpiration time series.
            Units specified by Tp_units parameter.
        device : str
            'cuda' or 'cpu'
        feddes_params : FeddesParameters, optional
            Feddes stress function parameters (default: grass/pasture)
        root_params : RootDistributionParameters, optional
            Root distribution parameters (default: beta=0.96)
        Tp_units : str
            Units of Tp: 'mm/day' or 'm/s'
        """
        import torch

        self.device = device
        self.feddes = feddes_params or FeddesParameters()
        self.root_params = root_params or RootDistributionParameters()

        # Convert Tp to tensor in m/s
        if not isinstance(Tp_daily, torch.Tensor):
            Tp_daily = np.asarray(Tp_daily, dtype=np.float64)
            Tp_tensor = torch.tensor(Tp_daily, dtype=torch.float64, device=device)
        else:
            Tp_tensor = Tp_daily.to(dtype=torch.float64, device=device)

        # Ensure 2D: [batch, n_times]
        if Tp_tensor.dim() == 1:
            Tp_tensor = Tp_tensor.unsqueeze(0)

        if Tp_units == 'mm/day':
            self.Tp = Tp_tensor / 1000.0 / 86400.0
        elif Tp_units == 'm/s':
            self.Tp = Tp_tensor
        else:
            raise ValueError(f"Unknown Tp_units: {Tp_units}. Use 'mm/day' or 'm/s'")

    def root_distribution(self, z_depth: 'torch.Tensor') -> 'torch.Tensor':
        """
        Compute normalized root distribution b(z) using Gale & Grigal (1987).

        Parameters
        ----------
        z_depth : torch.Tensor, shape [batch, n_nodes]
            Depth below surface [m], z >= 0

        Returns
        -------
        b : torch.Tensor, shape [batch, n_nodes]
            Root distribution [1/m]
        """
        import torch

        beta = self.root_params.beta
        z_positive = torch.clamp(z_depth, min=0.0)

        # b(z) = -ln(β) × 100 × β^(100z)
        d_cm = z_positive * 100.0
        b = -np.log(beta) * 100.0 * torch.pow(torch.tensor(beta, dtype=torch.float64, device=self.device), d_cm)

        b = torch.where(z_positive > self.root_params.z_root_max,
                        torch.zeros_like(b), b)

        z_max_cm = self.root_params.z_root_max * 100.0
        cumulative = 1.0 - beta ** z_max_cm
        if cumulative > 0:
            b = b / cumulative

        return b

    def feddes_stress(self, h: 'torch.Tensor', Tp_val: 'torch.Tensor') -> 'torch.Tensor':
        """
        Compute Feddes water stress α(h) — batched.

        Parameters
        ----------
        h : torch.Tensor, shape [batch, n_nodes]
            Pressure head [m], negative for unsaturated
        Tp_val : torch.Tensor, shape [batch]
            Current potential transpiration [m/s] per batch element

        Returns
        -------
        alpha : torch.Tensor, shape [batch, n_nodes]
            Stress reduction factor, 0 ≤ α ≤ 1
        """
        import torch

        h1 = self.feddes.h1
        h2 = self.feddes.h2
        h4 = self.feddes.h4

        # Select h3 based on Tp (per batch)
        h3_low = self.feddes.h3_low
        h3_high = self.feddes.h3_high
        Tp_thresh = self.feddes.Tp_threshold

        # h3 per batch: [batch]
        ratio = torch.clamp(Tp_val / Tp_thresh, 0.0, 1.0)
        h3 = h3_low + (h3_high - h3_low) * ratio  # [batch]
        # Where Tp > threshold, use h3_high directly
        h3 = torch.where(Tp_val > Tp_thresh,
                         torch.tensor(h3_high, dtype=torch.float64, device=self.device),
                         h3)
        h3 = h3.unsqueeze(1)  # [batch, 1] for broadcasting

        alpha = torch.zeros_like(h)

        # Region 2: h1 >= h > h2 (ramp up)
        mask2 = (h <= h1) & (h > h2)
        if h1 != h2:
            alpha = torch.where(mask2, (h - h1) / (h2 - h1), alpha)

        # Region 3: h2 >= h > h3 (optimal)
        mask3 = (h <= h2) & (h > h3)
        alpha = torch.where(mask3, torch.ones_like(alpha), alpha)

        # Region 4: h3 >= h > h4 (ramp down)
        mask4 = (h <= h3) & (h > h4)
        denom = h3 - h4  # [batch, 1]
        alpha = torch.where(mask4 & (denom.abs() > 1e-10),
                            (h - h4) / denom, alpha)

        # Clamp to [0, 1]
        alpha = torch.clamp(alpha, 0.0, 1.0)

        return alpha

    def compute_sink(
        self,
        z_depth: 'torch.Tensor',
        time_idx: int,
        h: 'torch.Tensor'
    ) -> 'torch.Tensor':
        """
        Compute sink term S(z, t, h) = α(h) × Tp(t) × b(z).

        Parameters
        ----------
        z_depth : torch.Tensor, shape [batch, n_nodes]
            Depth below surface [m]
        time_idx : int
            Index into time array
        h : torch.Tensor, shape [batch, n_nodes]
            Pressure head [m], negative for unsaturated

        Returns
        -------
        S : torch.Tensor, shape [batch, n_nodes]
            Volumetric sink rate [1/s]
        """
        import torch

        batch_size = z_depth.shape[0]

        # Get Tp at this timestep: [batch]
        # Handle case where Tp batch size is 1 (broadcast)
        if self.Tp.shape[0] == 1:
            Tp_t = self.Tp[0, time_idx].expand(batch_size)
        else:
            Tp_t = self.Tp[:batch_size, time_idx]

        # Root distribution b(z) [1/m]
        b = self.root_distribution(z_depth)  # [batch, n_nodes]

        # Feddes stress α(h) [-]
        alpha = self.feddes_stress(h, Tp_t)  # [batch, n_nodes]

        # S = α × Tp × b [1/s]
        S = alpha * Tp_t.unsqueeze(1) * b

        return S


def create_root_uptake_from_data(
    tp_ep_file: str,
    site_no: str,
    time_offset: float = 0.0,
    feddes_params: Optional[FeddesParameters] = None,
    root_params: Optional[RootDistributionParameters] = None,
    evi_file: str = None  # Deprecated, no longer used
) -> RootWaterUptake:
    """
    Create RootWaterUptake instance from data files.

    Parameters
    ----------
    tp_ep_file : str
        Path to Tp/Ep CSV file (pet_tp_ep_combined.csv)
    site_no : str
        Well site number
    time_offset : float
        Time offset to add to data times [s]
        Use if simulation doesn't start at t=0
    feddes_params : FeddesParameters, optional
        Custom Feddes parameters
    root_params : RootDistributionParameters, optional
        Custom root distribution parameters (beta=0.96 by default)
    evi_file : str, optional
        DEPRECATED - no longer used (β is constant)

    Returns
    -------
    uptake : RootWaterUptake
        Configured root water uptake model
    """
    import pandas as pd

    if evi_file is not None:
        warnings.warn(
            "evi_file parameter is deprecated - root distribution now uses "
            "constant β=0.96 from Gale & Grigal (1987)",
            DeprecationWarning
        )

    tp_ep = pd.read_csv(tp_ep_file)
    tp_ep['site_no'] = tp_ep['site_no'].astype(str)
    tp_ep['date'] = pd.to_datetime(tp_ep['date'])

    site_data = tp_ep[tp_ep['site_no'] == str(site_no)].copy()
    if len(site_data) == 0:
        raise ValueError(f"No Tp/Ep data found for site {site_no}")

    site_data = site_data.sort_values('date')

    # Convert dates to seconds since start
    t0 = site_data['date'].min()
    times = (site_data['date'] - t0).dt.total_seconds().values + time_offset

    # Get Tp (mm/8day)
    Tp = site_data['Tp_mm'].values

    uptake = RootWaterUptake(
        times=times,
        Tp=Tp,
        feddes_params=feddes_params,
        root_params=root_params,
        Tp_units='mm/8day'
    )

    return uptake


# Convenience functions for common vegetation types

def get_feddes_grass() -> FeddesParameters:
    """Feddes parameters for grass/pasture."""
    return FeddesParameters(
        h1=-0.10, h2=-0.25, h3_low=-6.0, h3_high=-3.0, h4=-80.0
    )

def get_feddes_crops() -> FeddesParameters:
    """Feddes parameters for crops (corn, wheat, etc.)."""
    return FeddesParameters(
        h1=-0.15, h2=-0.30, h3_low=-5.0, h3_high=-2.5, h4=-150.0
    )

def get_feddes_forest() -> FeddesParameters:
    """Feddes parameters for trees/forest."""
    return FeddesParameters(
        h1=-0.10, h2=-0.25, h3_low=-8.0, h3_high=-4.0, h4=-160.0
    )


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("Root Water Uptake Model - Gale & Grigal (1987) Test")
    print("=" * 70)

    # Create test data
    # 30 days, 8-day composites
    n_times = 30 * 3  # ~90 8-day periods
    times = np.linspace(0, 30 * 86400, n_times)  # 30 days in seconds

    # Synthetic Tp: varies seasonally (mm/8day)
    Tp_mm = 20 + 15 * np.sin(2 * np.pi * times / (30 * 86400))

    # Create uptake model with default β=0.96
    uptake = RootWaterUptake(
        times=times,
        Tp=Tp_mm,
        Tp_units='mm/8day',
        feddes_params=get_feddes_grass()
    )

    # Test at specific time and depth profile
    t_test = 15 * 86400  # 15 days
    z_test = np.linspace(0, 2, 51)  # 0 to 2m depth

    # Test with optimal soil moisture (h ~ -1 m)
    h_optimal = -1.0 * np.ones_like(z_test)
    S_optimal = uptake(z_test, t_test, h_optimal)

    # Test with dry soil (h ~ -50 m)
    h_dry = -50.0 * np.ones_like(z_test)
    S_dry = uptake(z_test, t_test, h_dry)

    # Test with wet soil (h ~ -0.05 m)
    h_wet = -0.05 * np.ones_like(z_test)
    S_wet = uptake(z_test, t_test, h_wet)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Panel 1: Root distribution (Gale & Grigal)
    ax = axes[0]
    beta = uptake.get_beta()
    b = uptake.root_distribution(z_test)
    ax.plot(b, z_test, 'g-', linewidth=2)
    ax.set_xlabel('Root distribution b(z) [1/m]')
    ax.set_ylabel('Depth z [m]')
    ax.set_title(f'Gale & Grigal (β={beta})')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)

    # Panel 2: Feddes stress function
    ax = axes[1]
    h_range = np.linspace(-100, 0, 200)
    Tp_current = uptake.get_Tp(t_test)
    alpha = uptake.feddes_stress(h_range, Tp_current)
    ax.plot(h_range, alpha, 'b-', linewidth=2)
    ax.set_xlabel('Pressure head h [m]')
    ax.set_ylabel('Stress factor α [-]')
    ax.set_title('Feddes Stress Function')
    ax.set_xlim(-100, 0)
    ax.grid(True, alpha=0.3)

    # Panel 3: Sink profiles
    ax = axes[2]
    ax.plot(S_optimal * 1e8, z_test, 'g-', linewidth=2, label='Optimal (h=-1m)')
    ax.plot(S_dry * 1e8, z_test, 'r-', linewidth=2, label='Dry (h=-50m)')
    ax.plot(S_wet * 1e8, z_test, 'b-', linewidth=2, label='Wet (h=-0.05m)')
    ax.set_xlabel('Sink S(z) [×10⁻⁸ 1/s]')
    ax.set_ylabel('Depth z [m]')
    ax.set_title('Root Water Uptake Profiles')
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('root_uptake_test.png', dpi=150)
    plt.close()

    print(f"\nGale & Grigal (1987) Root Distribution:")
    print(f"  β = {beta} (globally averaged)")
    print(f"  Y = 1 - β^d (cumulative fraction)")
    print(f"  b(z) = -ln(β) × 100 × β^(100z) [1/m]")
    print(f"\nTest at t = {t_test/86400:.1f} days:")
    print(f"  Tp = {Tp_current:.2e} m/s = {Tp_current * 86400 * 1000:.2f} mm/day")
    print(f"\nRoot distribution at surface:")
    print(f"  b(0) = {b[0]:.2f} 1/m")
    print(f"  b(0.5m) = {uptake.root_distribution(np.array([0.5]))[0]:.3f} 1/m")
    print(f"  b(1.0m) = {uptake.root_distribution(np.array([1.0]))[0]:.4f} 1/m")
    print(f"\nCumulative root fraction:")
    print(f"  Y(0.5m) = {1 - beta**(50):.3f}")
    print(f"  Y(1.0m) = {1 - beta**(100):.3f}")
    print(f"  Y(2.0m) = {1 - beta**(200):.3f}")
    print(f"\nTotal uptake rates:")
    print(f"  Optimal: {uptake.total_actual_uptake(z_test, t_test, h_optimal):.2e} m/s")
    print(f"  Dry:     {uptake.total_actual_uptake(z_test, t_test, h_dry):.2e} m/s")
    print(f"  Wet:     {uptake.total_actual_uptake(z_test, t_test, h_wet):.2e} m/s")
    print(f"\nStress ratios (Ta/Tp):")
    print(f"  Optimal: {uptake.stress_ratio(z_test, t_test, h_optimal):.3f}")
    print(f"  Dry:     {uptake.stress_ratio(z_test, t_test, h_dry):.3f}")
    print(f"  Wet:     {uptake.stress_ratio(z_test, t_test, h_wet):.3f}")

    print(f"\nTest figure saved: root_uptake_test.png")
    print("=" * 70)
