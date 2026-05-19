#!/usr/bin/env python3
"""
Compute time-evolving DOY temperature thresholds using a 2D moving window
over years and days-of-year, with seasonal cycle removal.

Unlike hw_threshold_block.py (which pools all years into a single static
threshold per DOY), this script produces a threshold that varies by year,
tracking the shifting climatological baseline.

Algorithm
---------
For each (year Y, DOY d):
  1. Compute climatological mean C(Y,d) via a 2D moving average
     over [Y +/- half_year_window] years and [d +/- half_day_window] days.
  2. Compute anomaly: A(Y,d) = T(Y,d) - C(Y,d)
  3. Compute the q-th percentile of A within the same 2D window.
  4. Absolute threshold: T_thresh(Y,d) = C(Y,d) + percentile_q(A)

Edge years (first/last half_year_window) are corrected via weighted linear
extrapolation to compensate for asymmetric windows.

Output dimensions: (year, dayofyear).

See T_threshold_evolving_methods.md for full methodology documentation.

Example
-------
python hw_threshold_evolving.py \\
  --in "ERA5_tas_daily_*.nc" \\
  --var tas \\
  --q 90 \\
  --half-day-window 15 \\
  --half-year-window 15 \\
  --time-start 1950 --time-end 2024 \\
  --region pnw_bartusek \\
  --out-root outputs \\
  --dataset ERA5 \\
  --method evolving \\
  --drop-leap
"""

from __future__ import annotations

from typing import Tuple

import argparse
import numpy as np
import xarray as xr

from scipy.interpolate import UnivariateSpline
from statsmodels.nonparametric.smoothers_lowess import lowess #type: ignore

from hw_output_paths import DATASET_CHOICES, build_hw_output_path_from_args


# ---------------------------------------------------------------------------
# Named regions: (lat_slice, lon_slice)
# ---------------------------------------------------------------------------
REGIONS_NAMED: dict[str, Tuple[slice, slice]] = {
    "canada":        (slice(40, 70), slice(-140,    -60)),
    "canada_north":  (slice(55, 70), slice(-140, -60)),
    "canada_south":  (slice(40, 55), slice(-140, -60)),
    "west":          (slice(40, 70), slice(-140,    -113.33)),
    "west_north":    (slice(55, 70), slice(-140, -113.33)),
    "west_south":    (slice(40, 55), slice(-140, -113.33)),
    "central":       (slice(40, 70), slice(-113.33, -88.66)),
    "central_north": (slice(55, 70), slice(-113.33, -88.66)),
    "central_south": (slice(40, 55), slice(-113.33, -88.66)),
    "east":          (slice(40, 70), slice(-88.66,  -60)),
    "east_north":    (slice(55, 70), slice(-88.66, -60)),
    "east_south":    (slice(40, 55), slice(-88.66, -60)),
    "pnw_bartusek":  (slice(40, 60), slice(-130.0, -110.0)),  # Bartusek et al. 2023
}

EXTRAP_METHOD_CHOICES = [
    "linear_edge_shrinking",
    "linear_tail",
    "linear_tail_single_fit",
    "loess",
    "spline",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Time-evolving DOY percentile threshold with seasonal cycle removal.",
    )
    p.add_argument("--in", dest="inp", required=True,
                   help="Input NetCDF path (may contain wildcards).")
    p.add_argument("--var", required=True,
                   help="Temperature variable name (e.g., tas, t2m, tasmax).")
    p.add_argument("--q", type=float, default=90.0,
                   help="Percentile to compute (0-100). Default: 90.")
    p.add_argument("--time-start", type=int, default=1950,
                   help="Start year (inclusive). Default: 1950.")
    p.add_argument("--time-end", type=int, default=2100,
                   help="End year (inclusive). Default: 2100.")
    p.add_argument("--half-day-window", type=int, default=15,
                   help="Half-window on DOY axis (window = 2N+1 days). Default: 15.")
    p.add_argument("--half-year-window", type=int, default=15,
                   help="Half-window on year axis (window = 2N+1 years). Default: 15.")
    p.add_argument("--extrap-clim-length", type=int, default=30,
                   help="Fit length (years) for climatology edge extrapolation. Default: 30.")
    p.add_argument("--extrap-thresh-length", type=int, default=30,
                   help="Fit length (years) for threshold edge extrapolation. Default: 30.")
    p.add_argument("--extrap-method", choices=EXTRAP_METHOD_CHOICES,
                   default="linear_tail_single_fit",
                   help="Edge extrapolation method for climatology and threshold. "
                        "Default: linear_tail_single_fit.")
    p.add_argument("--region", required=True, choices=list(REGIONS_NAMED.keys()),
                   help="Region to subset and spatially average over.")
    p.add_argument("--out", help="Explicit output NetCDF path. Overrides canonical output-path generation.")
    p.add_argument("--out-root", help="Root output directory for canonical output-path generation.")
    p.add_argument("--dataset", choices=DATASET_CHOICES,
                   help="Dataset label to use in canonical output-path generation.")
    p.add_argument("--method", choices=["evolving"], default="evolving",
                   help="Threshold method token for canonical output-path generation.")
    p.add_argument("--output-suffix",
                   help="Optional suffix appended to the canonical output filename "
                        "(e.g., an ensemble member id).")
    p.add_argument("--drop-leap", action="store_true",
                   help="Drop Feb-29 for a 365-day calendar (recommended).")
    p.add_argument("--time-chunk", type=int, default=720,
                   help="Chunk size along time for Dask. Default: 720.")
    p.add_argument("--decode-times", action="store_true",
                   help="Force CF-time decoding at open_dataset.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------------
def compute_region_mean(da: xr.DataArray, region: str) -> xr.DataArray:
    """Compute area-weighted (cos-lat) mean over a named region."""
    lat_slice, lon_slice = REGIONS_NAMED[region]
    da_region = da.sel(lat=lat_slice, lon=lon_slice)
    weights = np.cos(np.deg2rad(da_region.lat))
    return da_region.weighted(weights).mean(dim=["lat", "lon"])


# ---------------------------------------------------------------------------
# Reshape daily time series -> (year, 365) array
# ---------------------------------------------------------------------------
def reshape_to_year_doy(
    da: xr.DataArray, drop_leap: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshape a 1D daily time series into a 2D (N_years, 365) NumPy array.

    Parameters
    ----------
    da : xr.DataArray with a 'time' dimension.
    drop_leap : if True, remove Feb-29 before grouping.

    Returns
    -------
    data_2d : np.ndarray, shape (N_years, 365)
    years   : np.ndarray of integer years, shape (N_years,)
    """
    da = da.sortby("time")
    if drop_leap:
        da = da.sel(time=~((da["time"].dt.month == 2) & (da["time"].dt.day == 29)))

    grouped = da.groupby("time.year")
    years_all = np.array(sorted(grouped.groups.keys()))

    # Only keep complete years (exactly 365 days)
    data_list, valid_years = [], []
    for y in years_all:
        vals = grouped[y].values
        if len(vals) == 365:
            data_list.append(vals)
            valid_years.append(y)

    if not data_list:
        raise ValueError("No complete 365-day years found in the data.")

    return np.array(data_list), np.array(valid_years)


# ---------------------------------------------------------------------------
# Time-axis helpers
# ---------------------------------------------------------------------------
def ensure_indexable_time_axis(ds: xr.Dataset, time_chunk: int | None = None) -> xr.Dataset:
    """
    Normalize supported temporal layouts so downstream code can always use a
    ``time`` dimension and coordinate.

    Supported cases
    ---------------
    1. Dataset already has an indexable ``time`` coordinate.
    2. Dataset uses ``valid_time`` as the actual dimension/coordinate name.
    3. Dataset has a ``time`` dimension but stores the indexable timestamps in
       a 1D ``valid_time`` coordinate attached to that dimension.
    """
    # if "time" in ds.dims and "time" in ds.coords:
    #     out = ds
    # elif "valid_time" in ds.dims and "valid_time" in ds.coords:
    #     out = ds.rename({"valid_time": "time"})
    # elif "time" in ds.dims and "valid_time" in ds.coords and ds["valid_time"].dims == ("time",):
    #     out = ds.assign_coords(time=ds["valid_time"]).drop_vars("valid_time")
    # else:
    #     raise ValueError(
    #         "Dataset must provide an indexable temporal axis via 'time' or 'valid_time'."
    #     )

    # if time_chunk is not None and "time" in out.dims:
    #     out = out.chunk({"time": time_chunk})
    
    if "valid_time" in ds.coords:
        # Make valid_time the dimension (indexable), then rename to time
        ds = ds.rename({"valid_time": "time"})
        ds = ds.chunk({"time": time_chunk})

    return ds


# ---------------------------------------------------------------------------
# 2D windowed operations (core algorithm)
# ---------------------------------------------------------------------------
def _year_window(i: int, half_year_window: int, n_years: int) -> Tuple[int, int]:
    """
    Compute a centered year-axis slice [y_lo, y_hi) for year index i.

    Near the temporal boundaries, the window shrinks symmetrically around i
    as much as possible, rather than being shifted to preserve fixed width.

    Examples for half_year_window=15:
      i=0   -> [0, 1)
      i=1   -> [0, 3)
      i=2   -> [0, 5)
      ...
      i=15  -> [0, 31)
      i=16  -> [1, 32)
      ...
      i=n-1 -> [n-1, n)
    """
    if n_years <= 0:
        raise ValueError("n_years must be positive.")
    if half_year_window < 0:
        raise ValueError("half_year_window must be non-negative.")
    if i < 0 or i >= n_years:
        raise IndexError(f"Year index {i} is out of bounds for n_years={n_years}.")

    if i < half_year_window:
        return 0, min(n_years, 2 * i + 1)

    trailing_start = n_years - half_year_window
    if i >= trailing_start:
        shrink = n_years - 1 - i
        return max(0, n_years - (2 * shrink + 1)), n_years

    y_lo = i - half_year_window
    y_hi = i + half_year_window + 1
    return y_lo, y_hi


def _doy_window(data_block: np.ndarray, j: int, half_day_window: int) -> np.ndarray:
    """
    Extract the DOY-axis window from *data_block* (shape (n_yrs_sel, 365))
    centered on column *j*, with periodic wrapping at the calendar boundary.
    """
    n_days = data_block.shape[1]
    d_lo = j - half_day_window
    d_hi = j + half_day_window + 1

    if d_lo < 0:
        return np.concatenate(
            (data_block[:, d_lo:], data_block[:, :d_hi]), axis=1,
        )
    if d_hi > n_days:
        return np.concatenate(
            (data_block[:, d_lo:], data_block[:, :d_hi - n_days]), axis=1,
        )
    return data_block[:, d_lo:d_hi]


def calculate_seasonal_mean_full(
    tmx: np.ndarray, half_year_window: int, half_day_window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the climatological mean for every (year, doy) cell using a 2D
    moving window with periodic DOY boundaries and centered shrinking year
    windows near the temporal edges.

    Parameters
    ----------
    tmx : (N_years, 365) daily temperature grouped by year.
    half_year_window : half-width of the year-axis window.
    half_day_window  : half-width of the DOY-axis window.

    Returns
    -------
    seasonal_mean : (N_years, 365) climatological mean.
    weight_mean   : (N_years, 365) number of years in each cell's window.
    """
    n_years, n_days = tmx.shape
    seasonal_mean = np.empty((n_years, n_days))
    weight_mean = np.empty((n_years, n_days))

    for i in range(n_years):
        y_lo, y_hi = _year_window(i, half_year_window, n_years)
        block = tmx[y_lo:y_hi]
        n_yrs = y_hi - y_lo
        for j in range(n_days):
            window = _doy_window(block, j, half_day_window)
            seasonal_mean[i, j] = np.mean(window)
            weight_mean[i, j] = n_yrs

    return seasonal_mean, weight_mean


def calculate_threshold_full(
    tmx_anom: np.ndarray,
    q: float,
    half_year_window: int,
    half_day_window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the q-th percentile of temperature anomalies for every
    (year, doy) cell using a 2D moving window.

    Parameters
    ----------
    tmx_anom : (N_years, 365) temperature anomalies (climatology subtracted).
    q        : percentile (0-100).
    half_year_window : half-width of the year-axis window.
    half_day_window  : half-width of the DOY-axis window.

    Returns
    -------
    threshold  : (N_years, 365) percentile threshold (anomaly-based).
    weight_arr : (N_years, 365) number of years in each cell's window.
    """
    n_years, n_days = tmx_anom.shape
    threshold = np.empty((n_years, n_days))
    weight_arr = np.empty((n_years, n_days))

    for i in range(n_years):
        y_lo, y_hi = _year_window(i, half_year_window, n_years)
        block = tmx_anom[y_lo:y_hi]
        n_yrs = y_hi - y_lo
        for j in range(n_days):
            window = _doy_window(block, j, half_day_window)
            threshold[i, j] = np.percentile(window, q)
            weight_arr[i, j] = n_yrs

    return threshold, weight_arr


# ---------------------------------------------------------------------------
# Edge extrapolation
# ---------------------------------------------------------------------------
def extrapolate_edges(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
    method: str = "linear_tail_single_fit",
    **kwargs,
) -> None:
    if method == "linear_edge_shrinking":
        '''
        many fits, shrinking support
        '''
        extrapolate_edges_linear(
            data, years, weights, half_year_window, fit_length, **kwargs
        )
    elif method == "linear_tail":
        '''
        many fits, fixed support
        '''
        extrapolate_edges_linear_tail(
            data, years, weights, half_year_window, fit_length, **kwargs
        )
    elif method == "linear_tail_single_fit":
        '''
        single fit per edge, fixed support
        '''
        extrapolate_edges_linear_tail_single_fit(
            data, years, weights, half_year_window, fit_length, **kwargs
        )
    elif method == "loess":
        print('WARNING: LOESS edge extrapolation does not support weights.')
        extrapolate_edges_loess(
            data, years, weights, half_year_window, fit_length, **kwargs
        )
    elif method == "spline":
        extrapolate_edges_spline(
            data, years, weights, half_year_window, fit_length, **kwargs
        )
    else:
        raise ValueError(f"Unknown method: {method}")

def _fit_one(x: np.ndarray, y: np.ndarray, w: np.ndarray, x_pred: float) -> float:
    if x.size < 2:
        raise ValueError(
            "Not enough points to fit the requested shrinking linear edge extrapolation. "
            "Increase fit_length or reduce half_year_window."
        )
    coeffs = np.polyfit(x, y, deg=1, w=w)
    return float(np.polyval(coeffs, x_pred))


def _linear_tail_slice(i: int, n_years: int, fit_length: int, side: str) -> slice:
    """Return the notebook-style fixed-length fit slice for one edge year."""
    if side == "leading":
        return slice(i, i + fit_length)
    if side == "trailing":
        return slice(i - fit_length, i)
    raise ValueError(f"Unknown edge side: {side}")


def _validate_fixed_window_linear_tail(
    n_years: int,
    half_year_window: int,
    fit_length: int,
) -> None:
    if fit_length < 2:
        raise ValueError("fit_length must be at least 2.")
    min_years = fit_length + half_year_window
    if n_years < min_years:
        raise ValueError(
            "linear_tail requires enough years for a fixed-length "
            f"fit on each corrected edge year: n_years={n_years}, "
            f"fit_length={fit_length}, half_year_window={half_year_window}, "
            f"required_at_least={min_years}."
        )


def extrapolate_edges_linear(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
) -> None:
    """
    Smooth/regularize the first and last `half_year_window` years in-place
    using the older weighted multi-fit linear extrapolation.

    A separate weighted line is fit for each corrected edge year using a fit
    segment that shrinks toward the temporal edge:

    - leading edge year ``i`` uses ``years[i:fit_length+i]``
    - trailing edge year ``i`` uses ``years[i-fit_length:i]``

    This reproduces the earlier notebook-style behavior where multiple lines
    are fit for different edge years, rather than fitting a single line per
    tail and evaluating it across all corrected years.
    """
    n_years, n_days = data.shape

    if fit_length < half_year_window:
        raise ValueError(
            "fit_length should be >= half_year_window so the fit spans the full edge region."
        )
    if fit_length < 2:
        raise ValueError("fit_length must be at least 2.")
    if n_years < 2:
        return

    fit_length = min(fit_length, n_years)
    years = np.asarray(years, dtype=float)

    for doy in range(n_days):
        # --- leading edge ---
        for i in range(half_year_window):
            x_lead = years[i:fit_length+i]
            y_lead = data[i:fit_length+i, doy]
            w_lead = weights[i:fit_length+i, doy]
            data[i, doy] = _fit_one(x_lead, y_lead, w_lead, years[i])

        # --- trailing edge ---
        for i in range(n_years - half_year_window, n_years):
            x_trail = years[i-fit_length:i]
            y_trail = data[i-fit_length:i, doy]
            w_trail = weights[i-fit_length:i, doy]
            data[i, doy] = _fit_one(x_trail, y_trail, w_trail, years[i])


def extrapolate_edges_linear_tail(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
) -> None:
    """
    Smooth/regularize the first and last `half_year_window` years in-place
    using notebook-style fixed-length weighted linear refits.

    A separate weighted line is fit for each corrected edge year:

    - leading edge year ``i`` uses ``years[i:i+fit_length]``
    - trailing edge year ``i`` uses ``years[i-fit_length:i]``

    This matches the notebook extrapolation loops, including the asymmetry
    where the trailing fit excludes the predicted target year.
    """
    n_years, n_days = data.shape

    _validate_fixed_window_linear_tail(n_years, half_year_window, fit_length)
    years = np.asarray(years, dtype=float)

    for doy in range(n_days):
        for i in range(half_year_window):
            lead_slice = _linear_tail_slice(i, n_years, fit_length, side="leading")
            data[i, doy] = _fit_one(
                years[lead_slice],
                data[lead_slice, doy],
                weights[lead_slice, doy],
                years[i],
            )

        for i in range(n_years - half_year_window, n_years):
            trail_slice = _linear_tail_slice(
                i, n_years, fit_length, side="trailing"
            )
            data[i, doy] = _fit_one(
                years[trail_slice],
                data[trail_slice, doy],
                weights[trail_slice, doy],
                years[i],
            )


def extrapolate_edges_linear_tail_single_fit(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
) -> None:
    """
    Smooth/regularize the first and last `half_year_window` years in-place
    using one fixed-length weighted linear fit per tail.

    This preserves the previous implementation where a single fit is built on
    the leading tail and another on the trailing tail, then each fit is
    evaluated across all corrected years on that side.
    """
    n_years, n_days = data.shape

    if fit_length < half_year_window:
        raise ValueError(
            "fit_length should be >= half_year_window so the fit spans the full edge region."
        )
    if fit_length < 2:
        raise ValueError("fit_length must be at least 2.")
    if n_years < 2:
        return

    fit_length = min(fit_length, n_years)

    lead_slice = slice(0, fit_length)
    trail_slice = slice(n_years - fit_length, n_years)
    years = np.asarray(years, dtype=float)

    for doy in range(n_days):
        x_lead = years[lead_slice]
        y_lead = data[lead_slice, doy]
        w_lead = weights[lead_slice, doy]
        coeffs_lead = np.polyfit(x_lead, y_lead, deg=1, w=w_lead)
        data[:half_year_window, doy] = np.polyval(coeffs_lead, years[:half_year_window])

        x_trail = years[trail_slice]
        y_trail = data[trail_slice, doy]
        w_trail = weights[trail_slice, doy]
        coeffs_trail = np.polyfit(x_trail, y_trail, deg=1, w=w_trail)
        data[n_years - half_year_window:, doy] = np.polyval(
            coeffs_trail, years[n_years - half_year_window:]
        )


def extrapolate_edges_spline(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
    k: int = 3,
    s: float | None = None,
) -> None:
    """
    Smooth/regularize the first and last `half_year_window` years in-place
    using fixed-length weighted smoothing splines.

    Assumes `data` was computed using centered shrinking year windows near
    the edges, so edge estimates are centered in time but noisier because
    they use fewer years.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_years, n_days), modified in-place.
    years : np.ndarray
        Array of shape (n_years,) giving year values.
    weights : np.ndarray
        Array of shape (n_years, n_days). Used directly by UnivariateSpline.
        Larger weights give points more influence.
    half_year_window : int
        Number of edge years to overwrite on each side.
    fit_length : int
        Number of years to use for the leading/trailing edge fit segments.
    k : int
        Degree of spline. 1=linear, 2=quadratic, 3=cubic.
        Cubic is usually a reasonable default.
    s : float or None
        Positive smoothing factor. Smaller values follow the data more closely.
        If None, SciPy chooses a default based on the weights.

    Returns
    -------
    None
        Modifies `data` in-place.
    """
    n_years, n_days = data.shape

    if fit_length < half_year_window:
        raise ValueError(
            "fit_length should be >= half_year_window so the fit spans the full edge region."
        )
    if fit_length < k + 1:
        raise ValueError(f"fit_length must be at least k+1 = {k+1}.")
    if n_years < k + 1:
        return
    if k < 1 or k > 5:
        raise ValueError("k must be between 1 and 5.")

    fit_length = min(fit_length, n_years)

    lead_slice = slice(0, fit_length)
    trail_slice = slice(n_years - fit_length, n_years)

    years = np.asarray(years, dtype=float)

    for doy in range(n_days):
        # --- leading edge ---
        x_lead = years[lead_slice]
        y_lead = data[lead_slice, doy]
        w_lead = np.asarray(weights[lead_slice, doy], dtype=float)

        # Guard against zero/negative weights
        w_lead = np.clip(w_lead, 1e-8, None)

        spline_lead = UnivariateSpline(
            x=x_lead,
            y=y_lead,
            w=w_lead,
            k=k,
            s=s,
        )

        data[:half_year_window, doy] = spline_lead(years[:half_year_window])

        # --- trailing edge ---
        x_trail = years[trail_slice]
        y_trail = data[trail_slice, doy]
        w_trail = np.asarray(weights[trail_slice, doy], dtype=float)

        w_trail = np.clip(w_trail, 1e-8, None)

        spline_trail = UnivariateSpline(
            x=x_trail,
            y=y_trail,
            w=w_trail,
            k=k,
            s=s,
        )

        data[n_years - half_year_window:, doy] = spline_trail(
            years[n_years - half_year_window:]
        )


def extrapolate_edges_loess(
    data: np.ndarray,
    years: np.ndarray,
    weights: np.ndarray,
    half_year_window: int,
    fit_length: int,
    frac: float = 0.6,
    it: int = 0,
) -> None:
    """
    Smooth/regularize the first and last `half_year_window` years in-place
    using fixed-length LOESS fits.

    Assumes `data` was computed using centered shrinking year windows near
    the edges, so edge estimates are centered in time but noisier because
    they use fewer years.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_years, n_days), modified in-place.
    years : np.ndarray
        Array of shape (n_years,) giving year values.
    weights : np.ndarray
        Array of shape (n_years, n_days). Accepted for interface consistency,
        but not used directly because statsmodels.lowess does not support
        point weights in the standard implementation.
    half_year_window : int
        Number of edge years to overwrite on each side.
    fit_length : int
        Number of years to use for the leading/trailing edge fit segments.
    frac : float
        Fraction of points used in each local LOESS fit. Must be in (0, 1].
        Larger values give smoother curves.
    it : int
        Number of robustifying residual-based reweightings in LOWESS.
        Usually 0 or 1 is enough here.

    Returns
    -------
    None
        Modifies `data` in-place.
    """
    n_years, n_days = data.shape

    if fit_length < half_year_window:
        raise ValueError(
            "fit_length should be >= half_year_window so the fit spans the full edge region."
        )
    if fit_length < 3:
        raise ValueError("fit_length must be at least 3 for LOESS.")
    if n_years < 3:
        return
    if not (0.0 < frac <= 1.0):
        raise ValueError("frac must be in the interval (0, 1].")

    fit_length = min(fit_length, n_years)

    lead_slice = slice(0, fit_length)
    trail_slice = slice(n_years - fit_length, n_years)

    years = np.asarray(years, dtype=float)

    for doy in range(n_days):
        # --- leading edge ---
        x_lead = years[lead_slice]
        y_lead = data[lead_slice, doy]

        # lowess returns fitted values at x_lead when return_sorted=False
        yhat_lead = lowess(
            endog=y_lead,
            exog=x_lead,
            frac=frac,
            it=it,
            return_sorted=False,
        )

        # Interpolate fitted LOESS curve back onto the target edge years
        data[:half_year_window, doy] = np.interp(
            years[:half_year_window],
            x_lead,
            yhat_lead,
        )

        # --- trailing edge ---
        x_trail = years[trail_slice]
        y_trail = data[trail_slice, doy]

        yhat_trail = lowess(
            endog=y_trail,
            exog=x_trail,
            frac=frac,
            it=it,
            return_sorted=False,
        )

        data[n_years - half_year_window:, doy] = np.interp(
            years[n_years - half_year_window:],
            x_trail,
            yhat_trail,
        )


# ---------------------------------------------------------------------------
# Full evolving-threshold pipeline
# ---------------------------------------------------------------------------
def compute_evolving_threshold(
    data_2d: np.ndarray,
    years: np.ndarray,
    q: float,
    half_year_window: int,
    half_day_window: int,
    extrap_clim_length: int,
    extrap_thresh_length: int,
    extrap_method: str = "linear_tail_single_fit",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the full evolving-threshold pipeline on a (N_years, 365) array.

    Returns
    -------
    abs_threshold : (N_years, 365) absolute temperature threshold.
    climatology   : (N_years, 365) climatological mean.
    """
    n_years = data_2d.shape[0]

    # Stage 1: climatological mean via 2D moving window
    print(f"  Computing climatological mean ({2*half_year_window+1}-yr x "
          f"{2*half_day_window+1}-day window) ...")
    climatology, clim_weights = calculate_seasonal_mean_full(
        data_2d, half_year_window, half_day_window,
    )

    # Stage 2: extrapolate climatology at edges
    print(
        "  Extrapolating climatology edges "
        f"({extrap_clim_length}-yr fit, method={extrap_method}) ..."
    )
    extrapolate_edges(climatology, years, clim_weights,
                      half_year_window, extrap_clim_length,
                      method=extrap_method)

    # Stage 3: anomaly
    anomaly = data_2d - climatology

    # Stage 4: percentile threshold on anomalies
    print(f"  Computing p{q:.0f} threshold on anomalies ...")
    anom_threshold, thresh_weights = calculate_threshold_full(
        anomaly, q, half_year_window, half_day_window,
    )

    # Stage 5: extrapolate threshold at edges
    print(
        "  Extrapolating threshold edges "
        f"({extrap_thresh_length}-yr fit, method={extrap_method}) ..."
    )
    extrapolate_edges(anom_threshold, years, thresh_weights,
                      half_year_window, extrap_thresh_length,
                      method=extrap_method)

    # Absolute threshold = climatology + anomaly threshold
    abs_threshold = climatology + anom_threshold

    return abs_threshold, climatology


# ---------------------------------------------------------------------------
# I/O and main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    output_path = build_hw_output_path_from_args(args)

    # --- Open input ---
    print("Opening file(s) ...")
    if "*" in args.inp or "?" in args.inp or "[" in args.inp:
        ds = xr.open_mfdataset(
            args.inp, combine="by_coords", parallel=True, engine="h5netcdf",
        )
    else:
        ds = xr.open_dataset(
            args.inp,
            chunks={"time": args.time_chunk},
            decode_times=args.decode_times or None,
        )

    # --- Ensure indexable time axis ---
    ds = ensure_indexable_time_axis(ds, time_chunk=args.time_chunk)

    # --- Time subset ---
    ds = ds.sel(time=slice(f"{args.time_start}-01-01", f"{args.time_end}-12-31"))

    if args.var not in ds:
        raise KeyError(
            f"Variable '{args.var}' not found. Available: {list(ds.data_vars)}"
        )
    da = ds[args.var]

    # --- Regional mean ---
    print(f"Computing area-weighted regional mean ({args.region}) ...")
    da = compute_region_mean(da, args.region)

    # --- Materialize and reshape to (year, 365) ---
    print("Reshaping to (year, dayofyear) ...")
    da = da.compute()
    data_2d, years = reshape_to_year_doy(da, drop_leap=args.drop_leap)
    print(f"  {len(years)} complete years: {years[0]}--{years[-1]}")

    # --- Run the evolving-threshold pipeline ---
    abs_threshold, climatology = compute_evolving_threshold(
        data_2d, years,
        q=args.q,
        half_year_window=args.half_year_window,
        half_day_window=args.half_day_window,
        extrap_clim_length=args.extrap_clim_length,
        extrap_thresh_length=args.extrap_thresh_length,
        extrap_method=args.extrap_method,
    )

    # --- Build output Dataset ---
    doy_coord = np.arange(1, 366)
    out = xr.Dataset(
        {
            "threshold": (["year", "dayofyear"], abs_threshold),
            "climatology": (["year", "dayofyear"], climatology),
        },
        coords={
            "year": years,
            "dayofyear": doy_coord,
        },
    )

    out["threshold"].attrs.update({
        "long_name": (f"Evolving DOY threshold: p{args.q} over "
                      f"+/-{args.half_year_window} years, "
                      f"+/-{args.half_day_window} days"),
        "units": "same as input",
        "percentile": args.q,
        "window_years": 2 * args.half_year_window + 1,
        "window_days": 2 * args.half_day_window + 1,
        "extrap_clim_fit_years": args.extrap_clim_length,
        "extrap_thresh_fit_years": args.extrap_thresh_length,
        "extrap_method": args.extrap_method,
        "doy_definition": "1..365, Feb-29 dropped" if args.drop_leap else "calendar DOY",
    })
    out["climatology"].attrs.update({
        "long_name": "Evolving climatological mean (extrapolation-corrected)",
        "units": "same as input",
        "window_years": 2 * args.half_year_window + 1,
        "window_days": 2 * args.half_day_window + 1,
        "extrap_method": args.extrap_method,
    })
    out.attrs["source"] = "hw_threshold_evolving.py"
    out.attrs["method"] = args.method
    out.attrs["region"] = args.region
    out.attrs["quantile"] = args.q
    out.attrs["variable"] = args.var
    out.attrs["output_path_scheme"] = "region/dataset/method/qXX"
    if args.dataset:
        out.attrs["dataset"] = args.dataset

    # --- Write ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {output_path} ...")
    comp = dict(zlib=True, complevel=4)
    encoding = {v: comp for v in out.data_vars}
    out.to_netcdf(output_path, encoding=encoding)
    print("Done.")

    try:
        ds.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
