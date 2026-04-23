#!/usr/bin/env python3
"""
Compute day-of-year (DOY) temperature thresholds from a ±N-day time block
across all years.

Definition:
For each DOY d in {1..365}, the threshold Tq(d) is the q-th percentile of
all temperatures whose calendar DOY lies within [d-N, d+N] (circularly on 1..365),
pooled across *all years*.

Typical use: heatwave thresholds (e.g., q=90, N=15 for a 31-day window).

Features
- Works for large datasets with xarray+Dask (set chunks on 'time' at open).
- Removes Feb 29 by default to keep a 365-day calendar.
- Circular day-of-year logic handles year wrap-around (Dec↔Jan).
- Outputs a Dataset with dims (dayofyear, lat, lon) (or whatever spatial dims exist).
- Variable name, percentile, window, and input/output are configurable via CLI.

Example
-------
python hw_threshold_block.py \
  --in ERA5_tmax_1940_2024.nc \
  --var t2m \
  --q 90 \
  --half-window 15 \
  --region pnw_bartusek \
  --out-root outputs \
  --dataset ERA5 \
  --method block \
  --drop-leap
"""

from __future__ import annotations
import argparse
from typing import Sequence, Tuple
import numpy as np
import xarray as xr

from hw_output_paths import DATASET_CHOICES, build_hw_output_path_from_args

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DOY percentile threshold from ±N-day windows across all years.")
    p.add_argument("--in", dest="inp", required=True, help="Input NetCDF path.")
    p.add_argument("--var", dest="var", required=True, help="Temperature variable name (e.g., t2m, tasmax).")
    p.add_argument("--q", type=float, default=90.0, help="Percentile to compute (0-100). Default: 90.")
    p.add_argument("--time-start", type=int, default=1970, help="Start year of the time block. Default: 1970.")
    p.add_argument("--time-end", type=int, default=2014, help="End year of the time block. Default: 2014.")
    p.add_argument("--half-window", type=int, default=15, help="Half window size N. Window length = 2N+1. Default: 15.")
    p.add_argument("--region", type=str, required=True, choices=list(REGIONS_NAMED.keys()),
                   help="Region name to subset over (and average over lat/lon).")
    p.add_argument("--out", help="Explicit output NetCDF path. Overrides canonical output-path generation.")
    p.add_argument("--out-root", help="Root output directory for canonical output-path generation.")
    p.add_argument("--dataset", choices=DATASET_CHOICES,
                   help="Dataset label to use in canonical output-path generation.")
    p.add_argument("--method", choices=["block"], default="block",
                   help="Threshold method token for canonical output-path generation.")
    p.add_argument("--output-suffix",
                   help="Optional suffix appended to the canonical output filename "
                        "(e.g., an ensemble member id).")
    p.add_argument("--drop-leap", action="store_true",
                   help="Drop Feb-29 to use a 365-day calendar (recommended).")
    p.add_argument("--time-chunk", type=int, default=720,
                   help="Chunk size along time when opening (for Dask). Default: 720.")
    p.add_argument("--transpose", nargs="*", default=None,
                   help="Optional explicit output dimension order, e.g.: --transpose dayofyear lat lon")
    p.add_argument("--decode-times", action="store_true",
                   help="Force CF-time decoding at open_dataset if needed.")
    return p.parse_args()

def _circular_window_labels(center: int, half_window: int, n_days: int = 365) -> np.ndarray:
    """
    Return an array of DOY labels in [1..n_days] that lie within the circular window
    [center-half_window, center+half_window] modulo n_days.
    """
    offs = np.arange(-half_window, half_window + 1, dtype=int)  # e.g., [-N..N]
    lab  = (center - 1 + offs) % n_days + 1  # 1..n_days
    return np.asarray(lab, dtype=int)

def _collect_indices_for_labels(doy_labels: np.ndarray, doy_all: np.ndarray) -> np.ndarray:
    """
    Given desired DOY labels and the full doy array for each time index,
    return the integer time indices that match any of the labels.
    """
    # boolean mask where doy_all is in doy_labels
    mask = np.isin(doy_all, doy_labels)
    return np.nonzero(mask)[0]

def compute_region_mean(ds: xr.DataArray, region: str) -> xr.DataArray:
    """Compute area-weighted mean over region."""
    lat_slice, lon_slice = REGIONS_NAMED[region]
    ds_region = ds.sel(lat=lat_slice, lon=lon_slice)

    weights = np.cos(np.deg2rad(ds_region.lat))
    return ds_region.weighted(weights).mean(dim=["lat", "lon"])

def compute_doy_threshold(
    da: xr.DataArray,
    q: float,
    half_window: int,
    drop_leap: bool = True,
) -> xr.DataArray:
    """
    Core computation.

    Parameters
    ----------
    da : xr.DataArray
        Temperature with a 'time' dimension and optional spatial dims (e.g., lat, lon).
    q : float
        Percentile (0-100).
    half_window : int
        Half-window size N (window length = 2N+1).
    drop_leap : bool
        If True, drop Feb-29, ensuring DOY in 1..365.

    Returns
    -------
    xr.DataArray
        Threshold with dims ('dayofyear', *spatial_dims*) and coordinate dayofyear=1..365.
        Units are identical to input.
    """
    if "time" not in da.dims:
        raise ValueError("Input DataArray must have a 'time' dimension.")

    # Ensure time is monotonic
    da = da.sortby("time")

    # Handle leap day
    if drop_leap:
        da = da.sel(time=~((da["time"].dt.month == 2) & (da["time"].dt.day == 29)))

    # Day-of-year labels (1..365)
    doy = da["time"].dt.dayofyear
    # Some calendars return 366 for leap years; we dropped Feb-29 so max should be 365
    max_doy = int(doy.max().compute()) if hasattr(doy, "compute") else int(doy.max())
    if max_doy != 365:
        # Conservative: reindex days > 365 back to 365 (rare edge)
        doy = xr.where(doy > 365, 365, doy)

    # We’ll loop DOY=1..365. Each iteration selects times within ±N days (circular),
    # pools across ALL years, then computes the q-th percentile along 'time'.
    spatial_dims = tuple(d for d in da.dims if d != "time")
    thresh_list = []
    # materialize DOY array once for mask creation
    doy_all = doy.data  # (time,)

    for d in range(1, 366):
        labels = _circular_window_labels(d, half_window, n_days=365)  # e.g., [d-N..d+N] wrap-around
        idx = _collect_indices_for_labels(labels, doy_all)            # time indices to use
        # robust selection; idx may be large but works with Dask
        block = da.isel(time=idx)
        # percentile over time samples only
        t_d = block.quantile(q / 100.0, dim="time", skipna=True)
        # add the DOY coordinate for stacking later
        t_d = t_d.assign_coords(dayofyear=d).expand_dims("dayofyear")
        thresh_list.append(t_d)

    thresh = xr.concat(thresh_list, dim="dayofyear")

    # Keep a tidy order: ('dayofyear', *spatial*)
    thresh = thresh.transpose("dayofyear", *spatial_dims)

    # Name & attrs
    thresh.name = f"{da.name or 'temp'}_thresh_p{int(q)}_win{2*half_window+1}"
    thresh = thresh.assign_attrs({
        "long_name": f"DOY threshold: p{q} over ±{half_window} days across all years",
        "percentile": q,
        "window_days": 2 * half_window + 1,
        "doy_definition": "1..365, Feb-29 dropped" if drop_leap else "calendar DOY",
        "source": "hw_threshold_block.py",
    })
    return thresh


def main():
    args = parse_args()
    output_path = build_hw_output_path_from_args(args)

    print(" Opening file(s):...")
    if "*" in args.inp or "?" in args.inp or "[" in args.inp:
        print("  (using open_mfdataset for multiple files)")
        ds = xr.open_mfdataset(
            args.inp,
            combine="by_coords",
            parallel=True,
            engine="h5netcdf"
        )

    else: 
       print("  (using open_dataset for single file)")
       ds = xr.open_dataset(
           args.inp,
           chunks={"time": args.time_chunk},
           decode_times=args.decode_times or None,
       )

    # --- Ensure we have an indexable time axis ---
    # if "time" not in ds.dims:
    #     raise ValueError("Input Dataset must have a 'time' dimension.")

    if "valid_time" in ds.coords:
        # Make valid_time the dimension (indexable), then rename to time
        ds = ds.rename({"valid_time": "time"})
        ds = ds.chunk({"time": args.time_chunk})

    # if "time" not in ds.coords:
    #     if "valid_time" in ds.coords and ds["valid_time"].dims == ("time",):
    #         # Make valid_time the dimension (indexable), then rename to time
    #         ds = ds.swap_dims({"time": "valid_time"}).rename({"valid_time": "time"})
    #         ds = ds.chunk({"time": args.time_chunk})
    #     else:
    #         raise ValueError(
    #             "Dataset has a 'time' dimension but no indexable time coordinate "
    #             "(expected valid_time(time))."
    #         )

    # Subset time if requested
    if "time" in ds:
        ds = ds.sel(time=slice(f"{args.time_start}-01-01", f"{args.time_end}-12-31"))
    else:
        raise ValueError("Input Dataset must have a 'time' dimension.")

    if args.var not in ds:
        raise KeyError(f"Variable '{args.var}' not found in {args.inp}. Available: {list(ds.data_vars)}")

    da = ds[args.var]


    # temporary: hard coded regional subset for testing
    region = args.region
    if region in REGIONS_NAMED:
        da = compute_region_mean(da, region)
    else:
        raise ValueError(f"Region '{region}' not recognized. Available: {list(REGIONS_NAMED.keys())}")


    # Compute thresholds
    thresh = compute_doy_threshold(
        da=da,
        q=args.q,
        half_window=args.half_window,
        drop_leap=args.drop_leap,
    )

    # Optional transpose ordering
    if args.transpose:
        # validate dims
        missing = [d for d in args.transpose if d not in thresh.dims]
        if missing:
            raise ValueError(f"--transpose contains dims not in output: {missing}")
        # append any remaining dims at the end in their current order
        rest = [d for d in thresh.dims if d not in args.transpose]
        thresh = thresh.transpose(*args.transpose, *rest)

    out = thresh.to_dataset()
    out.attrs.update({
        "method": args.method,
        "region": args.region,
        "quantile": args.q,
        "variable": args.var,
        "output_path_scheme": "region/dataset/method/qXX",
    })
    if args.dataset:
        out.attrs["dataset"] = args.dataset

    # Write to NetCDF (compute happens here)
    comp = dict(zlib=True, complevel=4)
    encoding = {thresh.name: comp}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f" Writing output: {output_path}")
    out.to_netcdf(output_path, encoding=encoding)

    # Close
    try:
        ds.close()
    except Exception:
        pass

if __name__ == "__main__":
    main()
