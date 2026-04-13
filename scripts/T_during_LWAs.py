#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare LWA, LWA_a, LWA_c during temperature extremes (hot/cold) in
CanESM5 vs ERA5, using Cartopy and ensemble spread from the CanESM large ensemble.

What it does
------------
1) Loads day-of-year temperature thresholds for a given region (q=95 or q=5).
2) Builds boolean masks of extreme-temperature days (per member for CanESM; single for ERA5).
3) Opens daily LWA fields (LWA, LWA_a, LWA_c) at a given level (e.g., 500 hPa).
4) Composites LWA fields on extreme days:
   - ERA5: mean over extreme days
   - CanESM: per-member mean over extreme days → then ensemble mean + std
5) Plots normalized (CanESM − ERA5) anomaly with hatching where |anom| ≤ k·σ
   (σ = ensemble std of the CanESM composite). Uses Cartopy for nice maps.

Notes / gotchas
---------------
- Expects the same directory layout you use elsewhere. Adjust *_ROOT and threshold paths if needed.
- ERA5 leap days are removed to align to 365-day DOY thresholds.
- Region thresholds are precomputed externally (your HWthresh_block outputs).
- If a mask is empty (no extreme days), the composite becomes NaN; we warn but continue.
- Normalization is per-variable by its max |anom| across all seasons combined (here we only do ALL-SEASON composites).

Date: 2025-10-15
"""

from __future__ import annotations

import os
import glob
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Patch


import cartopy.crs as ccrs

# ------------------------------- Configuration -------------------------------

plt.rcParams.update({"font.size": 16})

# Ensemble members
ENSEMBLE_LIST: List[str] = [
    "r1i1p1f1", "r2i1p1f1", "r3i1p1f1", "r4i1p1f1", "r5i1p1f1",
    "r6i1p1f1", "r7i1p1f1", "r8i1p1f1", "r9i1p1f1", "r10i1p1f1",
    "r1i1p2f1", "r2i1p2f1", "r3i1p2f1", "r4i1p2f1", "r5i1p2f1",
    "r6i1p2f1", "r7i1p2f1", "r8i1p2f1", "r9i1p2f1", "r10i1p2f1"]


# LWA variables
VAR_NAMES: List[str] = ["LWA", "LWA_a", "LWA_c"]
ZG_COORD: int = 500

# Period and latitude band (to match existing practice)
TIME_SLICE = slice("1970-01-01", "2014-12-31")
LAT_SLICE  = slice(20, 85)  # 20–90°N

# REGIONs (consistent with your threshold files)
REGIONS: dict[str, Tuple[slice, slice]] = {
    "canada":       (slice(40, 70), slice(-140,    -60)),
    "canada_north": (slice(55, 70), slice(-140, -60)),
    "canada_south": (slice(40, 55), slice(-140, -60)),
    "west":       (slice(40, 70), slice(-140,    -113.33)),
    "west_north": (slice(55, 70), slice(-140, -113.33)),
    "west_south": (slice(40, 55), slice(-140, -113.33)),
    "central":       (slice(40, 70), slice(-113.33, -88.66)),
    "central_north": (slice(55, 70), slice(-113.33, -88.66)),
    "central_south": (slice(40, 55), slice(-113.33, -88.66)),
    "east":       (slice(40, 70), slice(-88.66,  -60)),
    "east_north": (slice(55, 70), slice(-88.66, -60)),
    "east_south": (slice(40, 55), slice(-88.66, -60))
}

SEASON_NAMES = {"DJF", "MAM", "JJA", "SON"}

# Root paths (adapt if needed)
CANESM_LWA_ROOT = "/home/mhpereir/data-mhpereir/LWA_calculation/outputs/CanESM5/historical"
ERA5_LWA_ROOT   = "/home/mhpereir/data-mhpereir/LWA_calculation/outputs/ERA5"


LWA_THRESH_ROOT = "/space/hall5/sitestore/eccc/crd/ccrn/users/mpw000/development/HW_analysis/lwa_thresholds"
HW_THRESH_ROOT     = "/space/hall5/sitestore/eccc/crd/ccrn/users/mpw000/development/HW_analysis/thresholds"
ERA5_TAS_ROOT   = "/space/hall5/sitestore/eccc/crd/ccrn/users/mpw000/data/ERA5/v1/day/tas"
CANESM_TAS_ROOT = "/space/hall5/sitestore/eccc/crd/ccrn/users/mpw000/data/CMIP6/CMIP/CCCma/CanESM5/historical"

OUTPUT_PATH = "/space/hall5/sitestore/eccc/crd/ccrn/users/mpw000/development/HW_analysis/plots/T_composites"

# Plot options
HATCH_K: float = 2.0
PROJ = ccrs.EqualEarth()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DOY percentile threshold from ±N-day windows across all years.")
    p.add_argument("--region", type=str, required=True, choices=list(REGIONS.keys()),
                   help="Region name to subset over (and average over lat/lon).")
    p.add_argument("--season", type=str, required=True, help="Season to analyze.", choices=SEASON_NAMES.union({None}))
    return p.parse_args()



# ------------------------------- I/O utilities -------------------------------

def open_thresh_canesm(var: str, q: int, region_key: str, ensemble_list: List[str]) -> xr.DataArray:
    """Open DOY thresholds for CanESM: dims (member, dayofyear).
    var_name inside files is e.g. "tas_thresh_p95_win31".
    """
    files_by_member = []
    for m in ensemble_list:
        fp = f"{HW_THRESH_ROOT}/CanESM5_HWthresh_block_1970_2014_{var}_q{q}_{region_key}_{m}.nc"
        files = sorted(glob.glob(fp))
        if not files:
            raise FileNotFoundError(f"No CanESM threshold for {m}: {fp}")
        files_by_member.append(files)

    ds = xr.open_mfdataset(
        files_by_member,
        combine="nested",
        concat_dim=["member", "time"],  # files are typically one per member (and possibly one time file)
        parallel=True,
        engine="h5netcdf",
        chunks={"time": 365},
    )
    ds = ds.assign_coords(member=("member", ensemble_list))

    vname = f"{var}_thresh_p{q}_win31"
    # Some threshold builders store a (dayofyear) coordinate; build one if needed
    da = ds[vname]
    if "dayofyear" not in da.dims:
        # Expect a 365-day vector repeated; convert using time if present
        if "time" in da.dims:
            day = xr.DataArray(da["time"].dt.dayofyear.values, dims=("time",))
            da = da.groupby(day).mean("time").rename({"group": "dayofyear"})
        else:
            raise ValueError("Cannot infer dayofyear dimension from threshold file.")
    return da


def open_thresh_era5(var: str, q: int, region_key: str) -> xr.DataArray:
    fp = f"{HW_THRESH_ROOT}/ERA5_HWthresh_block_1970_2014_{var}_q{q}_{region_key}.nc"
    ds = xr.open_dataset(fp, engine="h5netcdf") # type: ignore
    vname = f"{var}_thresh_p{q}_win31"
    da = ds[vname]
    print('printing on open')
    print(da)
    return da


def open_tas_canesm(ensemble_list: List[str]) -> xr.DataArray:
    files_by_member = []
    for m in ensemble_list:
        fp = (
            f"{CANESM_TAS_ROOT}/{m}/day/tas/gn/v20190429/"
            f"tas_day_CanESM5_historical_{m}_gn_18500101-20141231_2x2_bil.nc"
        )
        files = sorted(glob.glob(fp))
        if not files:
            raise FileNotFoundError(f"No CanESM tas for {m}: {fp}")
        files_by_member.append(files)

    ds = xr.open_mfdataset(
        files_by_member,
        combine="nested",
        concat_dim=["member", "time"],
        parallel=True,
        engine="h5netcdf",
        chunks={"time": 365},
    )
    ds = ds.sel(time=TIME_SLICE)
    ds = ds.assign_coords(member=("member", ensemble_list))
    # Remove Feb 29 to keep 365-day calendar for DOY mapping
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    return ds["tas"].sel(lat=LAT_SLICE)


def open_tas_era5() -> xr.DataArray:
    fp = f"{ERA5_TAS_ROOT}/ERA5_CMOR6_v1_day_tas_*_2x2_bil.nc"
    files = sorted(glob.glob(fp))
    if not files:
        raise FileNotFoundError("No ERA5 tas files found.")
    ds = xr.open_mfdataset(files, combine="by_coords", parallel=True, engine="h5netcdf", chunks={"time": 365})
    ds = ds.sel(time=TIME_SLICE)
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    return ds["tas"].sel(lat=LAT_SLICE)


def open_lwa_canesm(ensemble_list: List[str], zg_coord: int) -> xr.Dataset:
    files_by_member = []
    for m in ensemble_list:
        fp = f"{CANESM_LWA_ROOT}/z{zg_coord}/LWA_day_CanESM5_historical_{m}_2deg.{zg_coord}.nc"
        files = sorted(glob.glob(fp))
        if not files:
            raise FileNotFoundError(f"No CanESM LWA for {m}: {fp}")
        files_by_member.append(files)

    ds = xr.open_mfdataset(
        files_by_member,
        combine="nested",
        concat_dim=["member", "time"],
        parallel=True,
        engine="h5netcdf",
        join="inner"
    )

    ds = ds.sel(time=TIME_SLICE)
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    ds = ds.assign_coords(member=("member", ensemble_list))
    ds = ds.sel(lat=LAT_SLICE)
    ds = ds.chunk({"time": 365, "member": 1, "lat": 35, "lon": 180})
    return ds


def open_lwa_era5(zg_coord: int) -> xr.Dataset:
    fp = f"{ERA5_LWA_ROOT}/z{zg_coord}/LWA_day_era5_*.2deg.{zg_coord}.nc"
    files = sorted(glob.glob(fp))
    if not files:
        raise FileNotFoundError("No ERA5 LWA files found.")
    ds = xr.open_mfdataset(files, parallel=True, engine="h5netcdf")
    ds = ds.sel(time=TIME_SLICE)
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    ds = ds.sel(lat=LAT_SLICE)
    ds = ds.chunk({"time": 365, "lat": 35, "lon": 180})
    return ds


def open_lwa_thresh_canesm(ensemble_list, q, zg, region):
    path_to_data = LWA_THRESH_ROOT
    
    files_by_MEMBER = []
    for m in ensemble_list:
        filepat = f"{path_to_data}/CanESM5_LWAthresh_block_1970_2014_q{q}_{region}_{m}.{zg}.nc"
        files = sorted(glob.glob(filepat))
        if not files:
            raise FileNotFoundError(f"No files matched for {m}")
        files_by_MEMBER.append(files)

    # 2) Open all lazily and stack along new 'MEMBER' then 'time'
    ds_CanESM = xr.open_mfdataset(
        files_by_MEMBER,
        combine="nested",
        concat_dim=["member", "time"],   # first stacks MEMBERs, then concatenates their time files
        parallel=True,
        engine="h5netcdf",
        chunks={"time": 365}             # tune to your chunking (e.g., ~1 year per chunk)
    )

    # 3) Give the MEMBER axis meaningful labels
    ds_CanESM = ds_CanESM.assign_coords(member=("member", ensemble_list))
    #VAR_name = f"{VAR}_thresh_p{Q}_win31"
    return ds_CanESM#[VAR_name]


def open_lwa_thresh_era5(q, zg, region):
    path_to_data = LWA_THRESH_ROOT


    filepat = f"{path_to_data}/ERA5_LWAthresh_block_1970_2014_q{q}_{region}.{zg}.nc"

    # 2) Open all lazily and stack along new 'MEMBER' then 'time'
    ds_ERA5 = xr.open_dataset(
        filepat,
        engine="h5netcdf",
        chunks={"time": 365}             # tune to your chunking (e.g., ~1 year per chunk)
    )

    # 3) Give the MEMBER axis meaningful labels
    return ds_ERA5


# ------------------------------- Computation ---------------------------------

def region_mean_var(ds: xr.Dataset | xr.DataArray, region_key: str) -> xr.Dataset | xr.DataArray:
    """Area-mean tas over the given region.
    For CanESM: returns (var, member, time); for ERA5: (var, time).
    """
    lat_slice, lon_slice = REGIONS[region_key]
    ds_region = ds.sel(lat=lat_slice, lon=lon_slice)

    weights = np.cos(np.deg2rad(ds_region.lat))
    return ds_region.weighted(weights).mean(dim=["lat", "lon"])


# def smooth_doy_threshold(da_doy: xr.Dataset, win: int = 7) -> xr.Dataset:
#     """Center-rolling mean over dayofyear coordinate."""
#     return da_doy.rolling(dayofyear=win, center=True).mean()


def smooth_doy_threshold(ds_doy: xr.Dataset, win: int = 7) -> xr.Dataset:
    """
    Compute a centered rolling mean over 'dayofyear', wrapping around year boundaries.

    Parameters
    ----------
    da_doy : xr.DataArray
        Input array with coordinate 'dayofyear' (length 365 or 366).
    win : int
        Window size (must be odd). Default 7 for ±3 days.

    Returns
    -------
    xr.DataArray
        Smoothed array of same length (dayofyear) as input.
    """
    if win % 2 == 0:
        raise ValueError("Window length must be odd for a centered mean.")

    half = win // 2
    n = ds_doy.sizes["dayofyear"]

    # Wrap around the edges by concatenating tail + main + head
    padded = xr.concat(
        [ds_doy.isel(dayofyear=slice(-half, None)), ds_doy, ds_doy.isel(dayofyear=slice(0, half))],
        dim="dayofyear"
    )

    # Perform centered rolling mean on the padded array
    rolled = padded.rolling(dayofyear=win, center=True).mean()

    # Slice back to the original 365-day range (middle section)
    result = rolled.isel(dayofyear=slice(half, n + half))

    # Restore coordinate (1..365)
    result = result.assign_coords(dayofyear=ds_doy.dayofyear)

    if "time" in result.dims:
        result = result.isel(time=0)

    return result


def select_season_time(da: xr.Dataset | xr.DataArray, season: str | None) -> xr.Dataset | xr.DataArray:
    """Return DA subset to a given season by time; season one of DJF/MAM/JJA/SON or None."""
    if season is None:
        return da
    if season not in SEASON_NAMES:
        raise ValueError(f"Unknown season {season}; choose from {SEASON_NAMES}.")
    return da.sel(time=da.time.dt.season == season)

# def circular_rolling_mean(da_doy: xr.DataArray, dim="dayofyear", window=7) -> xr.DataArray:
#     """Periodic rolling mean along `dim` using wrap-around shifts.
#     Works with dask, preserves other dims (e.g., member)."""
#     if window % 2 == 0:
#         raise ValueError("Use an odd window so it's symmetric (e.g., 31).")
#     h = window // 2
#     shifts = range(-h, h + 1)
#     # roll_coords=False keeps your dayofyear coords fixed (1..365)
#     stacked = xr.concat([da_doy.roll({dim: s}, roll_coords=False) for s in shifts], dim="_win")
#     out = stacked.mean("_win")
#     return out


def build_extreme_mask(series: xr.DataArray, thresh_doy: xr.DataArray) -> xr.DataArray:
    """Return boolean mask over 'time' where series exceeds (hot) or falls below (cold) the DOY threshold.
    - series dims: (time) or (member, time)
    - thresh_doy dims: (dayofyear) or (member, dayofyear)
    Output dims mirror series dims.
    """
    mask = series.groupby("time.dayofyear") > thresh_doy
    return mask


# def _align_mask_to_da(mask: xr.DataArray, da: xr.DataArray) -> xr.DataArray:
#     # normalize timestamps (strip hours) on both
#     # correcting mismatched time coords (e.g. 12:00 vs 00:00)
#     if "time" in mask.coords:
#         mask = mask.assign_coords(time=mask.time.dt.floor("D"))
#     if "time" in da.coords:
#         da   = da.assign_coords(time=da.time.dt.floor("D"))

#     mask = mask.reindex(time=da["time"])  # exact label match now
#     return mask.astype(bool)

def composite_on_mask(da: xr.DataArray, mask: xr.DataArray) -> xr.DataArray:
    # if "member" in da.dims:
    #     pass
    # else: #selects for ERA5
    #     mask = _align_mask_to_da(mask, da)
    # sanity: ensure we actually have some True after alignment
    ntrue = np.int64(mask.sum().compute() if hasattr(mask.data, "compute") else mask.sum())
    if ntrue == 0:
        print("[warn] composite_on_mask: mask has zero True after time alignment")
    return da.where(mask).mean("time")


# --------------------------------- Plotting ----------------------------------

def plot_base_lwa_panel(
    composites_canesm: Dict[str, xr.DataArray], # each (member, lat, lon)
    composites_era5: Dict[str, xr.DataArray], # each (lat, lon)
    out_png: str,
    season: Optional[str] = None,
    region: str = "canada",
    title_suffix: str = "base LWA composites"
    ) -> None:
    """Plot ERA5 and CanESM base composites side-by-side (2 columns) for LWA, LWA_a, LWA_c.
    Left column: ERA5 composite; Right column: CanESM ensemble-mean composite.
    A separate colorbar is used for each row, with vmax taken from the max of both panels.
    """
    nrows, ncols = 3, 2
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(nrows=nrows, ncols=ncols, figure=fig, hspace=0.15, wspace=0.04)

    cmap = mpl.colormaps.get_cmap("magma")

    for i, v in enumerate(VAR_NAMES):
        era = composites_era5[v]
        can = composites_canesm[v].mean("member")
        vmax = float(np.nanmax([era.compute().values, can.compute().values]))
        vmin = float(np.nanmin([era.compute().values, can.compute().values]))
        if not np.isfinite(vmax) or vmax == 0.0:
            vmax = 1.0


        # ERA5 panel (left)
        ax0 = fig.add_subplot(gs[i, 0], projection=PROJ)
        era.plot.pcolormesh(
        ax=ax0, x="lon", y="lat", transform=ccrs.PlateCarree(),
        cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, add_labels=False,
        shading="nearest", rasterized=True,
        )
        ax0.coastlines(linewidth=0.5, color="0.35") # type: ignore
        ax0.set_title(f"ERA5 {v}")

        # Plot outline of selected region as red rectangle
        lat_slice, lon_slice = REGIONS[region]
        rect_lats = [lat_slice.start, lat_slice.stop, lat_slice.stop, lat_slice.start, lat_slice.start]
        rect_lons = [lon_slice.start, lon_slice.start, lon_slice.stop, lon_slice.stop, lon_slice.start]
        ax0.plot(rect_lons, rect_lats, color="red", linewidth=2, transform=ccrs.PlateCarree())

        # CanESM mean (right)
        ax1 = fig.add_subplot(gs[i, 1], projection=PROJ)
        can.plot.pcolormesh(
        ax=ax1, x="lon", y="lat", transform=ccrs.PlateCarree(),
        cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, add_labels=False,
        shading="nearest", rasterized=True,
        )
        ax1.coastlines(linewidth=0.5, color="0.35") # type: ignore
        ax1.set_title(f"CanESM mean {v}")
        ax1.plot(rect_lons, rect_lats, color="red", linewidth=2, transform=ccrs.PlateCarree())

        # Row colorbar spanning both columns
        cax = fig.add_axes([0.92, 0.72 - i*0.31, 0.015, 0.22]) # rough placement per row #type: ignore
        sm = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
        cbar.set_label(f"TAS [K]")

    fig.suptitle(f"TAS composites during {title_suffix}", y=0.995, fontsize=18, fontweight="bold")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly_panel(
    composites_canesm: Dict[str, xr.DataArray],  # each (member, lat, lon)
    # ds_canesm: xr.DataArray,  # each (member, lat, lon)
    composites_era5: Dict[str, xr.DataArray],    # each (lat, lon)
    # ds_era5: xr.DataArray,    # each (lat, lon)
    region: str,
    season: str,
    out_png: str,
    hatch_k: float = HATCH_K,
    title_suffix: str = "hot days (q=95)"
) -> None:

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(nrows=3, ncols=1, figure=fig, hspace=0.08)

    cmap = mpl.colormaps.get_cmap("RdBu_r")

    # Compute normalization per variable using max |anom| across all vars for stability
    max_abs = 0.0
    anoms: Dict[str, xr.DataArray] = {}
    stds: Dict[str, xr.DataArray]  = {}

    # compute seasonal climatology to get anomalies
    # era_seasonal = select_season_time(ds_era5, season) 
    # era_seasonal = era_seasonal.mean("time")

    # can_seasonal = select_season_time(ds_canesm, season)
    # can_seasonal = can_seasonal.mean("time")

    
    for i, v in enumerate(VAR_NAMES):
        era = composites_era5[v]
        can = composites_canesm[v]

        # era = era - era_seasonal
        # can = can - can_seasonal

        anom_per_mem  = can - era 
        anom_ens_mean = anom_per_mem.mean("member")
        anom_ens_std  = anom_per_mem.std("member")

        if isinstance(anom_ens_mean, xr.DataArray) and isinstance(anom_ens_std, xr.DataArray):
            anoms[v] = anom_ens_mean
            stds[v]  = anom_ens_std
        else:
            raise ValueError("Anomaly computations did not yield DataArray results.")

        try:
            m = float(np.nanmax(np.abs(anom_ens_mean.values)))
        except Exception:
            # fallback if values not available or shape unexpected
            m = 0.0
        if np.isfinite(m):
            max_abs = max(max_abs, m)
        

    # for v in VAR_NAMES:
    #     ens_mean = composites_canesm[v].mean("member")
    #     ens_std  = composites_canesm[v].std("member")
    #     anom = (ens_mean - composites_era5[v])# / ens_mean
    #     anoms[v] = anom
    #     stds[v]  = ens_std
    #     m = float(np.nanmax(np.abs(anom.values))) if anom.size > 0 else 0.0
    #     if np.isfinite(m):
    #         max_abs = max([max_abs, m])

    # if max_abs == 0.0:
    #     max_abs = 1.0

    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    for i, v in enumerate(VAR_NAMES):
        ax = fig.add_subplot(gs[i, 0], projection=PROJ)
        a = anoms[v]
        s = stds[v]
        # main field
        a.plot.pcolormesh(
            ax=ax, x="lon", y="lat",
            transform=ccrs.PlateCarree(),
            cmap=cmap, norm=norm,
            add_colorbar=False, add_labels=False,
            shading="nearest", rasterized=True,
        )
        ax.coastlines(linewidth=0.5, color="0.35") # type: ignore
        ax.set_title(f"{v}: CanESM − ERA5", fontsize=16)

        lat_slice, lon_slice = REGIONS[region]
        rect_lats = [lat_slice.start, lat_slice.stop, lat_slice.stop, lat_slice.start, lat_slice.start]
        rect_lons = [lon_slice.start, lon_slice.start, lon_slice.stop, lon_slice.stop, lon_slice.start]
        ax.plot(rect_lons, rect_lats, color="red", linewidth=2, transform=ccrs.PlateCarree())

        # zero contour
        ax.contour(a["lon"], a["lat"], a, levels=[0], colors="k", linewidths=0.6, transform=ccrs.PlateCarree())

        # hatching |anom| ≤ k·σ
        mask = (np.abs(a) <= hatch_k * s).where(~np.isnan(s), False) #type: ignore
        ax.contourf(
            mask["lon"], mask["lat"], mask.astype(int),
            levels=[-0.5, 0.5, 1.5],
            hatches=["", "////"], colors="none",
            transform=ccrs.PlateCarree(),
        )

    # shared colorbar
    cax = fig.add_axes([0.12, 0.05, 0.76, 0.025]) #type: ignore
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("CanESM − ERA5")

    # hatch_proxy = Patch(facecolor="none", edgecolor="0.25", hatch="////", label=fr"|anom| ≤ {hatch_k}×σ")
    # fig.legend(handles=[hatch_proxy], loc="lower right", bbox_to_anchor=(0.98, 0.02), frameon=False)

    fig.suptitle(f"TAS composite anomaly during {title_suffix}", y=0.995, fontsize=18, fontweight="bold")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly_panel_seasonal(
    composites_canesm: Dict[str, xr.DataArray],  # each (member, lat, lon)
    # ds_canesm: xr.DataArray,  # each (member, lat, lon)
    composites_era5: Dict[str, xr.DataArray],    # each (lat, lon)
    # ds_era5: xr.DataArray,    # each (lat, lon)
    region: str,
    season: str,
    out_png: str,
    hatch_k: float = HATCH_K,
    title_suffix: str = "hot days (q=95)"
) -> None:

    nrows, ncols = 3, 2
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(nrows=nrows, ncols=ncols, figure=fig, hspace=0.15, wspace=0.04)

    cmap = mpl.colormaps.get_cmap("RdBu_r")

    # compute seasonal climatology to get anomalies
    # era_seasonal = select_season_time(ds_era5, season) 
    # era_seasonal = era_seasonal.mean("time")

    # can_seasonal = select_season_time(ds_canesm, season)
    # can_seasonal = can_seasonal.mean("time").mean("member")

    
    for i, v in enumerate(VAR_NAMES):
        era = composites_era5[v]
        can = composites_canesm[v].mean("member")

        # era = era - era_seasonal
        # can = can - can_seasonal

        vmax = float(np.nanpercentile([np.abs(era), np.abs(can)], 99))
        vmin = -vmax
    

        # ERA5 panel (left)
        ax0 = fig.add_subplot(gs[i, 0], projection=PROJ)
        era.plot.pcolormesh( # type: ignore
        ax=ax0, x="lon", y="lat", transform=ccrs.PlateCarree(),
        cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, add_labels=False,
        shading="nearest", rasterized=True,
        )
        ax0.coastlines(linewidth=0.5, color="0.35") # type: ignore
        ax0.set_title(f"ERA5 {v}")

        # Plot outline of selected region as red rectangle
        lat_slice, lon_slice = REGIONS[region]
        rect_lats = [lat_slice.start, lat_slice.stop, lat_slice.stop, lat_slice.start, lat_slice.start]
        rect_lons = [lon_slice.start, lon_slice.start, lon_slice.stop, lon_slice.stop, lon_slice.start]
        ax0.plot(rect_lons, rect_lats, color="red", linewidth=2, transform=ccrs.PlateCarree())

        # CanESM mean (right)
        ax1 = fig.add_subplot(gs[i, 1], projection=PROJ)
        can.plot.pcolormesh( #type: ignore
        ax=ax1, x="lon", y="lat", transform=ccrs.PlateCarree(),
        cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, add_labels=False,
        shading="nearest", rasterized=True,
        )
        ax1.coastlines(linewidth=0.5, color="0.35") # type: ignore
        ax1.set_title(f"CanESM mean {v}")
        ax1.plot(rect_lons, rect_lats, color="red", linewidth=2, transform=ccrs.PlateCarree())

        # Row colorbar spanning both columns
        cax = fig.add_axes([0.92, 0.72 - i*0.31, 0.015, 0.22]) # rough placement per row #type: ignore
        sm = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
        cbar.set_label(f"TAS [K]")

    fig.suptitle(f"TAS anomaly during wavy days {title_suffix}", y=0.995, fontsize=18, fontweight="bold")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)



# --------------------------------- Pipeline ----------------------------------

def main(
    region: str = "central",
    q: int = 90,
    season: str = "all",  # placeholder if you want seasonal later
    use_coslat_weights: bool = False,  # placeholder if you want area weighting later
    out_prefix: Optional[str] = None,
):
    assert region in REGIONS, f"Unknown region '{region}'."
    if out_prefix is None:
        out_prefix = f"{OUTPUT_PATH}/TAS_extremes_CanESM_minus_ERA5.zg{ZG_COORD}.{region}.{season}"

    # --- Open temperature ---
    tas_canesm = open_tas_canesm(ENSEMBLE_LIST)
    tas_era5   = open_tas_era5()

    # --- Open LWA fields ---
    lwa_can = open_lwa_canesm(ENSEMBLE_LIST, ZG_COORD)   # (member, time, lat, lon)
    lwa_era = open_lwa_era5(ZG_COORD)                    # (time, lat, lon)

    # --- Open LWA thresholds ---
    lwa_thresh_can = open_lwa_thresh_canesm(ENSEMBLE_LIST, q, ZG_COORD, region)
    lwa_thresh_era = open_lwa_thresh_era5(q, ZG_COORD, region)

    #smooth thresholds
    thr_can  = smooth_doy_threshold(lwa_thresh_can)  # (member, dayofyear)
    thr_era  = smooth_doy_threshold(lwa_thresh_era)  # (dayofyear)

     # season subset of LWA means
    lwa_can = select_season_time(lwa_can, season)
    lwa_era = select_season_time(lwa_era, season)

    lwa_mean_canesm = region_mean_var(lwa_can, region)  # (var, member, time)
    lwa_mean_era5   = region_mean_var(lwa_era, region)  # (var, time)

    # match time axis of LWA and TAS
    tas_era5 = tas_era5.assign_coords(time=tas_era5.time.dt.floor("D"))
    
    #check time length is the same
    if tas_canesm.sizes["time"] != tas_era5.sizes["time"]:
        raise ValueError("CanESM and ERA5 time lengths do not match after removing leap days.")

    tas_canesm_clim = tas_canesm.groupby("time.dayofyear").mean("time")
    tas_era5_clim   = tas_era5.groupby("time.dayofyear").mean("time")

    tas_canesm_anom = tas_canesm.groupby("time.dayofyear") - tas_canesm_clim
    tas_era5_anom   = tas_era5.groupby("time.dayofyear") - tas_era5_clim

    comps_can = {}
    comps_era = {}
    for lwa_var in VAR_NAMES:
        # align time axis with ERA5
        lwa_era[lwa_var] = lwa_era[lwa_var].assign_coords(time=lwa_era[lwa_var].time.dt.floor("D"))
        lwa_era[lwa_var] = lwa_era[lwa_var].reindex(time=tas_era5["time"])  # exact label match no

        mask_can  = build_extreme_mask(lwa_mean_canesm[lwa_var], thr_can[lwa_var])
        mask_era  = build_extreme_mask(lwa_mean_era5[lwa_var],   thr_era[lwa_var])

        print("number of extreme LWA days (CanESM, ERA5):", np.sum(mask_can.values),  np.sum(mask_era.values))

        comp_can = composite_on_mask(tas_canesm_anom, mask_can).compute()  # (member, lat, lon)
        comp_era = composite_on_mask(tas_era5_anom, mask_era).compute()  # (lat, lon)

        # warn if empty
        if np.all(~np.isfinite(comp_can.values)):
            print(f"[warn] CanESM composite for {lwa_var} is NaN everywhere (empty mask?)")
        if np.all(~np.isfinite(comp_era.values)):
            print(f"[warn] ERA5 composite for {lwa_var} is NaN everywhere (empty mask?)")

        comps_can[lwa_var] = comp_can
        comps_era[lwa_var] = comp_era

        
    # base panel
    plot_base_lwa_panel(
        comps_can, comps_era,
        out_png=f"{out_prefix}.base.png",
        season=season,
        region=region,
        title_suffix=f"regional wavy days (q={q}; {season})"
    )

    plot_anomaly_panel_seasonal(
        composites_canesm=comps_can,
        # ds_canesm=tas_canesm,
        composites_era5=comps_era,
        # ds_era5=tas_era5,
        region=region,
        season=season,
        out_png=f"{out_prefix}.clim.png",
        title_suffix=f" (q={q}; {season})"
    )

    plot_anomaly_panel(
        composites_canesm=comps_can,
        # ds_canesm=tas_canesm,
        composites_era5=comps_era,
        # ds_era5=tas_era5,
        region=region,
        season=season,
        out_png=f"{out_prefix}.png",
        title_suffix=f"regional wavy days (q={q}; {season})")

if __name__ == "__main__":
    # Example: region "west", hot and cold
    args = parse_args()
    main(region=args.region, season=args.season, )
