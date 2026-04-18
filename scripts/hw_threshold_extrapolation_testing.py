import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
# from dask.distributed import Client, LocalCluster
from IPython.display import Markdown, display

import seaborn as sns #type: ignore



def find_repo_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / "scripts" / "hw_threshold_evolving.py").exists():
            return path
    raise FileNotFoundError("Could not locate repo root containing scripts/hw_threshold_evolving.py")


repo_root = find_repo_root(Path.cwd())
script_dir = repo_root / "scripts"
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from hw_threshold_evolving import (
    calculate_seasonal_mean_full,
    calculate_threshold_full,
    compute_region_mean,
    ensure_indexable_time_axis,
    extrapolate_edges,
    reshape_to_year_doy,
)

if sns is not None:
    sns.set_context("talk")
plt.style.use("seaborn-v0_8-whitegrid")

FIGURES_DIR = repo_root / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# def configure_dask_client() -> tuple[Client, LocalCluster]:
#     n_workers = int(
#         os.environ.get("DASK_N_WORKERS")
#         or os.environ.get("PBS_NP")
#         or os.environ.get("NCPUS")
#         or os.cpu_count()
#         or 1
#     )
#     threads_per_worker = int(os.environ.get("DASK_THREADS_PER_WORKER", "1"))
#     memory_limit = os.environ.get("DASK_MEMORY_LIMIT", "auto")

#     cluster = LocalCluster(
#         n_workers=n_workers,
#         threads_per_worker=threads_per_worker,
#         processes=True,
#         memory_limit=memory_limit,
#         dashboard_address=None,  # type: ignore
#     )
#     client = Client(cluster)
#     print(
#         "Dask client started:",
#         f"{n_workers=} {threads_per_worker=} {memory_limit=}",
#     )
#     return client, cluster


# Dataset configuration
input_pattern = "/home/mhpereir/data-mhpereir/standard_grid_daily/REANALYSIS/ERA5/tas/tas_daily_ERA_*_2x2_bil.nc"
var = "tas"
region = "pnw_bartusek"
time_start = 1950
time_end =2020
drop_leap = True
time_chunk = 720
decode_times = False

# Threshold configuration
q = 95.0
half_year_window = 15
half_day_window = 15
# For notebook-style linear_tail parity, use 30 for climatology and 50 for threshold.
extrap_clim_length = 20
extrap_thresh_length = 20

# Benchmark crop configuration
crop_start_year = 1965
crop_end_year = 2005

# Full-record benchmark truth
truth_method = "linear_tail_single_fit"

# Benchmark methods and kwargs
benchmark_methods = ["linear_edge_shrinking", "linear_tail", "linear_tail_single_fit", "spline", "loess"]
method_kwargs = {
    "linear_edge_shrinking": {},
    "linear_tail": {},
    "linear_tail_single_fit": {},
    "spline": {"k": 3, "s": None},
    "loess": {"frac": 0.6, "it": 0},
}

# Plot controls
selected_field = "threshold"
doys_to_plot = [180, 200, 220]
diagnostic_method = "linear_tail_single_fit"

RUN_LABEL = (
    f"{region}_{var}_q{int(q)}_full{time_start}-{time_end}_"
    f"crop{crop_start_year}-{crop_end_year}"
)


def open_temperature_dataset(input_pattern, time_chunk=720, decode_times=False):
    open_kwargs = {
        "decode_times": decode_times or None,
        "engine": "h5netcdf",
        # Keep arrays lazy/Dask-backed, but avoid aggressive auto-chunking
        # before we normalize and rechunk the time axis explicitly.
        "chunks": {},
    }

    if any(char in input_pattern for char in "*?["):
        ds = xr.open_mfdataset(
            input_pattern,
            combine="by_coords",
            parallel=True,
            data_vars="minimal",
            coords="minimal", #type: ignore
            compat="override",
            **open_kwargs,
        )
    else:
        ds = xr.open_dataset(
            input_pattern,
            **open_kwargs,
        )

    ds = ensure_indexable_time_axis(ds, time_chunk=time_chunk)
    return ds


def load_region_series(
    input_pattern,
    var,
    region,
    time_start,
    time_end,
    drop_leap=True,
    time_chunk=720,
    decode_times=False,
):
    ds = open_temperature_dataset(
        input_pattern,
        time_chunk=time_chunk,
        decode_times=decode_times,
    )
    ds = ds.sel(time=slice(f"{time_start}-01-01", f"{time_end}-12-31"))

    if var not in ds:
        raise KeyError(f"Variable '{var}' not found. Available: {list(ds.data_vars)}")

    da = compute_region_mean(ds[var], region)
    da = da.compute()
    data_2d, years = reshape_to_year_doy(da, drop_leap=drop_leap)
    return data_2d, years, da, ds


def to_year_doy_da(values, years, name):
    return xr.DataArray(
        values,
        coords={"year": np.asarray(years), "dayofyear": np.arange(1, values.shape[1] + 1)},
        dims=("year", "dayofyear"),
        name=name,
    )


def save_figure(fig: plt.Figure, stem: str) -> Path: #type: ignore
    path = FIGURES_DIR / f"{stem}_{RUN_LABEL}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")
    return path


def validate_crop_window(
    years,
    crop_start_year,
    crop_end_year,
    half_year_window,
    extrap_clim_length,
    extrap_thresh_length,
    truth_method,
    benchmark_methods,
):
    years = np.asarray(years)

    if crop_start_year > crop_end_year:
        raise ValueError("crop_start_year must be <= crop_end_year.")
    if crop_start_year < years[0] or crop_end_year > years[-1]:
        raise ValueError(
            f"Crop years must stay within the loaded record: {years[0]}-{years[-1]}."
        )

    crop_mask = (years >= crop_start_year) & (years <= crop_end_year)
    crop_years = years[crop_mask]
    if crop_years.size == 0:
        raise ValueError("Crop selection returned no years.")

    min_years = 2 * half_year_window + 1
    if crop_years.size < min_years:
        raise ValueError(
            f"Crop must contain at least {min_years} years so leading and trailing edges do not overlap."
        )

    target_fit_length = max(extrap_clim_length, extrap_thresh_length)
    if crop_years.size < target_fit_length:
        warnings.warn(
            "Crop is shorter than at least one fit length; edge fits will be truncated to the cropped record.",
            stacklevel=2,
        )

    active_methods = {truth_method, *benchmark_methods}
    if "linear_tail" in active_methods:
        min_fixed_window_years = half_year_window + target_fit_length
        if crop_years.size < min_fixed_window_years:
            raise ValueError(
                "Crop is too short for notebook-style linear_tail with the current "
                f"settings: crop_years={crop_years.size}, "
                f"half_year_window={half_year_window}, "
                f"max_fit_length={target_fit_length}, "
                f"required_at_least={min_fixed_window_years}."
            )

    if crop_start_year == years[0] or crop_end_year == years[-1]:
        warnings.warn(
            "Crop touches the full-record boundary, so the truth run will itself include edge-corrected values there.",
            stacklevel=2,
        )

    return crop_mask, crop_years



data_2d, years, da_region_mean, ds_input = load_region_series(
    input_pattern=input_pattern,
    var=var,
    region=region,
    time_start=time_start,
    time_end=time_end,
    drop_leap=drop_leap,
    time_chunk=time_chunk,
    decode_times=decode_times,
)

print(f"Loaded {len(years)} complete years: {years[0]}-{years[-1]}")
print(f"Data shape: {data_2d.shape}")
print(f"Region-mean series shape: {da_region_mean.shape}")


FIELD_NAMES = ["climatology", "anom_threshold", "threshold"]


def run_evolving_pipeline_explicit(
    data_2d,
    years,
    q,
    half_year_window,
    half_day_window,
    extrap_clim_length,
    extrap_thresh_length,
    method="linear",
    method_kwargs=None,
):
    years = np.asarray(years)
    method_kwargs = dict(method_kwargs or {})

    climatology_raw_np, clim_weights_np = calculate_seasonal_mean_full(
        data_2d,
        half_year_window,
        half_day_window,
    )
    climatology_np = climatology_raw_np.copy()
    extrapolate_edges(
        climatology_np,
        years,
        clim_weights_np,
        half_year_window,
        extrap_clim_length,
        method=method,
        **method_kwargs,
    )

    anomaly_np = data_2d - climatology_np

    anom_threshold_raw_np, thresh_weights_np = calculate_threshold_full(
        anomaly_np,
        q,
        half_year_window,
        half_day_window,
    )
    anom_threshold_np = anom_threshold_raw_np.copy()
    extrapolate_edges(
        anom_threshold_np,
        years,
        thresh_weights_np,
        half_year_window,
        extrap_thresh_length,
        method=method,
        **method_kwargs,
    )

    threshold_np = climatology_np + anom_threshold_np

    return {
        "climatology_raw": to_year_doy_da(climatology_raw_np, years, "climatology_raw"),
        "climatology": to_year_doy_da(climatology_np, years, "climatology"),
        "clim_weights": to_year_doy_da(clim_weights_np, years, "clim_weights"),
        "anomaly": to_year_doy_da(anomaly_np, years, "anomaly"),
        "anom_threshold_raw": to_year_doy_da(anom_threshold_raw_np, years, "anom_threshold_raw"),
        "anom_threshold": to_year_doy_da(anom_threshold_np, years, "anom_threshold"),
        "thresh_weights": to_year_doy_da(thresh_weights_np, years, "thresh_weights"),
        "threshold": to_year_doy_da(threshold_np, years, "threshold"),
        "method": method,
        "method_kwargs": method_kwargs,
    }


def build_edge_masks(crop_years, half_year_window):
    crop_years = np.asarray(crop_years)
    n_years = crop_years.size

    leading = np.zeros(n_years, dtype=bool)
    leading[:half_year_window] = True

    trailing = np.zeros(n_years, dtype=bool)
    trailing[-half_year_window:] = True

    return {
        "leading": leading,
        "trailing": trailing,
        "combined": leading | trailing,
    }


def compute_error_metrics(error_da):
    values = np.asarray(error_da.values, dtype=float)
    return {
        "mae": float(np.nanmean(np.abs(values))),
        "rmse": float(np.sqrt(np.nanmean(values ** 2))),
        "bias": float(np.nanmean(values)),
    }


def summarize_benchmark(truth_result, benchmark_results, crop_years, half_year_window):
    crop_years = np.asarray(crop_years)
    edge_masks = build_edge_masks(crop_years, half_year_window)
    truth_crop = {field: truth_result[field].sel(year=crop_years) for field in FIELD_NAMES}

    rows = []
    for method, result in benchmark_results.items():
        for field in FIELD_NAMES:
            error = result[field] - truth_crop[field]
            for side, mask in edge_masks.items():
                side_years = crop_years[mask]
                error_side = error.sel(year=side_years)
                metrics = compute_error_metrics(error_side)
                rows.append(
                    {
                        "method": method,
                        "field": field,
                        "edge_side": side,
                        "n_years": int(side_years.size),
                        "n_points": int(error_side.size),
                        **metrics,
                    }
                )

    summary_df = pd.DataFrame(rows)
    return summary_df, truth_crop, edge_masks


def plot_edge_mean_series(field, truth_crop, benchmark_results, crop_years, edge_masks):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True, constrained_layout=True)
    side_order = ["leading", "trailing"]

    for ax, side in zip(axes, side_order):
        side_years = crop_years[edge_masks[side]]
        truth_series = truth_crop[field].sel(year=side_years).mean("dayofyear")
        ax.plot(side_years, truth_series, color="black", linewidth=3, label="truth")

        for method, result in benchmark_results.items():
            method_series = result[field].sel(year=side_years).mean("dayofyear")
            ax.plot(side_years, method_series, linewidth=2, label=method)

        ax.set_title(f"{field} | {side} edge")
        ax.set_xlabel("Year")
        ax.set_ylabel("Mean over DOY")
        ax.legend(frameon=True)

    return save_figure(fig, f"edge_mean_series_{field}")


def get_raw_fit_input_series(field, result):
    if field == "climatology":
        return result["climatology_raw"]
    if field == "anom_threshold":
        return result["anom_threshold_raw"]
    if field == "threshold":
        return result["climatology_raw"] + result["anom_threshold_raw"]
    raise ValueError(f"Unsupported field: {field}")


def get_fit_support_years(field, crop_years, extrap_clim_length, extrap_thresh_length):
    crop_years = np.asarray(crop_years)
    if field == "climatology":
        fit_length = extrap_clim_length
    elif field == "anom_threshold":
        fit_length = extrap_thresh_length
    elif field == "threshold":
        fit_length = max(extrap_clim_length, extrap_thresh_length)
    else:
        raise ValueError(f"Unsupported field: {field}")

    fit_length = min(fit_length, crop_years.size)
    return crop_years[:fit_length], crop_years[-fit_length:]


def plot_selected_doy_traces(
    field,
    doys,
    truth_crop,
    truth_result,
    benchmark_results,
    crop_years,
    edge_masks,
    extrap_clim_length=None,
    extrap_thresh_length=None,
):
    fig, axes = plt.subplots(len(doys), 1, figsize=(14, 3.5 * len(doys)), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    if extrap_clim_length is None:
        extrap_clim_length = globals()["extrap_clim_length"]
    if extrap_thresh_length is None:
        extrap_thresh_length = globals()["extrap_thresh_length"]

    lead_years = crop_years[edge_masks["leading"]]
    trail_years = crop_years[edge_masks["trailing"]]
    lead_fit_years, trail_fit_years = get_fit_support_years(
        field,
        crop_years,
        extrap_clim_length,
        extrap_thresh_length,
    )

    for ax, doy in zip(axes, doys):
        truth_full_series = truth_result[field].sel(dayofyear=doy)
        ax.scatter(
            truth_full_series["year"],
            truth_full_series,
            s=18,
            color="black",
            alpha=0.45,
            label="truth yearly",
            zorder=2,
        )
        ax.plot(crop_years, truth_crop[field].sel(dayofyear=doy), color="black", linewidth=3, label="truth")
        for method, result in benchmark_results.items():
            line, = ax.plot(crop_years, result[field].sel(dayofyear=doy), linewidth=2, label=method)
            color = line.get_color()
            raw_fit_series = get_raw_fit_input_series(field, result).sel(dayofyear=doy)

            ax.plot(
                lead_fit_years,
                raw_fit_series.sel(year=lead_fit_years),
                color=color,
                linewidth=1,
                linestyle=":",
                alpha=0.35,
            )
            ax.scatter(
                lead_fit_years,
                raw_fit_series.sel(year=lead_fit_years),
                s=28,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                alpha=0.7,
                marker="o",
            )

            ax.plot(
                trail_fit_years,
                raw_fit_series.sel(year=trail_fit_years),
                color=color,
                linewidth=1,
                linestyle=":",
                alpha=0.35,
            )
            ax.scatter(
                trail_fit_years,
                raw_fit_series.sel(year=trail_fit_years),
                s=28,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                alpha=0.7,
                marker="s",
            )

        ax.axvspan(lead_years[0], lead_years[-1], color="tab:blue", alpha=0.08)
        ax.axvspan(trail_years[0], trail_years[-1], color="tab:red", alpha=0.08)
        ax.set_title(f"{field} | DOY {doy}")
        ax.set_ylabel("Value")
        ax.legend(frameon=True, ncol=min(4, len(benchmark_results) + 1))

    axes[-1].set_xlabel("Year")
    fig.suptitle(
        "Black dots show full-record yearly truth values; open circles show leading-fit inputs; open squares show trailing-fit inputs",
        y=1.02,
        fontsize=12,
    )
    doy_label = "-".join(str(int(doy)) for doy in doys)
    return save_figure(fig, f"selected_doy_traces_{field}_doys{doy_label}")


def plot_selected_doy_climatology_truth_raw(
    doys,
    truth_result,
    benchmark_results,
    crop_years,
    edge_masks,
    extrap_clim_length=None,
):
    fig, axes = plt.subplots(len(doys), 1, figsize=(14, 3.5 * len(doys)), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    if extrap_clim_length is None:
        extrap_clim_length = globals()["extrap_clim_length"]

    truth_crop_raw = truth_result["climatology_raw"].sel(year=crop_years)
    lead_years = crop_years[edge_masks["leading"]]
    trail_years = crop_years[edge_masks["trailing"]]
    lead_fit_years, trail_fit_years = get_fit_support_years(
        "climatology",
        crop_years,
        extrap_clim_length,
        extrap_clim_length,
    )

    for ax, doy in zip(axes, doys):
        truth_full_series = truth_result["climatology_raw"].sel(dayofyear=doy)
        ax.scatter(
            truth_full_series["year"],
            truth_full_series,
            s=18,
            color="black",
            alpha=0.45,
            label="truth yearly",
            zorder=2,
        )
        ax.plot(crop_years, truth_crop_raw.sel(dayofyear=doy), color="black", linewidth=3, label="truth raw")

        for method, result in benchmark_results.items():
            line, = ax.plot(
                crop_years,
                result["climatology"].sel(dayofyear=doy),
                linewidth=2,
                label=method,
            )
            color = line.get_color()
            raw_fit_series = result["climatology_raw"].sel(dayofyear=doy)

            ax.plot(
                lead_fit_years,
                raw_fit_series.sel(year=lead_fit_years),
                color=color,
                linewidth=1,
                linestyle=":",
                alpha=0.35,
            )
            ax.scatter(
                lead_fit_years,
                raw_fit_series.sel(year=lead_fit_years),
                s=28,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                alpha=0.7,
                marker="o",
            )

            ax.plot(
                trail_fit_years,
                raw_fit_series.sel(year=trail_fit_years),
                color=color,
                linewidth=1,
                linestyle=":",
                alpha=0.35,
            )
            ax.scatter(
                trail_fit_years,
                raw_fit_series.sel(year=trail_fit_years),
                s=28,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                alpha=0.7,
                marker="s",
            )

        ax.axvspan(lead_years[0], lead_years[-1], color="tab:blue", alpha=0.08)
        ax.axvspan(trail_years[0], trail_years[-1], color="tab:red", alpha=0.08)
        ax.set_title(f"climatology truth raw vs benchmark corrected | DOY {doy}")
        ax.set_ylabel("Value")
        ax.legend(frameon=True, ncol=min(4, len(benchmark_results) + 1))

    axes[-1].set_xlabel("Year")
    fig.suptitle(
        "Black dots show full-record raw truth values; open circles show leading-fit inputs; open squares show trailing-fit inputs",
        y=1.02,
        fontsize=12,
    )
    doy_label = "-".join(str(int(doy)) for doy in doys)
    return save_figure(fig, f"selected_doy_traces_climatology_truth_raw_doys{doy_label}")


def plot_error_heatmaps(field, truth_crop, benchmark_results, crop_years, half_year_window):
    methods = list(benchmark_results.keys())
    fig, axes = plt.subplots(len(methods), 1, figsize=(15, 3.6 * len(methods)), constrained_layout=True)
    axes = np.atleast_1d(axes)

    errors = [benchmark_results[method][field] - truth_crop[field] for method in methods]
    vmax = max(float(np.nanmax(np.abs(err.values))) for err in errors)
    vmax = max(vmax, 1e-8)

    for ax, method, error in zip(axes, methods, errors):
        im = ax.imshow(
            error.values,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=[crop_years[0] - 0.5, crop_years[-1] + 0.5, 1, 365],
        )
        ax.axvspan(crop_years[0] - 0.5, crop_years[half_year_window - 1] + 0.5, color="tab:blue", alpha=0.08)
        ax.axvspan(crop_years[-half_year_window] - 0.5, crop_years[-1] + 0.5, color="tab:red", alpha=0.08)
        ax.set_title(f"{field} error: {method} - truth")
        ax.set_ylabel("DOY")

    axes[-1].set_xlabel("Year")
    fig.colorbar(im, ax=axes, shrink=0.9, label="Error") #type: ignore
    return save_figure(fig, f"error_heatmaps_{field}")


def plot_raw_vs_corrected(field, method, full_result, benchmark_results, crop_years, edge_masks):
    if field == "climatology":
        raw_key = "climatology_raw"
        corrected_key = "climatology"
    elif field == "anom_threshold":
        raw_key = "anom_threshold_raw"
        corrected_key = "anom_threshold"
    else:
        raise ValueError("field must be 'climatology' or 'anom_threshold'.")

    result = benchmark_results[method]
    truth_field = full_result[corrected_key].sel(year=crop_years)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True, constrained_layout=True)
    for ax, side in zip(axes, ["leading", "trailing"]):
        side_years = crop_years[edge_masks[side]]
        ax.plot(
            side_years,
            result[raw_key].sel(year=side_years).mean("dayofyear"),
            linestyle="--",
            linewidth=2,
            label="raw",
        )
        ax.plot(
            side_years,
            result[corrected_key].sel(year=side_years).mean("dayofyear"),
            linewidth=2.5,
            label="corrected",
        )
        ax.plot(
            side_years,
            truth_field.sel(year=side_years).mean("dayofyear"),
            color="black",
            linewidth=3,
            label="truth",
        )
        ax.set_title(f"{field} | {method} | {side} edge")
        ax.set_xlabel("Year")
        ax.set_ylabel("Mean over DOY")
        ax.legend(frameon=True)

    return save_figure(fig, f"raw_vs_corrected_{field}_{method}")



def main() -> None:
    # client, cluster = configure_dask_client()
    # ds_input = None

    # try:
    print(f"Repository root: {repo_root}")
    data_2d, years, da_region_mean, ds_input = load_region_series(
        input_pattern=input_pattern,
        var=var,
        region=region,
        time_start=time_start,
        time_end=time_end,
        drop_leap=drop_leap,
        time_chunk=time_chunk,
        decode_times=decode_times,
    )

    print(f"Loaded {len(years)} complete years: {years[0]}-{years[-1]}")
    print(f"Data shape: {data_2d.shape}")
    print(f"Region-mean series shape: {da_region_mean.shape}")

    crop_mask, crop_years = validate_crop_window(
        years,
        crop_start_year,
        crop_end_year,
        half_year_window,
        extrap_clim_length,
        extrap_thresh_length,
        truth_method,
        benchmark_methods,
    )
    crop_data_2d = data_2d[crop_mask, :]

    print(f"Cropped record: {crop_years[0]}-{crop_years[-1]} ({len(crop_years)} years)")
    print(f"Leading edge years: {crop_years[:half_year_window][0]}-{crop_years[:half_year_window][-1]}")
    print(f"Trailing edge years: {crop_years[-half_year_window:][0]}-{crop_years[-half_year_window:][-1]}")

    full_result = run_evolving_pipeline_explicit(
        data_2d=data_2d,
        years=years,
        q=q,
        half_year_window=half_year_window,
        half_day_window=half_day_window,
        extrap_clim_length=extrap_clim_length,
        extrap_thresh_length=extrap_thresh_length,
        method=truth_method,
        method_kwargs=method_kwargs.get(truth_method, {}),
    )

    benchmark_results = {}
    for method in benchmark_methods:
        benchmark_results[method] = run_evolving_pipeline_explicit(
            data_2d=crop_data_2d,
            years=crop_years,
            q=q,
            half_year_window=half_year_window,
            half_day_window=half_day_window,
            extrap_clim_length=extrap_clim_length,
            extrap_thresh_length=extrap_thresh_length,
            method=method,
            method_kwargs=method_kwargs.get(method, {}),
        )

    summary_df, truth_crop, edge_masks = summarize_benchmark(
        truth_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        half_year_window=half_year_window,
    )

    summary_view = summary_df.sort_values(["field", "edge_side", "method"]).copy()
    for metric in ["mae", "rmse", "bias"]:
        summary_view[metric] = summary_view[metric].round(3)

    print(summary_view.to_string(index=False))

    plot_edge_mean_series(
        field=selected_field,
        truth_crop=truth_crop,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
    )

    plot_selected_doy_traces(
        field=selected_field,
        doys=doys_to_plot,
        truth_crop=truth_crop,
        truth_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
        extrap_clim_length=extrap_clim_length,
        extrap_thresh_length=extrap_thresh_length,
    )

    plot_selected_doy_climatology_truth_raw(
        doys=doys_to_plot,
        truth_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
        extrap_clim_length=extrap_clim_length,
    )

    plot_error_heatmaps(
        field=selected_field,
        truth_crop=truth_crop,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        half_year_window=half_year_window,
    )

    plot_raw_vs_corrected(
        field="climatology",
        method=diagnostic_method,
        full_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
    )

    plot_raw_vs_corrected(
        field="anom_threshold",
        method=diagnostic_method,
        full_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
    )
    # finally:
    #     if ds_input is not None:
    #         try:
    #             ds_input.close()
    #         except Exception:
    #             pass

    #     try:
    #         client.close()
    #     except Exception:
    #         pass

    #     try:
    #         cluster.close()
    #     except Exception:
    #         pass


if __name__ == "__main__":
    main()
