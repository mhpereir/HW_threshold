import argparse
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

plt.rcParams.update({
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "figure.titlesize": 20,
})

def find_repo_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / "scripts" / "hw_threshold_evolving.py").exists():
            return path
    raise FileNotFoundError("Could not locate repo root containing scripts/hw_threshold_evolving.py")


repo_root = find_repo_root(Path(__file__).resolve().parent)
script_dir = repo_root / "scripts"
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from hw_threshold_evolving import (
    REGIONS_NAMED,
    calculate_seasonal_mean_full,
    calculate_threshold_full,
    compute_region_mean,
    ensure_indexable_time_axis,
    extrapolate_edges,
    reshape_to_year_doy,
)
from hw_output_paths import DATASET_CHOICES, format_quantile_tag

if sns is not None:
    sns.set_context("talk")
plt.style.use("seaborn-v0_8-whitegrid")

FIGURES_DIR = repo_root / "figures"
RUN_LABEL = "hw_threshold_extrapolation_testing"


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


DEFAULT_INPUT_PATTERN = "/home/mhpereir/data-mhpereir/standard_grid_daily/REANALYSIS/ERA5/tas/tas_daily_ERA_*_2x2_bil.nc"
DEFAULT_VAR = "tas"
DEFAULT_REGION = "pnw_bartusek"
DEFAULT_TIME_START = 1950
DEFAULT_TIME_END = 2020
DEFAULT_DROP_LEAP = True
DEFAULT_TIME_CHUNK = 720
DEFAULT_DECODE_TIMES = False

DEFAULT_Q = 95.0
DEFAULT_HALF_YEAR_WINDOW = 15
DEFAULT_HALF_DAY_WINDOW = 15
DEFAULT_EXTRAP_CLIM_LENGTH = 20
DEFAULT_EXTRAP_THRESH_LENGTH = 20

DEFAULT_CROP_START_YEAR = 1965
DEFAULT_CROP_END_YEAR = 2005

DEFAULT_TRUTH_METHOD = "linear_tail_single_fit"
DEFAULT_BENCHMARK_METHODS = ["linear_tail_single_fit", "spline", "loess"]
METHOD_KWARGS = {
    "linear_edge_shrinking": {},
    "linear_tail": {},
    "linear_tail_single_fit": {},
    "spline": {"k": 3, "s": None},
    "loess": {"frac": 0.6, "it": 0},
}

DEFAULT_SELECTED_FIELD = "threshold"
DEFAULT_DOYS_TO_PLOT = [180, 200, 220]
DEFAULT_DIAGNOSTIC_METHOD = "linear_tail_single_fit"

input_pattern = DEFAULT_INPUT_PATTERN
var = DEFAULT_VAR
region = DEFAULT_REGION
time_start = DEFAULT_TIME_START
time_end = DEFAULT_TIME_END
drop_leap = DEFAULT_DROP_LEAP
time_chunk = DEFAULT_TIME_CHUNK
decode_times = DEFAULT_DECODE_TIMES
q = DEFAULT_Q
half_year_window = DEFAULT_HALF_YEAR_WINDOW
half_day_window = DEFAULT_HALF_DAY_WINDOW
extrap_clim_length = DEFAULT_EXTRAP_CLIM_LENGTH
extrap_thresh_length = DEFAULT_EXTRAP_THRESH_LENGTH
crop_start_year = DEFAULT_CROP_START_YEAR
crop_end_year = DEFAULT_CROP_END_YEAR
truth_method = DEFAULT_TRUTH_METHOD
benchmark_methods = list(DEFAULT_BENCHMARK_METHODS)
selected_field = DEFAULT_SELECTED_FIELD
doys_to_plot = list(DEFAULT_DOYS_TO_PLOT)
diagnostic_method = DEFAULT_DIAGNOSTIC_METHOD


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark evolving HW threshold edge-extrapolation methods.",
    )
    p.add_argument("--in", dest="inp", default=DEFAULT_INPUT_PATTERN,
                   help="Input NetCDF path or glob pattern.")
    p.add_argument("--var", default=DEFAULT_VAR,
                   help="Temperature variable name.")
    p.add_argument("--q", type=float, default=DEFAULT_Q,
                   help="Percentile to compute.")
    p.add_argument("--time-start", type=int, default=DEFAULT_TIME_START,
                   help="Start year of the full record.")
    p.add_argument("--time-end", type=int, default=DEFAULT_TIME_END,
                   help="End year of the full record.")
    p.add_argument("--half-day-window", type=int, default=DEFAULT_HALF_DAY_WINDOW,
                   help="Half-window on DOY axis.")
    p.add_argument("--half-year-window", type=int, default=DEFAULT_HALF_YEAR_WINDOW,
                   help="Half-window on year axis.")
    p.add_argument("--extrap-clim-length", type=int, default=DEFAULT_EXTRAP_CLIM_LENGTH,
                   help="Fit length for climatology edge extrapolation.")
    p.add_argument("--extrap-thresh-length", type=int, default=DEFAULT_EXTRAP_THRESH_LENGTH,
                   help="Fit length for threshold edge extrapolation.")
    p.add_argument("--region", default=DEFAULT_REGION, choices=list(REGIONS_NAMED.keys()),
                   help="Region to subset and average over.")
    p.add_argument("--crop-start-year", type=int, default=DEFAULT_CROP_START_YEAR,
                   help="Start year for the benchmark crop window.")
    p.add_argument("--crop-end-year", type=int, default=DEFAULT_CROP_END_YEAR,
                   help="End year for the benchmark crop window.")
    p.add_argument("--truth-method", default=DEFAULT_TRUTH_METHOD, choices=list(METHOD_KWARGS.keys()),
                   help="Method used for the full-record reference run.")
    p.add_argument("--benchmark-methods", nargs="+", default=list(DEFAULT_BENCHMARK_METHODS),
                   choices=list(METHOD_KWARGS.keys()),
                   help="Methods to benchmark on the cropped record.")
    p.add_argument("--selected-field", default=DEFAULT_SELECTED_FIELD, choices=["climatology", "anom_threshold", "threshold"],
                   help="Field used for the summary plots.")
    p.add_argument("--doys-to-plot", nargs="+", type=int, default=list(DEFAULT_DOYS_TO_PLOT),
                   help="DOY values to use in trace plots.")
    p.add_argument("--diagnostic-method", default=DEFAULT_DIAGNOSTIC_METHOD, choices=list(METHOD_KWARGS.keys()),
                   help="Benchmark method used for raw-vs-corrected diagnostics.")
    p.add_argument("--drop-leap", dest="drop_leap", action="store_true",
                   help="Drop Feb-29 for a 365-day calendar.")
    p.add_argument("--no-drop-leap", dest="drop_leap", action="store_false",
                   help="Keep Feb-29 in the full record.")
    p.set_defaults(drop_leap=DEFAULT_DROP_LEAP)
    p.add_argument("--time-chunk", type=int, default=DEFAULT_TIME_CHUNK,
                   help="Chunk size along the time axis.")
    p.add_argument("--decode-times", action="store_true",
                   help="Force CF-time decoding at open_dataset.")
    p.add_argument("--out", help="Explicit figure output directory.")
    p.add_argument("--out-root", default=str(repo_root / "outputs"),
                   help="Root output directory for canonical figure output.")
    p.add_argument("--dataset", choices=DATASET_CHOICES, default="ERA5",
                   help="Dataset label for canonical figure output.")
    p.add_argument("--method", choices=["evolving"], default="evolving",
                   help="Threshold method token for canonical figure output.")
    return p.parse_args()


def build_figure_dir(args: argparse.Namespace) -> Path:
    if args.out:
        return Path(args.out)
    return (
        Path(args.out_root)
        / args.region.lower()
        / args.dataset
        / args.method
        / format_quantile_tag(args.q)
        / "figures"
        / "extrapolation_testing"
    )


def build_run_label(args: argparse.Namespace) -> str:
    q_tag = format_quantile_tag(args.q)
    return (
        f"{args.region.lower()}_{args.var}_{q_tag}_"
        f"full{args.time_start}-{args.time_end}_"
        f"crop{args.crop_start_year}-{args.crop_end_year}"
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


def calculate_single_year_doy_mean(data_2d, half_day_window):
    data_2d = np.asarray(data_2d, dtype=float)
    if half_day_window < 0:
        raise ValueError("half_day_window must be non-negative.")

    single_year_mean = np.zeros_like(data_2d, dtype=float)
    for offset in range(-half_day_window, half_day_window + 1):
        # Smooth only along DOY and wrap across the calendar boundary.
        single_year_mean += np.roll(data_2d, -offset, axis=1)

    single_year_mean /= (2 * half_day_window + 1)
    return single_year_mean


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
    single_year_climatology_crop=None,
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
    show_single_year_climatology = (
        field == "climatology"
        and single_year_climatology_crop is not None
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
        if show_single_year_climatology:
            ax.scatter(
                crop_years,
                single_year_climatology_crop.sel(dayofyear=doy), #type: ignore
                color="black",
                marker="x",
                label="single_year_doy_mean",
            )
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
        ax.legend(
            frameon=True,
            ncol=min(4, len(benchmark_results) + 2 + int(show_single_year_climatology)),
        )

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
    single_year_climatology_crop=None,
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
        if single_year_climatology_crop is not None:
            ax.scatter(
                crop_years,
                single_year_climatology_crop.sel(dayofyear=doy),
                color="black",
                marker='x',
                label="single_year_doy_mean",
            )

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
        ax.legend(frameon=True, ncol=min(4, len(benchmark_results) + 3))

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
    # global FIGURES_DIR
    # global RUN_LABEL
    # global input_pattern
    # global var
    # global region
    # global time_start
    # global time_end
    # global drop_leap
    # global time_chunk
    # global decode_times
    # global q
    # global half_year_window
    # global half_day_window
    # global extrap_clim_length
    # global extrap_thresh_length
    # global crop_start_year
    # global crop_end_year
    # global truth_method
    # global benchmark_methods
    # global selected_field
    # global doys_to_plot
    # global diagnostic_method

    args = parse_args()
    input_pattern = args.inp
    var = args.var
    region = args.region
    time_start = args.time_start
    time_end = args.time_end
    drop_leap = args.drop_leap
    time_chunk = args.time_chunk
    decode_times = args.decode_times
    q = args.q
    half_year_window = args.half_year_window
    half_day_window = args.half_day_window
    extrap_clim_length = args.extrap_clim_length
    extrap_thresh_length = args.extrap_thresh_length
    crop_start_year = args.crop_start_year
    crop_end_year = args.crop_end_year
    truth_method = args.truth_method
    benchmark_methods = list(args.benchmark_methods)
    selected_field = args.selected_field
    doys_to_plot = list(args.doys_to_plot)
    diagnostic_method = args.diagnostic_method
    FIGURES_DIR = build_figure_dir(args)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RUN_LABEL = build_run_label(args)

    if diagnostic_method not in benchmark_methods:
        raise ValueError(
            f"--diagnostic-method '{diagnostic_method}' must be included in --benchmark-methods."
        )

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
        method_kwargs=METHOD_KWARGS.get(truth_method, {}),
    )
    single_year_climatology = to_year_doy_da(
        calculate_single_year_doy_mean(data_2d, half_day_window),
        years,
        "single_year_climatology",
    )
    single_year_climatology_crop = single_year_climatology.sel(year=crop_years)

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
            method_kwargs=METHOD_KWARGS.get(method, {}),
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
        single_year_climatology_crop=single_year_climatology_crop,
        extrap_clim_length=extrap_clim_length,
        extrap_thresh_length=extrap_thresh_length,
    )

    plot_selected_doy_traces(
        field="climatology",
        doys=doys_to_plot,
        truth_crop=truth_crop,
        truth_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
        single_year_climatology_crop=single_year_climatology_crop,
        extrap_clim_length=extrap_clim_length,
        extrap_thresh_length=extrap_thresh_length,
    )

    plot_selected_doy_climatology_truth_raw(
        doys=doys_to_plot,
        truth_result=full_result,
        benchmark_results=benchmark_results,
        crop_years=crop_years,
        edge_masks=edge_masks,
        single_year_climatology_crop=single_year_climatology_crop,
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
