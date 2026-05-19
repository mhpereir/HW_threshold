#!/usr/bin/env python3
"""Visualize seasonal climatology and threshold-anomaly evolution."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

plt.rcParams.update({
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "figure.titlesize": 20,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = (
    REPO_ROOT
    / "outputs"
    / "pnw_bartusek"
    / "ERA5"
    / "evolving"
    / "q90"
    / "ERA5_HWthresh_evolving_1940_2024_tas_q90_pnw_bartusek.nc"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "figures" / "climatology_threshold_visualization"
DEFAULT_PERIODS = ("1940:1980", "1984:2024")
DEFAULT_PERCENTILES = (5.0, 95.0)

MONTH_START_DOY = np.array([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class Period:
    """Inclusive year period."""

    start: int
    end: int

    @property
    def label(self) -> str:
        return f"{self.start}-{self.end}"


@dataclass(frozen=True)
class PeriodStats:
    """Mean and percentile envelope for one period and field."""

    years: np.ndarray
    mean: xr.DataArray
    lower: xr.DataArray
    upper: xr.DataArray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot day-of-year climatology and threshold anomaly for inclusive "
            "multi-year periods from an evolving heat-wave threshold NetCDF."
        )
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Evolving threshold NetCDF containing threshold and climatology variables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the seasonal visualization PNG will be written.",
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        default=list(DEFAULT_PERIODS),
        metavar="START:END",
        help="Inclusive year periods to compare, e.g. 1940:1970 1994:2024.",
    )
    parser.add_argument(
        "--percentiles",
        nargs=2,
        type=float,
        default=list(DEFAULT_PERCENTILES),
        metavar=("LOWER", "UPPER"),
        help="Percentile envelope across years for each day of year.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure output resolution.",
    )
    return parser.parse_args()


def parse_periods(period_tokens: list[str]) -> list[Period]:
    periods = []
    for token in period_tokens:
        try:
            start_text, end_text = token.split(":", maxsplit=1)
            period = Period(start=int(start_text), end=int(end_text))
        except ValueError as exc:
            raise ValueError(
                f"Invalid period '{token}'. Expected START:END, for example 1940:1970."
            ) from exc

        if period.start > period.end:
            raise ValueError(f"Invalid period '{token}': START must be <= END.")
        periods.append(period)

    if not periods:
        raise ValueError("At least one period is required.")
    return periods


def validate_percentiles(percentiles: list[float]) -> tuple[float, float]:
    lower, upper = percentiles
    if lower < 0 or upper > 100 or lower >= upper:
        raise ValueError("--percentiles must satisfy 0 <= LOWER < UPPER <= 100.")
    return lower, upper


def load_threshold_dataset(input_path: Path) -> xr.Dataset:
    if not input_path.exists():
        raise FileNotFoundError(f"Input NetCDF does not exist: {input_path}")

    ds = xr.open_dataset(input_path)
    required = {"threshold", "climatology"}
    missing = required.difference(ds.data_vars)
    if missing:
        available = ", ".join(ds.data_vars) #type: ignore
        raise KeyError(f"Missing required variables {sorted(missing)}. Available: {available}")

    for coord in ("year", "dayofyear"):
        if coord not in ds.coords:
            raise KeyError(f"Dataset must contain a '{coord}' coordinate.")

    dayofyear = np.asarray(ds["dayofyear"].values)
    expected_doy = np.arange(1, 366)
    if dayofyear.shape != expected_doy.shape or not np.array_equal(dayofyear, expected_doy):
        raise ValueError("Expected dayofyear coordinate to be exactly 1..365.")

    required_dims = ("year", "dayofyear")
    for name in ("threshold", "climatology"):
        if ds[name].dims != required_dims:
            raise ValueError(f"Variable '{name}' must have dimensions {required_dims}; got {ds[name].dims}.")

    return ds


def add_threshold_anomaly(ds: xr.Dataset) -> xr.Dataset:
    anomaly = ds["threshold"] - ds["climatology"]
    anomaly.name = "threshold_anomaly"
    anomaly.attrs["long_name"] = "Threshold anomaly (threshold - climatology)"
    anomaly.attrs["units"] = ds["threshold"].attrs.get(
        "units",
        ds["climatology"].attrs.get("units", ""),
    )
    return ds.assign(threshold_anomaly=anomaly)


def summarize_period(
    da: xr.DataArray,
    period: Period,
    percentiles: tuple[float, float],
) -> PeriodStats:
    selected = da.sel(year=slice(period.start, period.end))
    years = np.asarray(selected["year"].values)
    if years.size == 0:
        available_years = np.asarray(da["year"].values)
        raise ValueError(
            f"Period {period.label} selected no years. "
            f"Available range is {available_years[0]}-{available_years[-1]}."
        )

    lower_pct, upper_pct = percentiles
    return PeriodStats(
        years=years,
        mean=selected.mean("year", skipna=True),
        lower=selected.quantile(lower_pct / 100.0, dim="year", skipna=True),
        upper=selected.quantile(upper_pct / 100.0, dim="year", skipna=True),
    )


def format_quantile_tag(value: object) -> str:
    if value in (None, ""):
        return "q"

    try:
        return f"q{float(value):g}" # type: ignore
    except (TypeError, ValueError):
        token = str(value)
        return token if token.startswith("q") else f"q{token}"


def build_output_path(output_dir: Path, ds: xr.Dataset, periods: list[Period], percentiles: tuple[float, float]) -> Path:
    dataset = str(ds.attrs.get("dataset", "dataset")).lower()
    region = str(ds.attrs.get("region", "region")).lower()
    variable = str(ds.attrs.get("variable", "var")).lower()
    q_tag = format_quantile_tag(ds.attrs.get("quantile"))
    period_label = "_".join(period.label for period in periods)
    pct_label = f"p{percentiles[0]:g}-p{percentiles[1]:g}".replace(".", "p")
    filename = (
        f"{dataset}_{region}_{variable}_{q_tag}_"
        f"seasonal_climatology_threshold_anomaly_{period_label}_{pct_label}.png"
    )
    return output_dir / filename


def format_units(ds: xr.Dataset, field: str) -> str:
    return '[K]'
    # units = ds[field].attrs.get("units", "")
    # if not units:
    #     return ""
    # variable = ds.attrs.get("variable")
    # if units == "same as input" and variable:
    #     return f" ({variable} units)"
    # return f" ({units})"


def plot_period_comparison(
    ds: xr.Dataset,
    periods: list[Period],
    percentiles: tuple[float, float],
    output_path: Path,
    dpi: int,
) -> None:
    fields = [
        ("climatology", "Climatology"),
        ("threshold_anomaly", "Threshold anomaly"),
    ]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    dayofyear = np.asarray(ds["dayofyear"].values)

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, (field, title) in zip(axes, fields):
        for idx, period in enumerate(periods):
            stats = summarize_period(ds[field], period, percentiles)
            color = colors[idx % len(colors)]
            ax.plot(
                dayofyear,
                stats.mean.values,
                color=color,
                linewidth=2.4,
                label=f"{period.label} mean",
            )
            ax.fill_between(
                dayofyear,
                stats.lower.values,
                stats.upper.values,
                color=color,
                alpha=0.18,
                linewidth=0,
                label=f"{period.label} {percentiles[0]:g}-{percentiles[1]:g} pct",
            )

        ax.set_title(title)
        ax.set_ylabel(f"{title}{format_units(ds, field)}")
        ax.set_xlim(1, 365)
        ax.legend(frameon=True, ncol=2)

    axes[-1].set_xlabel("Day of year")
    axes[-1].set_xticks(MONTH_START_DOY)
    axes[-1].set_xticklabels(MONTH_LABELS)

    dataset = ds.attrs.get("dataset", "Dataset")
    region = ds.attrs.get("region", "region")
    q_label = format_quantile_tag(ds.attrs.get("quantile"))
    fig.suptitle(f"{dataset} evolving {q_label} threshold seasonal evolution | {region}", fontsize=14)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    periods = parse_periods(args.periods)
    percentiles = validate_percentiles(args.percentiles)

    ds = load_threshold_dataset(args.input_path)
    try:
        ds = add_threshold_anomaly(ds)

        for period in periods:
            stats = summarize_period(ds["climatology"], period, percentiles)
            print(
                f"Period {period.label}: selected {stats.years.size} years "
                f"({stats.years[0]}-{stats.years[-1]})"
            )

        output_path = build_output_path(args.output_dir, ds, periods, percentiles)
        plot_period_comparison(
            ds=ds,
            periods=periods,
            percentiles=percentiles,
            output_path=output_path,
            dpi=args.dpi,
        )
        print(f"Saved figure: {output_path}")
    finally:
        ds.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
