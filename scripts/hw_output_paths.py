from pathlib import Path
from typing import Optional


DATASET_CHOICES = ("ERA5", "CanESM5")
METHOD_CHOICES = ("block", "evolving")


def format_quantile_tag(q: float) -> str:
    """Format quantiles for canonical paths and filenames."""
    q_str = f"{q:g}"
    return f"q{q_str.replace('.', 'p')}"


def build_hw_output_path(
    *,
    out: Optional[str],
    out_root: Optional[str],
    dataset: Optional[str],
    method: Optional[str],
    output_suffix: Optional[str] = None,
    region: str,
    q: float,
    time_start: int,
    time_end: int,
    var: str,
) -> Path:
    """Build the final HW threshold output path."""
    if out:
        return Path(out)

    missing = [
        name
        for name, value in (
            ("--out-root", out_root),
            ("--dataset", dataset),
            ("--method", method),
        )
        if not value
    ]
    if missing:
        raise ValueError(
            "Canonical output-path generation requires "
            + ", ".join(missing)
            + " when --out is not provided."
        )

    if dataset not in DATASET_CHOICES:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Expected one of {DATASET_CHOICES}."
        )
    if method not in METHOD_CHOICES:
        raise ValueError(
            f"Unsupported method '{method}'. Expected one of {METHOD_CHOICES}."
        )

    q_tag = format_quantile_tag(q)
    region_lower = region.lower()
    out_dir = Path(out_root) / region_lower / dataset / method / q_tag # type: ignore
    suffix = f"_{output_suffix}" if output_suffix else ""
    filename = (
        f"{dataset}_HWthresh_{method}_{time_start}_{time_end}_{var}_{q_tag}_{region_lower}{suffix}.nc"
    )
    return out_dir / filename


def build_hw_output_path_from_args(args) -> Path:
    """Build the final HW threshold output path from parsed CLI args."""
    return build_hw_output_path(
        out=args.out,
        out_root=getattr(args, "out_root", None),
        dataset=getattr(args, "dataset", None),
        method=getattr(args, "method", None),
        output_suffix=getattr(args, "output_suffix", None),
        region=args.region,
        q=args.q,
        time_start=args.time_start,
        time_end=args.time_end,
        var=args.var,
    )
