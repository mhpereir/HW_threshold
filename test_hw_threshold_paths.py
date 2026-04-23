from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from hw_output_paths import build_hw_output_path, format_quantile_tag


def test_format_quantile_tag_integer() -> None:
    assert format_quantile_tag(95.0) == "q95"


def test_format_quantile_tag_decimal() -> None:
    assert format_quantile_tag(97.5) == "q97p5"


def test_build_block_path_for_era5() -> None:
    expected = Path(
        "outputs/pnw_bartusek/ERA5/block/q95/"
        "ERA5_HWthresh_block_1970_2014_tas_q95_pnw_bartusek.nc"
    )
    assert build_hw_output_path(
        out=None,
        out_root="outputs",
        dataset="ERA5",
        method="block",
        region="pnw_bartusek",
        q=95.0,
        time_start=1970,
        time_end=2014,
        var="tas",
    ) == expected


def test_build_evolving_path_for_era5() -> None:
    expected = Path(
        "outputs/pnw_bartusek/ERA5/evolving/q95/"
        "ERA5_HWthresh_evolving_1950_2010_tas_q95_pnw_bartusek.nc"
    )
    assert build_hw_output_path(
        out=None,
        out_root="outputs",
        dataset="ERA5",
        method="evolving",
        region="pnw_bartusek",
        q=95.0,
        time_start=1950,
        time_end=2010,
        var="tas",
    ) == expected


def test_build_decimal_quantile_path() -> None:
    expected = Path(
        "outputs/pnw_bartusek/ERA5/block/q97p5/"
        "ERA5_HWthresh_block_1970_2014_tas_q97p5_pnw_bartusek.nc"
    )
    assert build_hw_output_path(
        out=None,
        out_root="outputs",
        dataset="ERA5",
        method="block",
        region="pnw_bartusek",
        q=97.5,
        time_start=1970,
        time_end=2014,
        var="tas",
    ) == expected


def test_build_path_with_output_suffix() -> None:
    expected = Path(
        "outputs/pnw_bartusek/CanESM5/block/q95/"
        "CanESM5_HWthresh_block_1970_2014_tas_q95_pnw_bartusek_r1i1p1f1.nc"
    )
    assert build_hw_output_path(
        out=None,
        out_root="outputs",
        dataset="CanESM5",
        method="block",
        output_suffix="r1i1p1f1",
        region="pnw_bartusek",
        q=95.0,
        time_start=1970,
        time_end=2014,
        var="tas",
    ) == expected


def test_explicit_out_bypasses_canonical_path() -> None:
    assert build_hw_output_path(
        out="/tmp/custom.nc",
        out_root=None,
        dataset=None,
        method=None,
        region="pnw_bartusek",
        q=95.0,
        time_start=1970,
        time_end=2014,
        var="tas",
    ) == Path("/tmp/custom.nc")


def test_missing_dataset_raises() -> None:
    with pytest.raises(ValueError, match="--dataset"):
        build_hw_output_path(
            out=None,
            out_root="outputs",
            dataset=None,
            method="block",
            region="pnw_bartusek",
            q=95.0,
            time_start=1970,
            time_end=2014,
            var="tas",
        )
