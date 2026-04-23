from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from hw_threshold_evolving import _year_window, calculate_seasonal_mean_full


def calculate_single_year_doy_mean(data_2d, half_day_window):
    data_2d = np.asarray(data_2d, dtype=float)
    single_year_mean = np.zeros_like(data_2d, dtype=float)
    for offset in range(-half_day_window, half_day_window + 1):
        single_year_mean += np.roll(data_2d, -offset, axis=1)
    single_year_mean /= (2 * half_day_window + 1)
    return single_year_mean


def test_year_window_shrinks_symmetrically_at_edges() -> None:
    half_year_window = 15
    n_years = 50

    assert _year_window(0, half_year_window, n_years) == (0, 1)
    assert _year_window(1, half_year_window, n_years) == (0, 3)
    assert _year_window(2, half_year_window, n_years) == (0, 5)
    assert _year_window(15, half_year_window, n_years) == (0, 31)
    assert _year_window(16, half_year_window, n_years) == (1, 32)
    assert _year_window(47, half_year_window, n_years) == (45, 50)
    assert _year_window(48, half_year_window, n_years) == (47, 50)
    assert _year_window(49, half_year_window, n_years) == (49, 50)


def test_seasonal_mean_first_edge_matches_single_year_doy_mean() -> None:
    half_year_window = 2
    half_day_window = 1
    n_years = 6
    n_days = 365

    base = np.arange(n_days, dtype=float)
    data_2d = np.vstack([base + 100.0 * year for year in range(n_years)])

    seasonal_mean, weights = calculate_seasonal_mean_full(
        data_2d,
        half_year_window=half_year_window,
        half_day_window=half_day_window,
    )
    single_year_mean = calculate_single_year_doy_mean(data_2d, half_day_window)

    np.testing.assert_allclose(seasonal_mean[0], single_year_mean[0])
    np.testing.assert_allclose(seasonal_mean[-1], single_year_mean[-1])
    np.testing.assert_allclose(weights[0], np.ones(n_days))
    np.testing.assert_allclose(weights[-1], np.ones(n_days))
