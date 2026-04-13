# Evolving Temperature Threshold for Heatwave Definition

## 1. Overview

This document describes the methodology currently implemented in `scripts/hw_threshold_evolving.py` for computing a **time-evolving percentile-based temperature threshold** used to define heatwaves.

Unlike a static threshold that pools all years together, this method produces a threshold that varies with both **year** and **day of year (DOY)**:

```text
T_threshold(year, day_of_year)
```

The goal is to separate the slowly varying background climate from shorter-timescale variability, so the percentile is computed on **anomalies** rather than on raw temperatures.

The current script outputs:

- `climatology(year, dayofyear)`: evolving background mean
- `threshold(year, dayofyear)`: absolute evolving temperature threshold

## 2. Algorithm Summary

For each target cell `(year_i, doy_j)`:

1. Compute an evolving climatological mean with a 2D moving window over years and DOY.
2. Subtract that mean to obtain anomalies.
3. Compute the percentile threshold of anomalies in the same 2D window.
4. Extrapolate/smooth the temporal edges of the climatology and anomaly-threshold fields.
5. Add the climatology back to the anomaly threshold to obtain the absolute threshold.

This gives:

```text
T_abs_threshold(i, j) = climatology(i, j) + anomaly_threshold(i, j)
```

## 3. Data Preparation

The script:

1. Opens a daily NetCDF dataset or multi-file dataset with xarray.
2. Selects the requested variable and time range.
3. Computes an area-weighted regional mean using `cos(lat)` weighting.
4. Optionally drops February 29 to enforce a 365-day calendar.
5. Reshapes the 1D daily series into a 2D array of shape `(N_years, 365)`.
6. Keeps only complete 365-day years.

The resulting array is the input to the evolving-threshold calculation.

## 4. Windowing Method

### 4.1 DOY window

The DOY axis uses a centered window of width:

```text
2 * half_day_window + 1
```

with periodic wrapping across the start/end of the year. For example, if the window extends before DOY 1, it wraps to the end of the year.

### 4.2 Year window

The year axis uses `_year_window(i, half_year_window, n_years)`.

For interior years, the window is the usual centered window:

```text
[i - half_year_window, i + half_year_window + 1)
```

Near the start and end of the record, the window is **still centered on the target year as much as possible, but it shrinks instead of shifting**. This is the main behavioral change relative to the earlier implementation.

For `half_year_window = 15`, examples are:

```text
i = 0   -> [0, 1)
i = 1   -> [0, 3)
i = 2   -> [0, 5)
...
i = 15  -> [0, 31)
i = 16  -> [1, 32)
...
i = n-1 -> [n-1, n)
```

So the year-window size increases from the edge toward the interior, stays at full width in the interior, then shrinks again near the far edge.

This means the year weights are no longer the result of a shifted fixed-width edge window. Instead, they reflect a **centered but shorter** window near the boundaries.

## 5. Pipeline Details

### Stage 1: Evolving climatology

`calculate_seasonal_mean_full()` computes the mean temperature for every `(year, doy)` cell using:

- the shrinking/centered year window from `_year_window()`
- the wrapped DOY window from `_doy_window()`

It returns:

- `climatology`
- `weight_mean`

where `weight_mean(year, doy)` is the number of years used in that cell's year window.

### Stage 2: Edge extrapolation of climatology

After the raw climatology is computed, the first and last `half_year_window` years are overwritten using `extrapolate_edges(...)`.

This helper now supports multiple fitting methods:

- `linear`: weighted straight-line fit using `np.polyfit`
- `spline`: weighted smoothing spline using `scipy.interpolate.UnivariateSpline`
- `loess`: LOESS smoothing using `statsmodels.lowess` (unweighted; the function prints a warning)

The important change is that the fit is now done **once per tail**, not once per corrected year.

For each DOY:

- one model is fit to the first `fit_length` years
- one model is fit to the last `fit_length` years
- those two fitted curves are evaluated over the leading and trailing edge years to overwrite the edge values

So for the linear method, the code now fits:

```text
lead fit  : years[0:fit_length]
trail fit : years[n_years-fit_length:n_years]
```

and then evaluates those two fits on:

```text
years[0:half_year_window]
years[n_years-half_year_window:n_years]
```

This replaces the older approach that fit a different line for different edge years.

In the current script pipeline, `compute_evolving_threshold()` calls `extrapolate_edges(...)` without passing a method argument, so the active default is:

```text
method = "linear"
```

### Stage 3: Anomalies

The anomaly field is then computed as:

```python
anomaly = data_2d - climatology
```

This removes both the seasonal cycle and the slow baseline evolution represented by the moving climatology.

### Stage 4: Percentile threshold on anomalies

`calculate_threshold_full()` computes the percentile threshold of the anomaly field for every `(year, doy)` cell using the same 2D window structure:

- shrinking centered window in year
- wrapped centered window in DOY

For percentile `q`:

```python
anom_threshold[i, j] = np.percentile(window, q)
```

The function also returns `thresh_weights`, again equal to the number of years included in the local year window.

### Stage 5: Edge extrapolation of anomaly threshold

The anomaly-threshold field is then edge-corrected in the same way as the climatology:

- first `half_year_window` years overwritten from one fit to the leading tail
- last `half_year_window` years overwritten from one fit to the trailing tail

The fit length is controlled separately for climatology and threshold:

- `extrap_clim_length`
- `extrap_thresh_length`

Both currently default to `30` years in the script.

### Stage 6: Absolute threshold

The final absolute threshold written to file is:

```python
threshold = climatology + anom_threshold
```

## 6. Key Functions

### `_year_window(i, half_year_window, n_years)`

Returns the year slice `[y_lo, y_hi)` used for target year index `i`.

Current behavior:

- full centered window in the interior
- centered shrinking window near the edges
- no boundary shifting to preserve fixed width

### `_doy_window(data_block, j, half_day_window)`

Extracts the DOY window centered on day index `j` with periodic wraparound at the calendar boundary.

### `calculate_seasonal_mean_full(tmx, half_year_window, half_day_window)`

Computes:

- evolving climatological mean
- number of years used in each year-window

Output shapes:

- `seasonal_mean`: `(N_years, 365)`
- `weight_mean`: `(N_years, 365)`

### `calculate_threshold_full(tmx_anom, q, half_year_window, half_day_window)`

Computes the anomaly percentile threshold for each `(year, doy)` cell using the same 2D windowing logic as the climatology.

Output shapes:

- `threshold`: `(N_years, 365)`
- `weight_arr`: `(N_years, 365)`

### `extrapolate_edges(data, years, weights, half_year_window, fit_length, method="linear", **kwargs)`

Dispatches to one of:

- `extrapolate_edges_linear`
- `extrapolate_edges_spline`
- `extrapolate_edges_loess`

All three methods operate on fixed leading and trailing fit segments. The linear and spline methods use the supplied weights; LOESS currently does not.

## 7. Boundary Handling

### DOY boundary

Handled as circular:

- days before DOY 1 wrap to the end of the year
- days after DOY 365 wrap to the start of the year

### Year boundary

Handled in two steps:

1. The raw 2D window calculation uses a **shrinking centered year window**.
2. The first and last `half_year_window` years are then smoothed/extrapolated from fits built on fixed leading and trailing segments.

This is different from the older method, which used a shifted fixed-width year window and then fit separate lines for different edge years.

## 8. Default Configuration in the Current Script

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `half_year_window` | 15 | Interior year half-width; full interior window is 31 years |
| `half_day_window` | 15 | DOY half-width; full DOY window is 31 days |
| `q` | 90 | Percentile used for the anomaly threshold |
| `extrap_clim_length` | 30 | Leading/trailing fit length for climatology edge correction |
| `extrap_thresh_length` | 30 | Leading/trailing fit length for anomaly-threshold edge correction |
| `drop_leap` | `False` unless passed | If enabled, removes Feb 29 and uses a 365-day calendar |

## 9. Differences from `hw_threshold_block.py`

| Aspect | `hw_threshold_block.py` | `hw_threshold_evolving.py` |
|--------|--------------------------|----------------------------|
| Threshold shape | 1D by DOY | 2D by year and DOY |
| Mean climate handling | Static pooled baseline | Evolving climatology |
| Percentile input | Raw temperatures | Temperature anomalies |
| Year window | Not applicable | Centered window that shrinks at the record edges |
| DOY boundary | Circular wrapping | Circular wrapping |
| Edge correction | Not applicable | Tail-wise extrapolation/smoothing on climatology and anomaly threshold |
| Spatial average | Regional mean | Area-weighted regional mean |

## 10. Notes

- The helper `extrapolate_edges()` already supports `linear`, `spline`, and `loess`, but the current top-level pipeline uses the default `linear` option.
- Because `_year_window()` shrinks at the edges, edge cells are based on fewer years and are therefore noisier before extrapolation/smoothing.
- The output variable `threshold` is the **absolute** threshold written after adding the climatology back in.
