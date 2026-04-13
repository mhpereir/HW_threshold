# Evolving Temperature Threshold for Heatwave Definition

## 1. Overview

This document describes the methodology implemented in `T_threshold_calculation_PerEnsemble_v1.ipynb` for computing a **time-evolving percentile-based temperature threshold** used to define heatwaves. The threshold adapts to the shifting climatological baseline, making it suitable for non-stationary climate projections (e.g., 1950--2100).

### Why an evolving threshold?

In a warming climate, the mean temperature increases over time. A static threshold computed by pooling all years (as in `hw_threshold_block.py`) conflates long-term warming with interannual variability. This leads to:

- Artificially **few** heatwave days in early decades (when the mean is below the all-time pooled threshold)
- Artificially **many** heatwave days in later decades (when the mean has risen above it)

The evolving approach solves this by:

1. Computing a **time-varying climatological mean** using a sliding window centered on each year
2. **Subtracting** this climatological mean to isolate the anomaly (true variability, free of the seasonal cycle and long-term trend)
3. Computing the percentile threshold on the **anomalies**, so it captures genuine extreme variability rather than the slow drift of the mean
4. **Adding** the climatological mean back to produce an absolute threshold that tracks the evolving baseline

The result is a 2D threshold array `T_threshold(year, day_of_year)` — one threshold value for every year and calendar day — rather than a single 1D curve `T_threshold(day_of_year)`.

### Per-ensemble processing

Each ensemble member is processed independently through the full pipeline. This preserves the internal variability of each realization and avoids smoothing across ensemble members during the threshold calculation.

---

## 2. Algorithm Pipeline

The computation proceeds in five stages for each ensemble member. The input is a 1D daily temperature time series (spatially averaged over the region of interest); the output is a 2D array `T_threshold(year, doy)`.

### Stage 1: Data Loading and Preprocessing

1. **Open** ERA5 daily surface temperature NetCDF files via `xr.open_mfdataset()` with `h5netcdf` engine
2. **Rename** variables (`tas` -> `tmax`, `valid_time` -> `time`)
3. **Drop February 29** to enforce a uniform 365-day calendar:
   ```python
   ds = ds.sel(time=~((ds['time.month'] == 2) & (ds['time.day'] == 29)))
   ```
4. **Spatial subset and average** over the region of interest (e.g., PNW: 40--60N, 130--110W):
   ```python
   ds['tmax_mean'] = ds.tmax.mean(dim=("lat", "lon")) - 273  # K -> C
   ```
5. **Select ensemble member** and **group by year** into a 2D NumPy array:
   ```python
   tmx_yearly = combined_ds_tmxmean.sel(file_id=file_id).groupby('time.year')
   years = np.array(list(tmx_yearly.groups.keys()))
   tmx_yearly_arr = np.array([tmx_yearly[year].values for year in years])
   # Shape: (N_years, 365)
   ```

### Stage 2: Climatological Mean via 2D Moving Window

Compute a smoothly varying climatological mean for each `(year, doy)` cell using `calculate_seasonal_mean_full()`:

- **Year window:** +/-15 years centered on the target year (31 years total when fully interior)
- **DOY window:** +/-15 days centered on the target day (31 days total), with **periodic wrapping** at the year boundaries (day 1 wraps to day 365 and vice versa)

For each `(i, j)` in the `(year, doy)` grid:
```
seasonal_mean[i, j] = mean( tmx_yearly_arr[i-15:i+16, j-15:j+16] )
```
with periodic handling on the DOY axis and window shifting on the year axis at the boundaries (see Section 4).

The function also returns a **weight array** `weight_mean(year, doy)` recording the number of years actually used in each cell's window. Interior cells have weight = 31; edge cells have lower weights due to the shifted (asymmetric) window.

### Stage 3: Edge Extrapolation of Climatology

The first and last `half_year_window` (15) years have biased climatological estimates because their year-axis windows are shifted rather than centered. To correct this, the edge values are replaced with predictions from a **weighted linear regression** fit to the interior data.

For the **first 15 years** (indices `i = 0..14`), for each DOY:
```python
seasonal_mean_2[i, doy] = find_extrapolation(
    years[i:30],                    # 30 years of x-values starting from year i
    seasonal_mean_2[i:30, doy],     # corresponding climatological means
    tmx_weights[i:30, doy],         # weights (number of years in each window)
    years[i]                        # target year to predict
)
```

For the **last 15 years** (indices `i = -15..-1`), the same logic applies using the 30 years ending at the edge.

The weights passed to `np.polyfit` ensure that well-constrained interior values (with full 31-year windows) influence the fit more than the biased edge values.

### Stage 4: Anomaly Computation and Percentile Threshold

1. **Compute anomalies** by subtracting the (now extrapolation-corrected) climatological mean:
   ```python
   tmx_anom = tmx_yearly_arr[0:N_years] - seasonal_mean_2
   # Shape: (N_years, 365) — anomalies free of seasonal cycle and long-term trend
   ```

2. **Compute the percentile threshold** on anomalies using `calculate_T_threshold_full()`:
   - Same 2D moving window structure as the climatological mean: `[+/-15 years, +/-15 days]`
   - For each `(year, doy)` cell, extract all anomaly values within the window and compute `np.percentile(window, 90)`
   - Returns `T_threshold(year, doy)` and `Tthresh_weights(year, doy)`

Because the seasonal cycle has been removed, the percentile captures the **true variability** — the magnitude of temperature excursions above the local mean — rather than the seasonal signal.

### Stage 5: Edge Extrapolation of Threshold

The same weighted linear extrapolation is applied to the first and last 15 years of `T_threshold`, but with a **wider fit window of 50 years** (compared to 30 for the climatology):

```python
# First 15 years
T_threshold[i, doy] = find_extrapolation(
    years[i:50], T_threshold[i:50, doy],
    Tthresh_weights[i:50, doy], years[i]
)

# Last 15 years
T_threshold[i, doy] = find_extrapolation(
    years[N-50:N+i], T_threshold[N-50:N+i, doy],
    Tthresh_weights[N-50:N+i, doy], years[N+i]
)
```

The wider window is used because percentile estimates are noisier than means and benefit from more data points for a stable linear fit.

### Final threshold

The output `T_threshold(year, doy)` is an **anomaly threshold** — the 90th percentile of deviations from the climatological mean. To obtain an **absolute temperature threshold**, the climatological mean is added back:

```
T_threshold_absolute(year, doy) = seasonal_mean(year, doy) + T_threshold(year, doy)
```

(Note: in the notebook's per-ensemble cells 24--25, `T_threshold` remains as the anomaly-based value. In cell 34's simpler pipeline, the re-addition is done explicitly: `T_threshold = seasonal_mean + anomaly_threshold`.)

---

## 3. Key Functions

### `calculate_seasonal_mean_full(tmx_mean, half_year_window, half_day_window)`

**Purpose:** Compute the climatological mean for every `(year, doy)` cell, including edge years where the window is shifted.

| Parameter | Type | Description |
|-----------|------|-------------|
| `tmx_mean` | `np.ndarray (N_years, 365)` | Daily temperature grouped by year |
| `half_year_window` | `int` | Half-width of year window (default: 15) |
| `half_day_window` | `int` | Half-width of DOY window (default: 15) |

**Returns:** `(seasonal_mean, weight_mean)` — both `np.ndarray (N_years, 365)`

**Behavior:**
- Iterates over all years `i = 0..N_years-1` and all days `j = 0..364`
- Computes the year-axis window `[i - half_year_window, i + half_year_window + 1)`
- At edges: shifts the window to stay within bounds (e.g., year 0 uses `[0, 31)` instead of `[-15, 16)`)
- Computes the DOY-axis window `[j - half_day_window, j + half_day_window + 1)` with periodic wrapping
- `seasonal_mean[i, j]` = mean of the 2D sub-block
- `weight_mean[i, j]` = number of years in the window (tracks asymmetry at edges)

### `calculate_T_threshold_full(tmx_anom, q_threshold, half_year_window, half_day_window)`

**Purpose:** Compute the q-th percentile of temperature anomalies for every `(year, doy)` cell using a 2D moving window.

| Parameter | Type | Description |
|-----------|------|-------------|
| `tmx_anom` | `np.ndarray (N_years, 365)` | Temperature anomalies (climatology subtracted) |
| `q_threshold` | `float` | Percentile to compute (e.g., 90) |
| `half_year_window` | `int` | Half-width of year window (default: 15) |
| `half_day_window` | `int` | Half-width of DOY window (default: 15) |

**Returns:** `(T_threshold, weight_arr)` — both `np.ndarray (N_years, 365)`

**Behavior:** Identical windowing logic to `calculate_seasonal_mean_full`, but computes `np.percentile(window, q_threshold)` instead of `np.mean(window)`.

### `find_extrapolation(years, tmx, weights, year_extrp)`

**Purpose:** Fit a weighted linear regression and evaluate at a target year. Used to extrapolate climatology and threshold values at the temporal edges of the record.

| Parameter | Type | Description |
|-----------|------|-------------|
| `years` | `np.ndarray (M,)` | Year values (x-axis) |
| `tmx` | `np.ndarray (M,)` | Values to fit (y-axis) — climatological mean or threshold for a single DOY |
| `weights` | `np.ndarray (M,)` | Weights for the fit (from `weight_mean` or `Tthresh_weights`) |
| `year_extrp` | `int` | Target year to predict |

**Returns:** `float` — predicted value at `year_extrp`

**Implementation:**
```python
coeffs = np.polyfit(years, tmx, deg=1, w=weights)
slope, intercept = coeffs
return slope * year_extrp + intercept
```

### `calculate_seasonal_mean(tmx_mean, half_year_window, half_day_window)`

**Purpose:** Interior-only version of `calculate_seasonal_mean_full`. Computes the climatological mean only for years where the full symmetric window fits (i.e., skips the first and last `half_year_window` years, leaving them as `NaN`).

Same parameters and DOY periodic boundary handling as the `_full` variant. Does not return a weight array.

### `save_to_file(path_to_output, data, ds_original)`

**Purpose:** Save a 1D temperature threshold array to NetCDF with the original time coordinates. Implements retry logic (up to 10 attempts with 2-second delays) to handle file system locks on shared HPC storage.

---

## 4. Boundary Handling

### DOY Axis: Periodic (Circular) Wrapping

The day-of-year window wraps around the calendar year boundary. When the window extends past day 365, it wraps to the beginning of the year (and vice versa for day 1):

```
Example: doy = 5, half_day_window = 15
  Window needs days [-10, ..., 20]
  Negative days map to end of year: days [355, 356, ..., 365, 1, 2, ..., 20]
```

Implementation uses NumPy negative indexing and concatenation:
```python
if daily_indx[0] < 0:
    # Grab tail of year + head of year
    tmx_window = np.concatenate((
        tmx_mean[yearly_indx[0]:yearly_indx[1], daily_indx[0]:],   # days 355..365
        tmx_mean[yearly_indx[0]:yearly_indx[1], :daily_indx[1]]    # days 1..20
    ), axis=1)
```

The same logic handles overflow past day 365.

### Year Axis: Window Shifting + Linear Extrapolation

At the temporal edges, the year-axis window cannot be centered. The approach is two-phase:

**Phase 1 — Window shifting (inside `calculate_seasonal_mean_full` / `calculate_T_threshold_full`):**

When the window would extend beyond the data boundaries, it is shifted to stay within bounds while maintaining its total width:

```
Example: year index = 3, half_year_window = 15
  Centered window would be [-12, ..., 18] — extends below 0
  Shifted window: [0, ..., 30] — same width (31), but asymmetric
```

The weight array records the actual number of years used, which is always `2 * half_year_window + 1` for interior years but reflects the shifted (biased) window at edges.

**Phase 2 — Linear extrapolation (applied after the windowed calculation):**

The first and last 15 rows of the output (climatology or threshold) are replaced by predictions from a weighted linear regression. This corrects the systematic bias introduced by the shifted windows:

| Quantity | Fit window length | Rationale |
|----------|-------------------|-----------|
| Climatological mean | 30 years | Mean is relatively stable; 30 years provides a good trend estimate |
| Percentile threshold | 50 years | Percentiles are noisier than means; a wider window stabilizes the fit |

The weights in the regression come from the weight arrays, giving more influence to well-centered interior estimates.

---

## 5. Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `half_year_window` | 15 | Half-width of year-axis moving window (full window = 31 years) |
| `half_day_window` | 15 | Half-width of DOY-axis moving window (full window = 31 days) |
| `q_threshold` | 90 | Percentile for heatwave threshold definition |
| `N_em` | 50 | Number of ensemble members to process |
| `lat_range` | `slice(40, 60)` | Latitude bounds for spatial averaging (PNW) |
| `lon_range` | `slice(-130, -110)` | Longitude bounds for spatial averaging (PNW) |
| Climatology extrapolation fit length | 30 years | Number of years used in `find_extrapolation` for the seasonal mean |
| Threshold extrapolation fit length | 50 years | Number of years used in `find_extrapolation` for T_threshold |
| `max_attempts` | 10 | Retry count for file I/O operations |

---

## 6. Data Flow

```
                         INPUT
                           |
              ERA5 daily NetCDF files (tas)
              multiple files via open_mfdataset
                           |
                    +--------------+
                    | Preprocessing |
                    +--------------+
                    | - Rename vars (tas -> tmax, valid_time -> time)
                    | - Drop Feb 29
                    | - Spatial subset (lat/lon region)
                    | - Spatial mean -> 1D daily time series (degC)
                    | - Select ensemble member
                    | - Group by year -> 2D array (N_years x 365)
                    +--------------+
                           |
                    tmx_yearly_arr
                    (N_years, 365)
                           |
              +----------------------------+
              | Climatological Mean         |
              | calculate_seasonal_mean_full|
              +----------------------------+
              | 2D moving window:           |
              |   [+/-15 years, +/-15 days] |
              | Periodic DOY, shifted year  |
              +----------------------------+
                     |              |
              seasonal_mean_2   weight_mean
              (N_years, 365)   (N_years, 365)
                     |
              +----------------------------+
              | Edge Extrapolation          |
              | find_extrapolation          |
              +----------------------------+
              | Replace first/last 15 years |
              | Weighted linear fit (30 yr) |
              +----------------------------+
                     |
              seasonal_mean_2 (corrected)
                     |
              +----------------------------+
              | Anomaly                     |
              +----------------------------+
              | tmx_anom = tmx_yearly_arr   |
              |          - seasonal_mean_2  |
              +----------------------------+
                     |
                 tmx_anom
              (N_years, 365)
                     |
              +----------------------------+
              | Percentile Threshold        |
              | calculate_T_threshold_full  |
              +----------------------------+
              | 2D moving window:           |
              |   [+/-15 years, +/-15 days] |
              | np.percentile(window, 90)   |
              +----------------------------+
                     |              |
               T_threshold    Tthresh_weights
              (N_years, 365)  (N_years, 365)
                     |
              +----------------------------+
              | Edge Extrapolation          |
              | find_extrapolation          |
              +----------------------------+
              | Replace first/last 15 years |
              | Weighted linear fit (50 yr) |
              +----------------------------+
                     |
               T_threshold (corrected)
              (N_years, 365)
                     |
                   OUTPUT
         Anomaly-based evolving threshold
         per ensemble member, per year, per DOY
```

---

## 7. Differences from `hw_threshold_block.py`

| Aspect | `hw_threshold_block.py` (Static) | Notebook (Evolving) |
|--------|----------------------------------|---------------------|
| **Year handling** | Pools ALL years in the time block into a single percentile per DOY | Sliding year window centered on each year; threshold varies by year |
| **Output shape** | 1D: `(365,)` | 2D: `(N_years, 365)` |
| **Seasonal cycle** | Not removed — percentile computed on raw temperatures | Removed before percentile calculation; added back after |
| **What the percentile captures** | Mixed signal: seasonal cycle + trend + variability | Pure variability (anomalies only) |
| **DOY boundary** | Circular wrapping (same) | Circular wrapping (same) |
| **Year boundary** | N/A (all years pooled) | Window shifting + weighted linear extrapolation |
| **Spatial handling** | Area-weighted regional mean (`cos(lat)` weighting) | Simple arithmetic mean over region |
| **Ensemble handling** | One threshold file per ensemble member (batch via PBS) | Loop over ensemble members within script |
| **Climate stationarity assumption** | Assumes climate is stationary within the pooling period | No stationarity assumption; threshold tracks the evolving mean |
| **Percentile inputs** | Raw temperatures within DOY window | Temperature anomalies within year x DOY window |

---

## 8. Known Issues and Notes

1. **Typo in `calculate_T_threshold` (cell 6):** Uses `np.zero(...)` which should be `np.zeros(...)`. This function is the simpler 1D variant (not used in the evolving pipeline), but should be fixed in the refactor.

2. **Misleading docstrings:** Several functions have the docstring *"Calculate the number of heatwave days for each year in the dataset"* — inherited from an earlier version. The functions actually compute climatological means or percentile thresholds.

3. **`hw_threshold_evolving.py` is a duplicate:** Currently an exact copy of `hw_threshold_block.py`. It has not yet been updated to implement the evolving methodology described here.

4. **No area weighting in spatial average:** The notebook uses a simple `mean(dim=("lat", "lon"))` without cosine-latitude weighting, unlike `hw_threshold_block.py` which uses `cos(lat)` weights. For the PNW region (40--60N) this introduces a modest bias toward higher latitudes.

5. **Two code paths in the notebook:** The notebook contains two distinct approaches:
   - **Cells 24--25 (per-ensemble evolving):** The full algorithm documented here. Uses `calculate_seasonal_mean_full` + `calculate_T_threshold_full` + edge extrapolation.
   - **Cell 34 (all-ensemble static):** A simpler pipeline using `calculate_seasonal_mean` (interior-only) + `calculate_T_threshold` (1D). Pools all ensemble members before computing percentiles. This is **not** the evolving approach and is closer to the block method.

   The `.py` refactor should implement the evolving approach from cells 24--25.

6. **Extrapolation fit window asymmetry:** The edge extrapolation uses different fit lengths for the leading edge vs. trailing edge of the record. For the leading edge (first 15 years), the fit window starts at the edge year: `years[i:i+30]`. For the trailing edge (last 15 years), it ends at the edge year: `years[N-30:N+i]`. Both fit 30 values for climatology (or 50 for threshold), but the position of the target year relative to the fit window differs — it is at the start for the leading edge and at the end for the trailing edge.
