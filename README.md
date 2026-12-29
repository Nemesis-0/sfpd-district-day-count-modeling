# District-Day Count Modeling of Police Incident Reports

**How sensitive are seasonal patterns in San Francisco police reports to dependence between nearby days?**

The apparent April dip came mostly from 2020. Across ten districts, April averaged 66% as many initial reports per day as January that year. In every other year from 2018 to 2025, the ratio was between 0.95 and 1.03. San Francisco’s COVID-19 shelter-in-place order took effect in March 2020. The comparison cannot isolate its effect on incidents or reporting.

After adjustment for district and calendar effects, the April-to-January ratio was 0.941 across all 29,220 district-days and 0.988 when 2020 was omitted. The 2025-to-2018 ratio stayed near 0.625. These estimates describe reports by incident date. Population exposure and the probability of reporting are unknown.

[Block analysis](#how-much-does-the-dependence-assumption-matter) · [Large residuals and the event calendar](#which-district-days-drive-the-largest-errors)

## Project Overview

A police report can have several rows in DataSF, one for each recorded category. PySpark groups rows by `Incident ID` before counting reports. A separate table retains the individual report categories.

The main analysis focuses on `Initial`, `Coplogic Initial`, and `Vehicle Initial` reports from **January 1, 2018 through December 31, 2025**. Supplement reports are excluded so that later updates to existing reports are not treated as new report occurrences.

Temporal summaries and district-day counts are indexed by the recorded **Incident Date** rather than the report-filing date.

## Data

**Source** · [DataSF, Police Department Incident Reports 2018 to Present](https://data.sf.gov/Public-Safety/Police-Department-Incident-Reports-2018-to-Present/wg3w-h783)<br>
**Snapshot date:** July 22, 2026  
**Primary analysis period:** January 1, 2018 – December 31, 2025

Later downloads from DataSF may yield slightly different counts because historical records are periodically revised.

The raw snapshot contains:

- **1,048,600 rows**
- **869,759 unique report IDs**
- **709,510 Initial-report IDs** in the primary analysis population

The raw CSV is too large to include. The archived July 22 extract used this filename:

```text
sfpd_incidents_2018_present_2026-07-22.csv
```

## Analytical Workflow

The project includes:

- PySpark-based data ingestion and schema normalization
- Missingness and data-type validation
- Record-level consistency checks across report IDs
- Construction of report-level and report-category-level analytical datasets
- Spark SQL analysis of temporal, categorical, and geographic patterns
- Construction of a complete police-district-by-day count panel
- Poisson regression as a baseline count model
- Negative Binomial (NB2) modeling for overdispersed counts
- Interpretation through expected count ratios
- Residual and extreme-observation diagnostics
- Within-district residual autocorrelation analysis
- Negative Binomial GEE with an AR(1) working correlation as a temporal-dependence sensitivity analysis

## Descriptive Findings

### Long-Term Report Volume

Mean daily Initial-report volume declines from approximately **289 reports per day in 2018** to **219 in 2020**, partially recovers during 2021–2023, and then falls to approximately **209 in 2024** and **180 in 2025**.

The magnitude of these long-term changes is substantially larger than the pooled calendar-month differences.

### Incident Composition

**Larceny Theft** is the most prevalent category, appearing in approximately **38% of Initial reports** over the full analysis period.

Category composition also changes over time. Malicious Mischief, Motor Vehicle Theft, and Burglary all increase in relative prevalence around 2020, although the persistence of these changes differs across categories. Motor Vehicle Theft remains relatively elevated through 2024, while the increases in Malicious Mischief and Burglary are less persistent.

Because a report may contain multiple incident categories, category prevalence is non-exclusive and does not sum to 100%.

### Geographic Distribution

Among in-city Initial reports, **Central** accounts for the largest cumulative share, followed by **Northern, Mission, and Southern**.

District composition changes over time. Central represents a smaller share of reports in later years, while districts including Southern and Tenderloin become relatively more prominent.

These results describe report volume rather than population- or exposure-adjusted crime risk.

### Calendar Patterns

Across the pooled 2018–2025 period:

- **April** has the lowest mean daily Initial-report volume in this snapshot (231.14, compared with 232.35 in December).
- **August** has the highest mean daily Initial-report volume.
- **Friday** has the highest mean daily volume across weekdays.
- **Sunday** has the lowest.

Recorded incident times also exhibit substantial heaping at round clock times, particularly minutes `00` and `30`, so hourly patterns are interpreted cautiously.

The unadjusted calendar comparison includes all **709,510** Initial reports. Removing each year in turn leaves April lowest in four samples and December in four. Without 2020, December is lowest at 234.29. Without both 2020 and 2023, March is lowest at 231.85. These post-hoc exclusions illustrate sensitivity to year composition. The ten-district model uses **697,486** reports on 29,220 district-days.

## Count Modeling

The modeled outcome is the number of Initial-report IDs associated with each incident date and police district.

For district $d$ and date $t$, the primary model is:

```math
Y_{dt} \sim \mathrm{NB2}(\mu_{dt}, \alpha)
```

with

```math
\log(\mu_{dt})
=
\beta_0
+
\beta_{\mathrm{district}(d)}
+
\beta_{\mathrm{year}(t)}
+
\beta_{\mathrm{month}(t)}
+
\beta_{\mathrm{weekday}(t)}
```

and conditional variance

```math
\mathrm{Var}(Y_{dt}\mid X)
=
\mu_{dt}+\alpha\mu_{dt}^{2}.
```

The reference categories are:

- Central police district
- 2018
- January
- Monday

Because the model does not include a population or exposure offset, exponentiated coefficients are interpreted as **expected count ratios**, not population-standardized incidence rate ratios.

## Model Selection

A Poisson baseline exhibits substantial residual overdispersion:

- Raw variance-to-mean ratio: approximately **5.45**
- Poisson Pearson dispersion: approximately **2.03**
- Poisson deviance / residual degrees of freedom: approximately **1.92**

The Negative Binomial model provides a substantially improved variance specification:

- Estimated NB2 dispersion parameter: **α = 0.0382**
- NB2 Pearson dispersion: approximately **1.09**
- Substantially lower AIC and BIC than the Poisson baseline

NB2 is therefore retained as the primary count model.

## Adjusted Findings

After simultaneously adjusting for district, year, month, and weekday:

- The model estimates a common 2025-to-2018 ratio of **0.625** across districts. Unadjusted ratios of mean daily reports varied from 0.425 in Central to 0.822 in Tenderloin.
- Geographic differences across police districts remain substantial.
- Calendar-month effects are comparatively modest relative to the annual shifts.
- August remains slightly above the January reference level, while March and April are lower.
- Friday remains approximately **10% above Monday**, while Sunday remains below the Monday reference level.

These estimates represent **adjusted associations rather than causal effects**.

## Model Diagnostics and Sensitivity Analysis

The NB2 model substantially improves the count variance specification, but its Pearson residuals retain positive within-district temporal dependence.

The average lag-1 residual autocorrelation is approximately **0.28**.

To assess whether this dependence materially changes the estimated covariate effects, the primary mean specification is re-estimated using a Negative Binomial GEE with:

- Police district as the clustering unit
- An AR(1) working correlation structure
- The NB2 dispersion estimate fixed at **α = 0.0382**

The estimated AR(1) working correlation is approximately **0.30**.

The substantive effect estimates are highly stable between NB2 and GEE:

- Median relative count-ratio difference: **0.029%**
- Mean relative count-ratio difference: **0.172%**
- Maximum relative count-ratio difference: **0.899%**

The GEE analysis is therefore used as a **coefficient-stability sensitivity analysis** rather than as a replacement for the primary NB2 specification.

### How much does the dependence assumption matter?

The script `calendar_sensitivity.py` fits the same log mean with dispersion fixed at 0.0382. It sums first-order score influences over all ten districts by date. Each contiguous block receives one random sign shared by every district and date in that block. These are approximate 95% multiplier intervals using 9,999 draws, starting on January 1, 2018 and retaining the short final block.

The annual comparison and the Friday-to-Monday contrast stayed on the same side of one for all three block lengths. The April-to-January interval crossed one at the two longer lengths.

| Expected count ratio | Estimate | 14 days | 28 days | 56 days |
|---|---:|---:|---:|---:|
| 2025 / 2018 | 0.625 | 0.612–0.639 | 0.611–0.640 | 0.610–0.640 |
| April / January | 0.941 | 0.895–0.990 | 0.884–1.002 | 0.875–1.011 |
| August / January | 1.030 | 0.980–1.083 | 0.967–1.096 | 0.958–1.105 |
| Friday / Monday | 1.101 | 1.087–1.114 | 1.087–1.115 | 1.085–1.117 |

The 28-day April interval barely includes 1. Shifting the block boundaries by 0 through 27 days, while retaining partial blocks at either end, gave upper limits from 0.997 to 1.009. Only 16 of the 28 intervals included 1. All grids use the same observations and restart from the same random stream. They illustrate sensitivity to block placement and do not provide 28 independent tests.

The April ratio also moves to 0.988 without 2020, 0.925 without 2023 and 0.977 without both. The estimated 2025 ratio stays near 0.625 in those fits. A common sign preserves within-block co-movement but does not model dependence across blocks or uncertainty about the dispersion estimate. Dates with extreme residuals require independent evidence before attribution.

Using the included daily counts, run `python3 -B calendar_sensitivity.py`. The additional calculation was tested with Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3. The script checks both populations. It leaves the original Spark workflow unchanged.

### Which district days drive the largest errors?

On August 12, 2023, Richmond recorded **156 initial reports** against a fitted mean of **17.84**. The average on the four preceding and four following Saturdays was 21.5. Of the 156 report IDs, 134 included a Larceny Theft category. That count is the same using just the first row per ID or checking all categories attached to the ID.

The ten largest positive Pearson residuals occurred in two districts. Six Richmond dates coincided with Outside Lands. Four Tenderloin dates coincided with Pride parade Sundays. These are incident dates. The district and date do not identify an individual report as event-related.

| Incident date | Police district | Reports | Fitted mean | Pearson residual |
|---|---|---:|---:|---:|
| 2023-08-12 | Richmond | 156 | 17.84 | 25.22 |
| 2024-08-10 | Richmond | 106 | 14.49 | 19.29 |
| 2023-08-13 | Richmond | 115 | 16.64 | 18.86 |
| 2022-06-26 | Tenderloin | 136 | 22.94 | 17.23 |
| 2023-08-11 | Richmond | 107 | 19.23 | 15.20 |
| 2024-06-30 | Tenderloin | 97 | 18.30 | 14.11 |
| 2019-06-30 | Tenderloin | 107 | 24.48 | 11.99 |
| 2023-06-25 | Tenderloin | 94 | 22.53 | 11.04 |
| 2019-08-10 | Richmond | 70 | 19.38 | 8.72 |
| 2024-08-09 | Richmond | 57 | 15.62 | 8.29 |

The events and districts were selected after looking at the residuals. The expanded calendar includes 21 Richmond festival days and six Tenderloin parade days. The adjusted NB2 model adds one indicator for each event in its corresponding district, with dispersion fixed at 0.0382. Separate omission checks remove either district days or every district on the selected dates.

Adding the event indicators reduced the estimated August-to-January ratio from 1.030 to 1.014. The annual ratio changed by less than 0.0003.

| Fit | 2025 / 2018 | April / January | August / January | Friday / Monday |
|---|---:|---:|---:|---:|
| Original mean | 0.62516 | 0.94069 | 1.02963 | 1.10064 |
| Add both indicators | 0.62495 | 0.94074 | 1.01360 | 1.09717 |
| Omit ten largest positive residuals | 0.62513 | 0.94075 | 1.01937 | 1.09904 |
| Omit the same ten dates citywide | 0.62511 | 0.94076 | 1.01994 | 1.09915 |
| Omit all 27 calendar cells | 0.62487 | 0.94075 | 1.01296 | 1.09761 |

The April pattern varies much more across periods. Refitting the original specification separately gives April/January ratios of **0.983** in 2018–19, **0.789** in 2020–21 and **1.001** in 2022–25. These post-hoc point estimates do not establish an event effect or a stable seasonal minimum.

By default, `python3 -B event_days.py` reads `district_counts.csv`. To include the breakdown by incident category, pass the original July 2026 extract as an argument. The reference and indicator fits were also checked against statsmodels GLM. The supplementary scripts require NumPy and pandas only. Tested combinations were Python 3.12.16 with NumPy 2.3.5 and pandas 2.2.3, and Python 3.13.5 with NumPy 2.2.2, pandas 2.2.3 and statsmodels 0.14.4 for the separate GLM check.

<details>
<summary>Sources for festival and parade dates</summary>

**Outside Lands** · Friday through Sunday, with links to transit notices for [2018](https://www.sfmta.com/blog/weekend-outside-lands-pistahan-parade-and-salesforce-transit-center-block-party), [2019](https://www.sfmta.com/ar/media/18510/download?inline=#page=8), [2021](https://www.sfmta.com/media/28962/download?inline=#page=1), [2022](https://www.sfmta.com/media/32604/download?inline=#page=1), [2023](https://www.sfmta.com/notices/outside-lands-2023), [2024](https://www.sfmta.com/notices/outside-lands-2024) and [2025](https://www.sfmta.com/reports/outside-lands-fri-aug-8-sun-aug-10). The 2021 dates were in October.

**Pride parade dates** · [2018](https://abc7news.com/post/1-million-expected-to-gather-for-sf-pride-parade-festivities/3644542/), [2019](https://www.sfmta.com/blog/pride-weekend-2019-generations-resistance), [2022](https://www.sfmta.com/blog/person-pride-parade-celebrations-return-month), [2023](https://www.sfmta.com/sites/default/files/reports-and-documents/2023/06/weekend_061423.pdf#page=4), [2024](https://www.sfmta.com/tl/node/39769) and [2025](https://www.sfmta.com/blog/countdown-pride-weekend-events-explore-and-muni-travel-tips). Only parade Sunday enters the indicator.

</details>

## Interpretation and Limitations

### Reported Incidents versus Underlying Crime

The dataset records police incident reports rather than the complete underlying incidence of crime. Changes in report volume may reflect changes in criminal activity, reporting behavior, police recording practices, online reporting systems, or other institutional processes.

The results therefore describe **reported SFPD incidents** and should not be interpreted directly as changes in underlying crime risk.

### Geographic Exposure

The district-level models do not include population, foot traffic, employment, tourism, or other exposure measures.

District effects therefore represent differences in expected report counts rather than per-capita or exposure-adjusted crime rates.

### Observational Interpretation

The models estimate adjusted associations rather than causal effects. Year indicators summarize differences across years after adjustment for district, month, and weekday, but they do not identify the causes of those differences.

### Recorded Incident Time

The incident-time field exhibits substantial heaping at round clock times. Hourly patterns should therefore be interpreted as patterns in recorded incident times rather than precise behavioral timing.

### Temporal Dependence

NB2 substantially improves the variance specification but does not eliminate within-district temporal dependence.

The GEE sensitivity analysis indicates that the principal effect estimates are highly stable to an AR(1) working correlation structure. However, only **10 police-district clusters** are available, so GEE robust standard errors and significance tests are not emphasized.

### Additive Mean Structure

The primary model uses additive district and calendar effects and does not include district-by-year interactions or district-specific temporal trends.

Adjusted district effects should therefore be interpreted as average differences across the 2018–2025 study period rather than as time-invariant district relationships.

## Repository Files

```text
sfpd_district_day_count_modeling.ipynb   # Complete analysis notebook
calendar_sensitivity.py        # Date blocks and calendar ranks
event_days.py                  # District-day influence and period fits
district_counts.csv            # Daily totals and counts for ten districts
requirements.txt               # Python dependencies
.gitignore                     # Excludes raw data and local files
```

The raw CSV remains local and is intentionally excluded from version control.

## Requirements

- Python 3
- Java 17 or 21 for the notebook
- PySpark 4 for the notebook
- pandas
- NumPy
- Matplotlib
- statsmodels

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

## Reproducibility

### Daily counts and model diagnostics

With NumPy and pandas installed, run these two commands from the repository root.

    python3 -B calendar_sensitivity.py
    python3 -B event_days.py

The [daily panel](district_counts.csv) contains 2,922 dates. The first count column includes all 709,510 initial reports. The ten district columns cover 697,486 of those reports. Reports outside San Francisco or without a usable district explain the difference. The scripts check the table, refit the count model and report how the estimates change across block lengths, omitted years and event dates. Only the category breakdown requires individual records.

The daily counts come from the July 22, 2026 DataSF extract, released under the [Open Data Commons Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/1-0/). The public table contains no report identifiers or individual locations.

### Rebuild from the original file

    python3 -B calendar_sensitivity.py sfpd_incidents_2018_present_2026-07-22.csv
    python3 -B event_days.py sfpd_incidents_2018_present_2026-07-22.csv

With a path supplied, the scripts verify the SHA-256 in `calendar_sensitivity.py`, rebuild the panel and compare each count. A fresh download can include revisions to older incidents. Renaming it will not reproduce the archived extract.

### Run the full Spark notebook

Use a separate Python environment and run `python3 -m pip install -r requirements.txt`. The [notebook](sfpd_district_day_count_modeling.ipynb) uses an existing `JAVA_HOME` or locates Java on `PATH`. Spark interprets timestamps in `America/Los_Angeles`. The default input is the July extract in the project root. To explore a different vintage, set `SFPD_CSV` to its path before starting the kernel. Keep the original date window and check the population counts before comparing results.
