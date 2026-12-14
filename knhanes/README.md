# KNHANES 2017–2019 external-validation analysis

These scripts reproduce the harmonized Tier B common-core analysis reported in the manuscript. The analysis does not estimate Korean Medicare eligibility or claims invisibility.

## Data

Download the 2017, 2018, and 2019 ALL SAS datasets from the Korea Disease Control and Prevention Agency's KNHANES portal, following its registration and data-use requirements:

https://knhanes.kdca.go.kr/knhanes/

Raw data are not redistributed in this repository. Place the files as follows:

```text
knhanes/data/2017/hn17_all.sas7bdat
knhanes/data/2018/hn18_all.sas7bdat
knhanes/data/2019/hn19_all.sas7bdat
```

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python knhanes/run_knhanes_analysis.py
python knhanes/weighted_knhanes_analysis.py
```

Results are written to `knhanes/outputs/`:

- `unweighted_feasibility_counts.csv`: annual and pooled sample-flow counts.
- `unweighted_screening_steps.csv`: unweighted assessment pools and added candidates by testing order.
- `weighted_feasibility_estimates.csv`: design-based common-core proportions and confidence intervals.
- `weighted_screening_order.csv`: simulated assessment burden and blood-pressure/HbA1c order contrasts.

The pooled examination weight is `wt_itvex / 3`. Variance estimation uses primary sampling units and year-by-stratum strata. Heart failure, antihypertensive medication classes, and current GLP-1 use are not sufficiently harmonized and are omitted from this common-core validation.
