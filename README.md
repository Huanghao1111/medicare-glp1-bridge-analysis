# Medicare GLP-1 Bridge: NHANES and KNHANES analyses

Reproducible analysis for the revised manuscript using NHANES 2017–March 2020. The `knhanes/` directory contains the harmonized 2017–2019 KNHANES external-validation analysis; see `knhanes/README.md` for data placement and run instructions.

## Run

```bash
python -m pip install -r requirements.txt
python analysis.py --download
```

NHANES files are downloaded from the CDC into `data/`; CSV results are written to `outputs/`. To use existing files or change locations:

```bash
python analysis.py --data-dir data --out-dir outputs
```

For the screening-order and exploratory hospitalization analyses:

```bash
python upgrade_analysis.py --data-dir data --out-dir outputs/upgrade
```

Use `--download` when running either script with an empty data directory.

## Outputs

- `main_results.csv`: candidate population, diagnosis-detectable proxy, and potentially missed group
- `restriction_estimates.csv`: diabetes, current GLP-1 use, and exploratory MASH-proxy restrictions
- `sensitivity_estimates.csv`: alternative clinical and screening definitions
- `subgroup_estimates.csv`: demographic and socioeconomic subgroups
- `awareness_estimates.csv`: self-reported prediabetes and hypertension awareness
- `missing_data_bounds.csv`: deterministic missing-data bounds
- `missingness.csv`: component missingness

Under `outputs/upgrade/`:

- `hospitalization_by_group.csv`: survey-weighted past-year hospitalization by candidate group
- `hospitalization_contrasts.csv`: unadjusted and age/sex-standardized hospitalization contrasts
- `screening_order_steps.csv`: step-specific simulated assessments and added candidates
- `screening_order_comparison.csv`: total assessment burden under the two testing orders

Potential candidates are not validated 2026 program eligibility. The potentially missed group is a diagnosis-based screening proxy, not observed claims invisibility; NHANES was not linked to Medicare claims. The MASH measure is an exploratory elastography proxy, and obstructive sleep apnea is not quantified.

Hospitalization is a cross-sectional phenotype, not external validation, an incident outcome, or evidence of treatment benefit. Screening-order results are simulated blood-pressure/HbA1c assessments; the shared BMI gateway is not counted in assessment burden, and neither costs nor cost-effectiveness are estimated.
