#!/usr/bin/env python3
"""Screening-order efficiency and exploratory past-year hospitalization analyses."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import statsmodels.api as sm

from analysis import M, build, estimate, load_data


def compact(row):
    keys = ["n_unweighted", "domain_n_unweighted", "millions", "pct", "effective_n", "design_df"]
    return {**{k: row[k] for k in keys},
            "millions_lo": row["millions_lo_t"], "millions_hi": row["millions_hi_t"],
            "pct_lo": row["pct_lo_kg"], "pct_hi": row["pct_hi_kg"],
            "nchs_presentable": row["nchs_presentable_proportion"]}


def jackknife(full, stat_fn, df):
    """Delete-one-PSU jackknife with NHANES stratification."""
    base = full["WTMECPRP"].to_numpy(dtype=float)
    strata = full["SDMVSTRA"].to_numpy()
    psus = full["SDMVPSU"].to_numpy()
    full_values = stat_fn(base)
    replicates = []
    for h in pd.unique(strata):
        if pd.isna(h):
            continue
        hmask = strata == h
        levels = [p for p in pd.unique(psus[hmask]) if not pd.isna(p)]
        for p in levels:
            nh = len(levels)
            rw = base.copy()
            deleted = hmask & (psus == p)
            rw[deleted] = 0.0
            rw[hmask & ~deleted] *= nh / (nh - 1.0)
            replicates.append((h, nh, stat_fn(rw)))
    results = {}
    for key, point in full_values.items():
        se2 = 0.0
        for h in pd.unique(strata):
            reps = [(nh, values[key]) for hh, nh, values in replicates if hh == h]
            if not reps:
                continue
            nh = reps[0][0]
            values = np.array([v for _, v in reps])
            se2 += (nh - 1.0) / nh * np.sum((values - values.mean()) ** 2)
        se = float(np.sqrt(se2))
        crit = student_t.ppf(0.975, df)
        results[key] = {"estimate": point, "se": se,
                        "lo": point - crit * se, "hi": point + crit * se}
    return results


def order_steps(full, primary, order):
    b = lambda x: np.asarray(x, dtype=bool)
    domain, eligible = b(full["domain"]), b(primary["eligible"])
    path_a, path_b, path_c = (b(primary[k]) for k in ["path_a", "path_b", "path_c"])
    bmi = full["BMXBMI"].to_numpy(dtype=float)
    htn, prediab = b(full["htn_class"]), b(full["prediabetes"])
    history = b(full["chf"] | full["ckd"] | full["mi"] | full["stroke"])
    diabetes = b((full["DIQ010"] == 1) | (full["DIQ050"] == 1) | (full["DIQ070"] == 1))
    base = domain & ~diabetes & ~b(full["on_glp1"])
    remaining = base & ~history & ~path_a
    steps = [
        {"step": "0_proxy", "new": eligible & history, "pool": None},
        {"step": "1_bmi", "new": eligible & ~history & path_a, "pool": base & ~history},
    ]
    if order == "BP_then_HbA1c":
        steps += [
            {"step": "2_blood_pressure", "new": eligible & ~history & ~path_a & path_b & htn,
             "pool": remaining & (bmi >= 30)},
            {"step": "3_hba1c", "new": eligible & ~history & ~path_a & ~path_b & path_c & prediab,
             "pool": remaining & ~path_b & (bmi >= 27)},
        ]
    else:
        hba1c_positive = path_c & prediab
        steps += [
            {"step": "2_hba1c", "new": eligible & ~history & ~path_a & hba1c_positive,
             "pool": remaining & (bmi >= 27)},
            {"step": "3_blood_pressure", "new": eligible & ~history & ~path_a & path_b & htn & ~hba1c_positive,
             "pool": remaining & (bmi >= 30) & ~hba1c_positive},
        ]
    return steps


def run(data_dir, out_dir, download=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full = load_data(data_dir, download)
    full["hospitalized"] = full["HUQ071"].eq(1)
    primary = build(full)
    b = lambda x: np.asarray(x, dtype=bool)
    domain, eligible = b(full["domain"]), b(primary["eligible"])
    design = full.loc[domain, ["SDMVSTRA", "SDMVPSU"]].dropna()
    df = int(design.drop_duplicates().shape[0] - design["SDMVSTRA"].nunique())
    weights = full["WTMECPRP"].to_numpy(dtype=float)

    groups = {
        "initially_flagged": b(primary["detectable"]),
        "potentially_missed": b(primary["missed"]),
        "hba1c_added": b(primary["missed_prediabetes"]),
    }
    groups["other_measurement_added"] = groups["potentially_missed"] & ~groups["hba1c_added"]
    hospitalized = b(full["hospitalized"])
    rows = []
    for name, mask in groups.items():
        rows.append({"group": name, "candidate_n": int(mask.sum()),
                     "hospitalized_n": int((mask & hospitalized).sum()),
                     **compact(estimate(full, mask & hospitalized, mask))})
    hospitalization = pd.DataFrame(rows)
    hospitalization.to_csv(out_dir / "hospitalization_by_group.csv", index=False)

    def unadjusted(w):
        values = {name: float(w[mask & hospitalized].sum() / w[mask].sum()) for name, mask in groups.items()}
        values["missed_minus_flagged"] = values["potentially_missed"] - values["initially_flagged"]
        values["hba1c_minus_flagged"] = values["hba1c_added"] - values["initially_flagged"]
        return values

    unadjusted = jackknife(full, unadjusted, df)
    X = pd.DataFrame({
        "intercept": 1.0,
        "missed": groups["potentially_missed"].astype(float),
        "age65_74": b(full["agegrp"] == "Age 65–74").astype(float),
        "men": b(full["sex"] == "Men").astype(float),
    }, index=full.index)
    y = hospitalized.astype(float)

    def adjusted(w):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.GLM(y[eligible], X.loc[eligible], family=sm.families.Binomial(),
                         freq_weights=w[eligible]).fit(disp=0, maxiter=100)
        values = {}
        for name, value in [("initially_flagged", 0.0), ("potentially_missed", 1.0)]:
            standardized = X.loc[eligible].copy()
            standardized["missed"] = value
            predicted = np.asarray(fit.predict(standardized))
            values[name] = float(np.sum(w[eligible] * predicted) / w[eligible].sum())
        values["missed_minus_flagged"] = values["potentially_missed"] - values["initially_flagged"]
        return values

    adjusted = jackknife(full, adjusted, df)
    rows = []
    for model, results in [("unadjusted", unadjusted), ("age_sex_standardized", adjusted)]:
        for measure in ["initially_flagged", "potentially_missed", "missed_minus_flagged"]:
            rows.append({"model": model, "measure": measure,
                         **{k: 100 * v for k, v in results[measure].items()}})
    rows.append({"model": "unadjusted_secondary", "measure": "hba1c_minus_flagged",
                 **{k: 100 * v for k, v in unadjusted["hba1c_minus_flagged"].items()}})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(out_dir / "hospitalization_contrasts.csv", index=False)

    orders = {name: order_steps(full, primary, name) for name in ["BP_then_HbA1c", "HbA1c_then_BP"]}
    step_rows, testing_masks = [], {}
    for order, steps in orders.items():
        testing_union = np.zeros(len(full), dtype=bool)
        for step in steps:
            new = np.asarray(step["new"], dtype=bool)
            if step["pool"] is None:
                continue
            pool = np.asarray(step["pool"], dtype=bool)
            if step["step"] != "1_bmi":
                testing_union |= new
            pool_row, new_row = compact(estimate(full, pool, domain)), compact(estimate(full, new, domain))
            step_rows.append({
                "order": order, "step": step["step"], "pool_n": int(pool.sum()), "new_n": int(new.sum()),
                "assessments_per_1000": pool_row["pct"] * 10,
                "assessments_per_1000_lo": pool_row["pct_lo"] * 10,
                "assessments_per_1000_hi": pool_row["pct_hi"] * 10,
                "new_candidates_millions": new_row["millions"], "new_per_1000": new_row["pct"] * 10,
                "marginal_assessments_per_new": weights[pool].sum() / weights[new].sum() if step["step"] != "1_bmi" else np.nan,
            })
        testing_masks[order] = testing_union
    assert np.array_equal(testing_masks["BP_then_HbA1c"], testing_masks["HbA1c_then_BP"])
    pd.DataFrame(step_rows).to_csv(out_dir / "screening_order_steps.csv", index=False)

    def order_stat(w):
        values = {}
        for order, steps in orders.items():
            testing = [s for s in steps if s["step"] not in ["0_proxy", "1_bmi"]]
            assessments = sum(float(np.sum(w * np.asarray(s["pool"], dtype=bool))) for s in testing)
            identified = sum(float(np.sum(w * np.asarray(s["new"], dtype=bool))) for s in testing)
            prefix = f"{order}|"
            values[prefix + "assessments_millions"] = assessments / M
            values[prefix + "assessments_per_1000"] = 1000 * assessments / np.sum(w * domain)
            values[prefix + "identified_millions"] = identified / M
            values[prefix + "assessments_per_identified"] = assessments / identified
        for measure in ["assessments_millions", "assessments_per_1000", "assessments_per_identified"]:
            values[f"HbA1c_first_minus_BP_first|{measure}"] = values[f"HbA1c_then_BP|{measure}"] - values[f"BP_then_HbA1c|{measure}"]
        return values

    results = jackknife(full, order_stat, df)
    comparison = pd.DataFrame([
        {"order_or_contrast": key.split("|", 1)[0], "measure": key.split("|", 1)[1], **row}
        for key, row in results.items()
    ])
    comparison.to_csv(out_dir / "screening_order_comparison.csv", index=False)
    print(hospitalization.to_string(index=False))
    print(contrasts.to_string(index=False))
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="outputs/upgrade")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, args.download)
