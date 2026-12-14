#!/usr/bin/env python3
"""Design-based KNHANES feasibility estimates; countries are never pooled."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from run_knhanes_analysis import prepare, build, order_steps

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


def variance(u, data):
    design = pd.DataFrame({"u": u, "year": data["year"].to_numpy(),
                           "strata": data["kstrata"].to_numpy(),
                           "psu": data["psu"].to_numpy()})
    psu = design.groupby(["year", "strata", "psu"])["u"].sum().reset_index()
    value = 0.0
    for _, group in psu.groupby(["year", "strata"]):
        if len(group) > 1:
            value += len(group) / (len(group) - 1) * ((group["u"] - group["u"].mean()) ** 2).sum()
    return value


def proportion(mask, data, domain):
    weight = data["analysis_weight"].to_numpy()
    denominator = weight[domain].sum()
    p = weight[mask & domain].sum() / denominator
    u = np.where(domain, weight * (np.asarray(mask, dtype=float) - p), 0.0) / denominator
    return p, np.sqrt(variance(u, data))


def design_df(data, domain):
    design = data.loc[domain, ["year", "kstrata", "psu"]].dropna().drop_duplicates()
    return int(len(design) - design.groupby(["year", "kstrata"]).ngroups)


def estimates(data, result, label, tier):
    core_domain = result["domain"] & data["analysis_weight"].gt(0)
    eligible_domain = result["eligible"] & data["analysis_weight"].gt(0)
    specifications = [(measure, "core_domain") for measure in
                      ("eligible", "detectable", "measurement_added", "added_bmi35", "added_bp", "added_hba1c")]
    specifications += [(measure, "eligible_domain") for measure in ("measurement_added", "added_hba1c")]
    rows = []
    df = design_df(data, core_domain)
    critical = student_t.ppf(0.975, df)
    for measure, denominator_name in specifications:
        domain = core_domain if denominator_name == "core_domain" else eligible_domain
        mask = result[measure] & domain
        p, se = proportion(mask, data, domain)
        output_measure = measure if denominator_name == "core_domain" else measure + "_share_of_eligible"
        rows.append({"tier": tier, "year": label, "measure": output_measure,
                     "denominator": denominator_name, "n": int(mask.sum()), "domain_n": int(domain.sum()),
                     "pct": 100 * p, "se_pp": 100 * se, "ci_lo": 100 * (p - critical * se),
                     "ci_hi": 100 * (p + critical * se),
                     "relative_se": se / p if p > 0 else np.nan, "design_df": df,
                     "preliminary_stability": "adequate" if mask.sum() >= 30 and p > 0 and se / p < 0.30
                     else "small_cell_or_imprecise"})
    return rows


def order_comparison(data, result):
    domain = result["domain"] & data["analysis_weight"].gt(0)
    df = design_df(data, domain)
    orders = {name: order_steps(data, result, name) for name in ("BP_then_HbA1c", "HbA1c_then_BP")}
    base_weight = data["analysis_weight"].to_numpy()
    strata = (data["year"].astype(str) + "|" + data["kstrata"].astype(str)).to_numpy()
    psus = data["psu"].to_numpy()

    def statistic(weight):
        values = {}
        for order, steps in orders.items():
            assessments = sum(weight[pool].sum() for _, pool, _ in steps)
            identified = sum(weight[new].sum() for _, _, new in steps)
            values[order + "|assessments_per_1000"] = 1000 * assessments / weight[domain].sum()
            values[order + "|new_per_1000"] = 1000 * identified / weight[domain].sum()
        bp = values["BP_then_HbA1c|assessments_per_1000"]
        ha = values["HbA1c_then_BP|assessments_per_1000"]
        values["reduction_per_1000"] = bp - ha
        values["relative_reduction_pct"] = 100 * (bp - ha) / bp
        return values

    point = statistic(base_weight)
    replicates = []
    for stratum in pd.unique(strata):
        if pd.isna(stratum):
            continue
        in_stratum = strata == stratum
        levels = [level for level in pd.unique(psus[in_stratum]) if not pd.isna(level)]
        for level in levels:
            nh = len(levels)
            revised = base_weight.copy()
            deleted = in_stratum & (psus == level)
            revised[deleted] = 0
            revised[in_stratum & ~deleted] *= nh / (nh - 1)
            replicates.append((stratum, nh, statistic(revised)))
    rows = []
    critical = student_t.ppf(0.975, df)
    for key, estimate in point.items():
        variance_estimate = 0.0
        for stratum in pd.unique(strata):
            values = [values[key] for hh, _, values in replicates if hh == stratum]
            if not values:
                continue
            nh = len(values)
            variance_estimate += (nh - 1) / nh * np.sum((np.asarray(values) - np.mean(values)) ** 2)
        se = np.sqrt(variance_estimate)
        rows.append({"measure": key, "estimate": estimate, "se": se,
                     "ci_lo": estimate - critical * se, "ci_hi": estimate + critical * se,
                     "design_df": df})
    return rows


def run(years):
    frames = [prepare(year) for year in years]
    estimate_rows, order_rows = [], []
    for label, data, divisor in ([(str(year), frame, 1) for year, frame in zip(years, frames)]
                                 + [("pooled", pd.concat(frames, ignore_index=True), len(years))]):
        data["analysis_weight"] = data["wt_itvex"] / divisor
        for tier in ("A", "B"):
            result = build(data, tier)
            estimate_rows.extend(estimates(data, result, label, tier))
            if tier == "B":
                for row in order_comparison(data, result):
                    order_rows.append({"year": label, **row})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(estimate_rows).to_csv(OUTPUT_DIR / "weighted_feasibility_estimates.csv", index=False)
    pd.DataFrame(order_rows).to_csv(OUTPUT_DIR / "weighted_screening_order.csv", index=False)
    print(pd.DataFrame(estimate_rows).query("year == 'pooled'").to_string(index=False))
    print("\nPooled order comparison:")
    print(pd.DataFrame(order_rows).query("year == 'pooled'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2017, 2018, 2019])
    arguments = parser.parse_args()
    run(arguments.years)
