#!/usr/bin/env python3
"""KNHANES 2017–2019 feasibility counts for a harmonized measurement-core analysis."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


def prepare(year):
    source = DATA_DIR / str(year) / f"hn{str(year)[2:]}_all.sas7bdat"
    data = pd.read_sas(source, format="sas7bdat").copy()
    required = ["age", "sex", "HE_BMI", "HE_sbp", "HE_dbp", "HE_HbA1c", "HE_crea",
                "DE1_dg", "DE1_31", "DE1_32", "DI3_dg", "DI5_dg", "DI6_dg",
                "DN1_dg", "MH1_yr", "wt_itvex", "kstrata", "psu"]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"{year}: missing variables {missing}")
    data["year"] = year
    female = data["sex"].eq(2)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    creatinine = data["HE_crea"]
    data["egfr"] = (142 * np.minimum(creatinine / kappa, 1) ** alpha
                    * np.maximum(creatinine / kappa, 1) ** -1.2
                    * 0.9938 ** data["age"] * np.where(female, 1.012, 1.0))
    data["ckd"] = data["egfr"] < 60
    # Official guide: DE1_31 insulin; DE1_32 oral glucose-lowering drug.
    data["diabetes"] = (data["DE1_dg"].eq(1) | data["HE_HbA1c"].ge(6.5)
                        | data["DE1_31"].eq(1) | data["DE1_32"].eq(1))
    data["prediabetes"] = ~data["diabetes"] & data["HE_HbA1c"].between(5.7, 6.4)
    data["high_bp"] = data["HE_sbp"].gt(140) | data["HE_dbp"].gt(90)
    data["stroke"] = data["DI3_dg"].eq(1)
    data["mi"] = data["DI5_dg"].eq(1)
    data["angina"] = data["DI6_dg"].eq(1)
    data["ckd_history"] = data["DN1_dg"].eq(1)
    data["domain"] = data["age"].ge(65) & data["HE_BMI"].notna()
    data["core_complete"] = (data[["HE_BMI", "HE_sbp", "HE_dbp", "HE_HbA1c", "HE_crea"]]
                             .notna().all(axis=1) & data["DE1_dg"].isin([0, 1]))
    data["history_complete"] = data[["DI3_dg", "DI5_dg", "DI6_dg"]].isin([0, 1]).all(axis=1)
    return data


def build(data, tier):
    domain = data["domain"] & data["core_complete"]
    if tier == "B":
        domain &= data["history_complete"]
    path_a = data["HE_BMI"].ge(35)
    path_b = data["HE_BMI"].ge(30) & (data["high_bp"] | data["ckd"])
    path_c = data["HE_BMI"].ge(27) & data["prediabetes"]
    if tier == "B":
        path_c |= data["HE_BMI"].ge(27) & (data["mi"] | data["stroke"])
    eligible = domain & ~data["diabetes"] & (path_a | path_b | path_c)
    detectable = data["ckd"].copy()
    if tier == "B":
        detectable |= data["mi"] | data["stroke"]
    added = eligible & ~detectable
    return {
        "domain": domain,
        "eligible": eligible,
        "detectable": eligible & detectable,
        "measurement_added": added,
        "added_bmi35": added & path_a,
        "added_bp": added & ~path_a & path_b & data["high_bp"],
        "added_hba1c": added & ~path_a & ~path_b & path_c & data["prediabetes"],
        "path_a": path_a,
        "path_b": path_b,
        "path_c": path_c,
    }


def order_steps(data, result, order):
    domain = result["domain"]
    eligible = result["eligible"]
    path_a = result["path_a"]
    path_b = result["path_b"]
    bmi = data["HE_BMI"]
    detectable = data["ckd"] | data["mi"] | data["stroke"]
    base = domain & ~data["diabetes"]
    remaining = base & ~detectable & ~path_a
    hba1c_positive = result["path_c"] & data["prediabetes"]
    if order == "BP_then_HbA1c":
        return [
            ("2_blood_pressure", remaining & bmi.ge(30),
             eligible & ~detectable & ~path_a & path_b & data["high_bp"]),
            ("3_hba1c", remaining & ~path_b & bmi.ge(27),
             eligible & ~detectable & ~path_a & ~path_b & hba1c_positive),
        ]
    return [
        ("2_hba1c", remaining & bmi.ge(27),
         eligible & ~detectable & ~path_a & hba1c_positive),
        ("3_blood_pressure", remaining & bmi.ge(30) & ~hba1c_positive,
         eligible & ~detectable & ~path_a & path_b & data["high_bp"] & ~hba1c_positive),
    ]


def run(years):
    frames = [prepare(year) for year in years]
    counts, steps = [], []
    for tier in ("A", "B"):
        for label, data in [(str(year), frame) for year, frame in zip(years, frames)] + [
            ("pooled", pd.concat(frames, ignore_index=True))]:
            result = build(data, tier)
            masks = {
                "age65_measured_bmi": data["domain"],
                "core_complete_domain": result["domain"],
                "bmi27plus": data["domain"] & data["HE_BMI"].ge(27),
                "bmi30plus": data["domain"] & data["HE_BMI"].ge(30),
                "bmi35plus": data["domain"] & data["HE_BMI"].ge(35),
                **{name: result[name] for name in ["eligible", "detectable", "measurement_added",
                                                    "added_bmi35", "added_bp", "added_hba1c"]},
            }
            for measure, mask in masks.items():
                counts.append({"tier": tier, "year": label, "measure": measure, "n": int(mask.sum())})
            if tier == "B":
                for order in ("BP_then_HbA1c", "HbA1c_then_BP"):
                    for step, pool, new in order_steps(data, result, order):
                        steps.append({"year": label, "order": order, "step": step,
                                      "pool_n": int(pool.sum()), "new_n": int(new.sum())})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    count_file = OUTPUT_DIR / "unweighted_feasibility_counts.csv"
    step_file = OUTPUT_DIR / "unweighted_screening_steps.csv"
    pd.DataFrame(counts).to_csv(count_file, index=False)
    pd.DataFrame(steps).to_csv(step_file, index=False)
    print(pd.DataFrame(counts).query("year == 'pooled'").to_string(index=False))
    print("\nScreening steps (pooled, tier B):")
    print(pd.DataFrame(steps).query("year == 'pooled'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2017, 2018, 2019])
    arguments = parser.parse_args()
    run(arguments.years)
