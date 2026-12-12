"""Robustness / sensitivity analyses (Task 4 paper, Sec. III-F).

1. Ordered logit on the full 3-level sleep quality (Poor < Average < Good): checks that the
   binary 'Good vs. rest' split does not drive the RQ3 conclusions.
2. Precision of the RQ1 contrast: minimum detectable difference in the share of good sleepers
   (23 non-users vs. 277 users; two-sided alpha = 0.05, power = 0.80, normal approximation, Cohen's h).

Output: data/processed/robustness_ordinal_quality.csv, data/processed/rq1_detectable_effect.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.power import NormalIndPower

from src import process_data as pdta

PREDS = ["ge7h", "late_bed", "device", "stress", "caffeine", "male", "age"]
LABELS = {"ge7h": "sleep >= 7 h", "late_bed": "bedtime after 12 AM", "device": "pre-bedtime device use",
          "stress": "stress level (+1 point)", "caffeine": "night-time caffeine", "male": "male vs female",
          "age": "age (+1 year)"}


def ordinal_quality(d: pd.DataFrame) -> pd.DataFrame:
    y = pd.Series(pd.Categorical(d["Sleep_quality"], categories=pdta.QUAL_ORDER, ordered=True))
    m = OrderedModel(y, d[PREDS].astype(float), distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    ci = m.conf_int()
    rows = []
    for p in PREDS:
        rows.append({"term": LABELS[p], "or": float(np.exp(m.params[p])),
                     "ci_low": float(np.exp(ci.loc[p, 0])), "ci_high": float(np.exp(ci.loc[p, 1])),
                     "p_value": float(m.pvalues[p]), "n": int(m.nobs)})
    return pd.DataFrame(rows)


def detectable_effect(d: pd.DataFrame, alpha=0.05, power=0.80) -> pd.DataFrame:
    n0, n1 = int((d.device == 0).sum()), int((d.device == 1).sum())
    p_users = float(d.loc[d.device == 1, "good_sleep"].mean())
    h = NormalIndPower().solve_power(effect_size=None, nobs1=n0, alpha=alpha, power=power,
                                     ratio=n1 / n0, alternative="two-sided")

    def gap(p0):  # Cohen's h = 2*asin(sqrt(p1)) - 2*asin(sqrt(p0))
        return 2 * np.arcsin(np.sqrt(p_users)) - 2 * np.arcsin(np.sqrt(p0)) - h
    p_low = optimize.brentq(gap, 1e-6, p_users)
    p_high = 1 - optimize.brentq(lambda q: 2 * np.arcsin(np.sqrt(1 - q)) - 2 * np.arcsin(np.sqrt(p_users)) - h,
                                 1e-6, 1 - p_users)
    return pd.DataFrame([{"n_nonusers": n0, "n_users": n1, "share_good_users": p_users, "cohens_h": h,
                          "nonuser_share_detectably_lower": p_low,
                          "min_detectable_diff_pp": 100 * (p_users - p_low),
                          "alpha": alpha, "power": power}])


def run(raw="data/raw/test_run.jsonl", out_dir="data/processed"):
    d, _, _, _ = pdta.run(raw_path=raw)
    o, e = ordinal_quality(d), detectable_effect(d)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    o.round(6).to_csv(Path(out_dir) / "robustness_ordinal_quality.csv", index=False)
    e.round(6).to_csv(Path(out_dir) / "rq1_detectable_effect.csv", index=False)
    return o, e


if __name__ == "__main__":
    o, e = run()
    print(o.round(3).to_string(index=False)); print(); print(e.round(3).to_string(index=False))
