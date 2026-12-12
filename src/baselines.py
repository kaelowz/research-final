"""Explicit baseline comparison (Task 4 reviewer request).

RQ3 (good sleep quality, binary): four nested logistic models are compared on
out-of-fold predictive accuracy (repeated stratified 5-fold CV) and by likelihood-ratio tests.
    M0 intercept only (prevalence baseline)
    M1 device use only
    M2 stress only
    M3 full model (the RQ3 model of process_data.rq3)
RQ2 (difficulty falling asleep, ordinal): LR test of the ordered-logit model
against the thresholds-only baseline.

Output: data/processed/baseline_comparison.csv  and  data/processed/rq2_lr_test.csv
All stochastic steps use SEED = 42.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src import process_data as pdta

SEED = 42
N_REPEATS = 20
N_FOLDS = 5
N_BOOT = 2000

FULL = ["ge7h", "late_bed", "device", "stress", "caffeine", "male", "age"]
MODELS = {
    "M0 intercept only (baseline)": [],
    "M1 device use only": ["device"],
    "M2 stress only": ["stress"],
    "M3 full model": FULL,
}


def _fit(X: pd.DataFrame, y: np.ndarray):
    return sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=200)


def _design(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return d[cols].astype(float) if cols else pd.DataFrame(index=d.index)


def _proba(res, X: pd.DataFrame) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    if X.shape[1] == 0:
        Xc = pd.DataFrame({"const": np.ones(len(X))}, index=X.index)
    return np.asarray(res.predict(Xc))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    r = stats.rankdata(p)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _logloss(y, p, eps=1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def stratified_folds(y: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    fold = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def cv_predictions(d: pd.DataFrame, cols: list[str], seed: int = SEED) -> np.ndarray:
    """Out-of-fold probabilities, shape (N_REPEATS, n)."""
    y = d.good_sleep.to_numpy()
    X = _design(d, cols)
    rng = np.random.default_rng(seed)
    out = np.zeros((N_REPEATS, len(d)))
    for r in range(N_REPEATS):
        fold = stratified_folds(y, N_FOLDS, rng)
        for f in range(N_FOLDS):
            tr, te = fold != f, fold == f
            res = _fit(X[tr], y[tr])
            out[r, te] = _proba(res, X[te])
    return out


def compare_rq3(d: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    y = d.good_sleep.to_numpy()
    n = len(y)
    preds = {name: cv_predictions(d, cols, seed) for name, cols in MODELS.items()}
    base_name = next(iter(MODELS))
    base_mean = preds[base_name].mean(axis=0)            # per-observation OOF probability, averaged over repeats
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    ll0 = _logloss(y, base_mean)
    null_fit = _fit(_design(d, []), y)
    rows = []
    for name, cols in MODELS.items():
        P = preds[name]
        ll_rep = np.array([_logloss(y, p).mean() for p in P])
        br_rep = np.array([np.mean((p - y) ** 2) for p in P])
        auc_rep = np.array([_auc(y, p) for p in P]) if cols else np.full(N_REPEATS, 0.5)
        full_fit = _fit(_design(d, cols), y)
        lr = 2 * (full_fit.llf - null_fit.llf)
        df = len(cols)
        p_lr = float(stats.chi2.sf(lr, df)) if df else np.nan
        diff = _logloss(y, P.mean(axis=0)) - ll0          # negative = better than baseline
        boots = diff[boot_idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({
            "model": name, "n_predictors": df,
            "cv_logloss": ll_rep.mean(), "cv_logloss_sd": ll_rep.std(ddof=1),
            "cv_brier": br_rep.mean(), "cv_auc": auc_rep.mean(), "cv_auc_sd": auc_rep.std(ddof=1),
            "delta_logloss_vs_baseline": diff.mean(), "delta_ci_low": lo, "delta_ci_high": hi,
            "aic": full_fit.aic, "lr_chi2_vs_baseline": lr if df else np.nan,
            "lr_p_vs_baseline": p_lr,
        })
    return pd.DataFrame(rows)


def rq2_lr_test(d: pd.DataFrame) -> pd.DataFrame:
    preds = ["device", "stress", "caffeine", "male", "age"]
    y = pd.Series(pd.Categorical(d["Difficulty_falling_asleep"], categories=pdta.DIFF_ORDER, ordered=True))
    m = OrderedModel(y, d[preds].astype(float), distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
    counts = d["difficulty_score"].value_counts()
    ll0 = float(sum(c * np.log(c / len(d)) for c in counts))        # thresholds-only log-likelihood
    lr = 2 * (m.llf - ll0)
    return pd.DataFrame([{"model": "RQ2 ordered logit (5 predictors) vs thresholds only",
                          "llf_full": m.llf, "llf_null": ll0, "lr_chi2": lr, "df": len(preds),
                          "p_value": float(stats.chi2.sf(lr, len(preds)))}])


def run(raw="data/raw/test_run.jsonl", out_dir="data/processed"):
    d, _, _, _ = pdta.run(raw_path=raw)
    cmp_ = compare_rq3(d)
    rq2 = rq2_lr_test(d)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cmp_.round(6).to_csv(Path(out_dir) / "baseline_comparison.csv", index=False)
    rq2.round(6).to_csv(Path(out_dir) / "rq2_lr_test.csv", index=False)
    return cmp_, rq2


if __name__ == "__main__":
    c, r = run()
    pd.set_option("display.width", 220)
    print(c.round(4).to_string(index=False))
    print()
    print(r.round(4).to_string(index=False))
