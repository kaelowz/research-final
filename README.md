# Pre-bedtime Device Use, Stress and Sleep Quality Among University Students

Reproducible code for the paper **"Pre-bedtime Device Use, Stress and Sleep Quality Among University
Students: A Secondary Analysis"** (Zhanel Serikova, Eldos Karabai; Narxoz University, Research Methods,
final exam). Earlier stage: <https://github.com/kaelowz/task3-research-methods>.

The study is a secondary analysis of an open cross-sectional dataset (Nawaz, 2026; 300 students, CC BY 4.0).
Three questions are answered with group comparisons, an ordered logit, a binary logit, and an explicit
**baseline comparison** (intercept-only vs. device-only vs. stress-only vs. full model, cross-validated).

## Results at a glance

| Question | Result (95% CI) | File |
|---|---|---|
| RQ1: good sleep, users (n = 277) vs. non-users (n = 23) | 53% vs. 52%, OR 1.04 (0.44-2.43), p = 1.000 | `data/processed/tests_summary.csv` |
| RQ2: difficulty falling asleep (ordered logit) | device OR 0.83 (0.39-1.75), stress OR 0.92 (0.79-1.06), caffeine OR 0.87 (0.53-1.41) | `data/processed/tests_summary.csv` |
| RQ3: good sleep, adjusted | stress OR 0.76 per point (0.64-0.90), p = 0.001; device OR 0.94 (0.39-2.29) | `data/processed/tests_summary.csv` |
| Baseline comparison (20x5-fold CV) | log loss: baseline 0.691, device-only 0.696, stress-only 0.678, full 0.696 | `data/processed/baseline_comparison.csv` |
| Robustness | ordinal 3-level outcome gives the same conclusions; smallest detectable RQ1 difference about 29 percentage points | `data/processed/robustness_ordinal_quality.csv`, `rq1_detectable_effect.csv` |

## Quick start (about one minute, CPU only)

Requires Python 3.12 or newer (tested with 3.13).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all        # convert -> process -> baselines -> robustness -> figures -> check
```

`make all` writes every table to `data/processed/`, every figure to `reports/figures/` (vector PDF and 300 DPI PNG),
and the raw console output to `logs/`. The last step, `make check`, compares **34 numbers printed in
`paper/paper.tex`** with the freshly computed values and fails if any differs.
`make test` runs five regression tests on the headline results.

Without `make` (e.g. on Windows), run the steps in this order:

```bash
python -m src.convert_raw
python -m src.process_data
python -m src.baselines
python -m src.robustness
python -m src.visualize
python -m src.check_numbers
```

To rebuild the PDF (needs `pdflatex` and `bibtex`): `make paper`. A compiled copy is `paper/paper.pdf`.

## Repository structure

```
data/raw/Data_cleaned.csv        original dataset (unchanged), DATA_SOURCE.md
data/processed/                  all result tables used in the paper (CSV)
reports/figures/                 fig1-fig4 as .pdf (vector) and .png (300 DPI)
logs/                            raw output of every run (process, baselines, robustness)
src/convert_raw.py               CSV -> JSON Lines (lossless)
src/process_data.py              validation cascade, descriptives, RQ1-RQ3 tests
src/baselines.py                 nested-model baseline comparison, cross-validation, LR tests
src/robustness.py                ordinal-outcome refit, minimum detectable effect
src/visualize.py                 figures
src/check_numbers.py             paper numbers vs. computed numbers
tests/                           regression tests
paper/                           LaTeX source (IEEEtran), references.bib, compiled paper.pdf
```

## Paper tables and figures -> files

| In the paper | Produced by | Stored in |
|---|---|---|
| Table I (device use) | `process_data.share_by_device` | `data/processed/device_use_shares.csv` |
| Table II (adjusted logistic model) | `process_data.rq3` | `data/processed/tests_summary.csv` (rows RQ3) |
| Table III (baseline comparison) | `baselines.compare_rq3` | `data/processed/baseline_comparison.csv` |
| Fig. 2 (device use vs. sleep) | `visualize.fig_device_vs_quality` | `reports/figures/fig3_device_use_vs_sleep_quality.*` |
| Fig. 3 (stress by sleep quality) | `visualize.fig_distribution_boxplot` | `reports/figures/fig2_distribution_boxplot.*` |
| Fig. 4 (odds-ratio forest plot) | `visualize.fig_forest` | `reports/figures/fig4_odds_ratios_forest.*` |

(The `fig1`-`fig4` file names follow the Task 3 numbering; the numbers in the paper follow the order of appearance, and Fig. 1 of the paper is the TikZ workflow diagram. `fig1_latency_vs_load` is produced but not used in the 4-page paper.)

## Reproducibility notes

* **Determinism.** Every stochastic step (bootstrap, cross-validation splits) uses seed 42. Re-running gives identical tables
  except for differences in the 6th decimal place caused by the optimiser (`tests_summary.csv`).
* **Versions.** Exact package versions are pinned in `requirements.txt`.
* **Weights and logs.** No pretrained weights exist: all models are classical regressions fitted in a few seconds.
  The `logs/` folder holds the raw run output and `data/processed/` the metric tables that the paper reports.
* **Data.** The raw file is the unchanged public dataset (CC BY 4.0, no identifiers). `make convert` creates a JSON Lines copy
  that is not committed.

## Limitations

Cross-sectional, self-reported, coarse measures (3-level sleep quality, yes/no device use); only 23 students without device use
(minimum detectable difference about 29 percentage points), so the device-use result must not be read as "no effect";
exploratory analysis without multiplicity correction. See Section V of the paper.

## Licence and citation

Code: MIT (see `LICENSE`). Data: Nawaz (2026), CC BY 4.0. If you use this repository, please cite the paper above and the dataset
(<https://doi.org/10.17632/srd3wmjd4r.1>).

## Automated Reproducibility

### Windows Quick Start

Run `run_all.bat` to install dependencies,
execute the analysis, generate research figures,
verify paper results and run regression tests.

### Continuous Integration

The GitHub Actions workflow automatically checks
research reproducibility after repository updates.

### Reproducibility Documentation

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
for system requirements, execution instructions
and expected numerical results.
