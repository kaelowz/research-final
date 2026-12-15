
# Research Reproducibility Guide

## Project

Pre-bedtime Device Use, Stress and Sleep Quality
Among University Students: A Secondary Analysis

Authors: Zhanel Serikova and Eldos Karabai

Narxoz University

## 1. System Requirements

- Python 3.12 or newer
- Windows, Linux or macOS
- Internet connection for dependency installation
- No GPU required

## 2. Windows Execution

Run the following file:

    run_all.bat

The script creates a virtual environment, installs
dependencies, reproduces the statistical analysis,
generates figures and verifies the paper results.

The Windows launcher requires Python 3.12
and the Python launcher (py).

## 3. Linux and macOS Execution

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    make all
    make test

## 4. Dataset

The study uses a public cross-sectional dataset
containing 300 university students and 31 variables.

Dataset DOI:
https://doi.org/10.17632/srd3wmjd4r.1

License: CC BY 4.0

## 5. Expected Results

- Total sample: 300 students
- Device users: 277
- Non-users: 23
- RQ1 odds ratio: approximately 1.04
- RQ1 p-value: 1.000
- RQ3 stress odds ratio: approximately 0.76
- RQ3 stress p-value: approximately 0.001

Cross-validated log loss:

| Model | Log Loss |
|-------|----------|
| Intercept-only | 0.691 |
| Device-only | 0.696 |
| Stress-only | 0.678 |
| Full model | 0.696 |

## 6. Verification

Expected numerical verification:

    34/34 numeric checks passed

Expected regression test result:

    Ran 5 tests
    OK

## 7. Generated Artifacts

- data/processed/ - statistical results
- reports/figures/ - research figures
- reports/slides/ - presentation figures
- logs/ - execution logs from Make or CI
- paper/paper.pdf - final IEEE manuscript

## 8. Automated Verification

The GitHub Actions workflow reproduces the
analysis and checks the numerical results.

Generated results, figures and logs are uploaded
as workflow artifacts.

## 9. Reproducibility Notes

Random seed: 42.

Exact dependency versions are specified in
requirements.txt.

No pretrained model weights are required because
the study uses classical statistical models.

Small numerical differences may occur across
software versions and operating systems.

## 10. Research Limitations

- Cross-sectional observational data
- Self-reported measurements
- Imbalanced device-use groups
- Limited statistical power for RQ1
- No causal conclusions
- Exploratory statistical analysis
