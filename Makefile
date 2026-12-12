.PHONY: all convert process baselines robustness figures check paper test clean
PY ?= python3

# One command reproduces every number, table and figure used in the paper.
all: convert process baselines robustness figures check

convert:      ## CSV -> JSON Lines (lossless)
	$(PY) -m src.convert_raw

process:      ## validation, descriptives, RQ1-RQ3 tests
	@mkdir -p logs
	$(PY) -m src.process_data | tee logs/process_data.log

baselines:    ## baseline comparison (CV, LR tests)
	@mkdir -p logs
	$(PY) -m src.baselines | tee logs/baselines.log

robustness:   ## ordinal-outcome refit and detectable-effect calculation
	@mkdir -p logs
	$(PY) -m src.robustness | tee logs/robustness.log

figures:      ## vector PDF + 300 DPI PNG; copies the PDFs used by the paper
	$(PY) -m src.visualize
	@mkdir -p paper/figures && cp reports/figures/*.pdf paper/figures/

check:        ## numbers printed in paper/paper.tex == freshly computed values
	$(PY) -m src.check_numbers

paper:        ## optional, needs a LaTeX distribution (pdflatex + bibtex)
	cd paper && pdflatex -interaction=nonstopmode paper.tex && bibtex paper && pdflatex -interaction=nonstopmode paper.tex && pdflatex -interaction=nonstopmode paper.tex

test:
	$(PY) -m unittest discover -s tests -v

clean:
	rm -rf reports/figures/* data/processed/*.csv data/raw/test_run.jsonl logs/* __pycache__ src/__pycache__
