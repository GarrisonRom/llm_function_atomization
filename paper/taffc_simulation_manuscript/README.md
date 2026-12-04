# TAFFC-style simulation manuscript draft

This folder contains the working IEEEtran journal manuscript for the local synthetic cognitive-affective simulation.

## Files

- `main.tex`: manuscript source.
- `references.bib`: cited appraisal, affective-control, reinforcement-learning, and nonstationary-bandit work.
- `generate_results_tables.py`: reproducibly regenerates manuscript tables from the archived Round 8 CSV files.
- `round8_main_tables.tex`: macro metrics, paired baseline contrasts, calibration rates, and mechanism diagnostics.
- `round8_detail_tables.tex`: complete condition-by-policy outcome and diagnostic matrices, generated as a separate data companion and not included in the manuscript PDF.
- `glossary.md`: standardized terms used in the paper.
- `main.pdf`: compiled draft.

## Experimental scope

The experiment is Round 8 of `simulations/taffc_cognitive_affect_v0_1`. Its primary policy is the threshold-gated action-feedback memory rule with feedback state `P` and smoothed signed discrepancy `Z`.

The manuscript distinguishes implemented policies from cited literature. Implemented comparisons include the same-parameter ungated rule, global and condition-matched fixed-rate controls, the independently tuned fixed rule, tabular Q-softmax, cue-conditioned UCB1, and a Kuremoto-form adaptation. Nonstationary UCB variants are discussed as related work but are not reported as experimental baselines because they were not implemented in this run. The raw `signed` row duplicates the `ungated_same_params` policy and is displayed once.

There are eight procedurally generated simulator conditions, each with 4,096 evaluation episodes of 120 steps. These are not empirical datasets. The historical-proxy outcome mode adds an unverified assumption that operation-level project proxy rates act as pass probabilities conditional on a correct action. All results are conditional on the simulator; there are no human participants, LLM calls, measurements of subjective emotion, or model-activation data.

## Rebuild tables and PDF

Run the table generator from any working directory:

```powershell
python .\generate_results_tables.py
```

The generator reads:

- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/evaluation_metrics.csv`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/evaluation_macro_pairs.csv`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/calibration_rate.csv`

Compile with the fixed local MiKTeX `pdflatex` workflow:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\TilaM\.codex\skills\latex-pdflatex\scripts\compile.ps1" -ProjectDir (Get-Location).Path -MainFile "main.tex"
```

## Primary result

The gated policy's macro simulated pass rate is 64.6291%, versus 64.6807% for its global mean-rate-matched fixed control (paired difference −0.0517 percentage points; 95% interval [−0.0718, −0.0316]). The manuscript contains no appendix. Full condition-level matrices remain in the archived CSV files and in `round8_detail_tables.tex`, which is kept separate from the paper PDF; values displayed in the paper are rounded while source CSVs retain precision.

## Evidence sources

- `simulations/taffc_cognitive_affect_v0_1/ROUND8_MECHANISM_AND_DESIGN.md`
- `simulations/taffc_cognitive_affect_v0_1/ROUND8_RESULTS_20261127.md`
- `simulations/taffc_cognitive_affect_v0_1/LITERATURE_MODELS_20261127.md`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/metadata.json`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/selected_parameters.json`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/evaluation_metrics.csv`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/evaluation_macro_pairs.csv`
- `simulations/taffc_cognitive_affect_v0_1/run_20261127_round8/calibration_rate.csv`
