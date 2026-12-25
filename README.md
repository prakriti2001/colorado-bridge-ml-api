# Colorado Bridge Deterioration Prediction

Prakriti Dahal · Regis University Data Science Practicum

## At a glance

I evaluated whether a model could help prioritize bridge inspection reviews under a fixed review budget. I matched **53,524 annual records** into **44,252 year-to-year transitions** and compared logistic regression and random forest with a rating-based benchmark on 2024–2025 outcomes.

| Method | Declines captured in a 20% review queue | Recall |
|---|---:|---:|
| Rating-based benchmark | 189 of 361 | 52.4% |
| Logistic regression | 224 of 361 | 62.0% |
| Random forest | 233 of 361 | 64.5% |

Every method reviewed the same 1,783 records. These results support evaluating the approach on a fresh annual cohort. The report documents calibration drift and weaker performance for bridges starting in Fair condition.

![Declines captured by review capacity](results/figures/capture_by_capacity.png)

The project includes Python training and inference code, the notebook, six annual data snapshots, and a verification script that reloads the logistic model and checks its scores against the saved evaluation output.

## Local model API

The FastAPI endpoint serves the saved logistic model using the original feature transformations. Five automated tests cover saved-score parity, service health, and invalid requests. The Windows benchmark recorded **14.7 ms median** and **22.2 ms p95** across **200 sequential local HTTP requests** after 20 warmups.

See [API setup and tests](BRIDGE_API.md) and [the Windows benchmark](bridge_api/benchmark_windows.json).

## Run the complete project

Use Python 3.12 for the tested environment. All six source CSV files and computed results are included. Clone the repository or extract its ZIP before running commands.

Windows PowerShell, from the extracted project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe src\make_figures.py
.\.venv\Scripts\python.exe src\verify_project.py
```

macOS/Linux, from the extracted project folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_project.py
.venv/bin/python src/make_figures.py
.venv/bin/python src/verify_project.py
```

The main runner also accepts `--data-dir PATH` and `--output-dir PATH`. It works from another directory because defaults resolve against the project folder. Inference, figures, the notebook and verification default to the included results directory; when using a custom results directory, pass `--model-dir` to inference. The verification script checks the included dataset and expected project totals.

To score an annual source file with an already saved model:

```bash
python src/predict.py --input "data/CO25(5).csv" --year 2025 --model logistic --capacity 0.20 --output results/new_candidate_queue.csv
```

Use the relevant virtual-environment Python path in place of `python` if your environment is not activated. Set `--model random_forest` to use the challenger. The supplied 2025 lists are research candidates for 2026 category outcomes, which are unavailable. They are not a validated inspection or deployment schedule.

The notebook `Colorado_Bridge_Analysis.ipynb` opens the saved tables and figures. Its optional RERUN cell executes the complete analysis. Optional notebook interface (not needed for the complete script run):

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Open the notebook using the same environment as the installed project dependencies. Keep the project folder as its working directory. The scripts are sufficient to run the entire analysis without a notebook interface.

## What the project contains

- `data/`: the six original supplied Colorado annual CSV files.
- `run_project.py`: one-command entry point for the complete fixed analysis.
- `src/bridge_analysis.py`: linkage, target definition, temporal fitting, calibration, evaluation, rolling checks, diagnostics, model saving and 2025 candidate queues.
- `src/bridge_features.py`: shared, current-year-only transformations used for training and inference.
- `src/predict.py`: saved-model inference on an annual input file.
- `src/make_figures.py`: four evidence figures from result tables.
- `src/verify_project.py`: source totals, equal queue sizes, metric arithmetic, saved-model reload and candidate-size integration checks.
- `requirements.txt`: exact versions used for the tested run.
- `results/`: all result tables, specifications, audits, models and figures.

## Main evidence

The six files contain 53,524 annual records. Five matched cohorts contain 44,252 transitions and 1,275 category declines. Identifiers are unique within each annual file. The supplied category agrees with the LOWEST_RATING threshold classification in every record.

Training uses 2020–2021 through 2022–2023. Validation and probability calibration use 2023–2024. The reserved chronological evaluation uses 2024–2025. At 20%, each queue reviews 1,783 of 8,913 records: logistic captures 224 of 361 category declines (62.0%), forest captures 233 (64.5%), and the capped rating benchmark captures 189 (52.4%). Logistic beats the rating benchmark at 20% in three of four later-year checks, not every year. At 10%, forest captures 129 versus logistic's 101. The original Week 4 implementation was not supplied; the reconstructed validation counts are distinct from its reported counts.

Both probability scales drift. Final-year calibrated means are 2.15% and 2.19%, versus 4.05% observed. Logistic captures only six of forty declines starting in Fair condition. Its primary queue captures 225 of 725 lowest-rating decreases (31.0%). A separately fitted model for lowest-rating decreases captures 230 (31.7%). These are substantive limitations, rather than unfinished calculations.

## Specification and comparator

Numeric predictors include current lowest/component ratings, age, reconstruction age, log traffic, truck share, structure length, deck area and inspection frequency. Categorical codes include current condition, district, ownership, road function, structure kind/type, waterway evaluation and scour code. Training medians fill numeric missingness; indicators preserve missing-value information; categorical codes use one-hot encoding. N rating codes become missing, not zero. IDs, future fields and targets never enter the predictor matrix. Annual snapshots are assumed available at the decision date, but do not establish real-time availability.

Logistic is L2 with C=1 and balanced classes. Forest uses 300 trees, leaf minimum 20, sqrt feature sampling and balanced_subsample weights. Seed=692. Calibration uses a sigmoid of weighted model logits on the validation year only. Models remain trained on the development cohorts; no refit on the reserved evaluation outcomes occurs.

The operational rating comparator learns decline rates by current lowest-rating group from training data. It sorts tied records by SHA256 ID without outcomes and uses exactly the model's capacity. It is a capped extension of the rating-7 screen, not a claim that all rating-7 records fit in 20%. Among 2,853 final-year rating-7 records, 312 decline. A random 1,783-record subset would average about 195 captures, while the fixed hash list captures 189. The exact gain depends on tie handling. Oldest-first and lowest-condition-first are supplementary illustrative checks; the latter includes already-Poor records and is not the strongest category-decline comparator. Predicting no decline yields 95.95% accuracy and zero decline recall.

## Results directory

- `annual_transitions.csv`: yearly counts for category and rating declines.
- `queue_metrics.csv`: 5%, 10% and 20% comparisons, validation and rolling checks.
- `supplementary_baselines.csv`: oldest-first and lowest-condition-first checks.
- `probability_diagnostics.csv` and `*_calibration_bins.csv`: both models' probability diagnostics.
- `subgroup_diagnostics.csv` and `error_groups.csv`: review outcomes by starting category, rating, district, owner and structure kind, with denominators.
- `numeric_missingness_by_year.csv`: feature missingness over time.
- `logistic_coefficients.csv` and `forest_training_importance.csv`: fitted associations, not causal explanations.
- `analysis_summary.json`, `model_specification.json`, `data_audit.json`: documented settings, results and source audit.
- `final_record_scores.csv`: retrospective logistic predictions for matched 2024 records with 2025 outcomes.
- `*_2025_candidate_queue.csv`: unvalidated forward candidate lists for all 8,990 2025 records; 1,798 selected at 20%.
- `models/`: saved logistic, random forest and separate rating-decline sensitivity models.
- `figures/`: capacity, annual prevalence, calibration and outcome-sensitivity figures.

## Interpretation and unfinished real-world work

The primary outcome measures category worsening. Good begins at rating 7, Fair covers 5–6, and Poor is the lowest category. A 7-to-6 change crosses a category boundary; 8-to-7 does not. Thus prediction is partly about boundaries, rather than all physical deterioration. Nearly half of final-year records retain the same reported inspection date. Maintenance, reporting variation and repeated structures complicate interpretation.

Earlier EDA exposed final-year outcomes; the evaluation is not fully blind. The paired fixed-list bootstrap interval of 11–59 additional captures excludes model-fitting, tie-break and year-to-year uncertainty. No verified capacity, review cost, intervention effect or safety benefit exists. A future pilot must agree on capacity/costs, freeze both lists, monitor Fair-start misses and evaluate a new annual cohort before expansion.

The technical work is complete for the supplied dataset and fixed scope. Operational adoption and future-year validation are separate real-world steps. Resources: supplied annual files and Weeks 1–6 reports; FHWA condition definitions at https://www.fhwa.dot.gov/bridge/britab.cfm.

## Reconciled run

The included results and saved models come from the author’s verified Windows run on October 11, 2026. At 10% logistic captures 101 declines, and at 20% it captures 224. The earlier environment produced 102 and 225 respectively. The cause of this variation has not been established; a fixed seed does not guarantee identical numerical fitting across platforms. The verification script compares saved-model inference with the generated result table rather than a hard-coded capture count. Charts read that table. Rerunning training can produce small differences; reconcile newly generated tables with the documents before submission.
