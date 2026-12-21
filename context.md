# RNA Mining Global Architecture Context

## Static Assets & UI Downloads
- **Isolation Rule**: UI download components (e.g., `Download.jsx`) MUST remain "Dumb Views".
- **Zero-State**: They are isolated pure links pointing strictly to static assets in `frontend/public/` (like `/standalone.zip` and `/samples.zip`). 
- **Probability Ordering Contract**: All inference predictions displayed in the results table and generated in export files (FASTA/CSV for Full, Coding, and Non-Coding) MUST be strictly sorted descending by probability.
- **Generation Constraint**: These zip bundles are generated offline by Python dev scripts (e.g., `_scripts/dev/build_samples_zip.py`), ensuring no backend state or dynamic DTO processing is involved when users request files.

## Deployment
- **Dev vs Prod Split**: `docker-compose.yml` (root) is DEV ONLY — bind-mounts source, runs Vite dev server and Uvicorn `--reload`, uses `npm install`. Production uses a separate stack that builds static assets with `npm ci` and runs without source mounts or `--reload`.
- Files: `docker-compose.prod.yml`, `frontend/Dockerfile.prod`, `backend/Dockerfile.prod`, `nginx/nginx.prod.conf`, `Makefile` (`up-prod`/`down-prod`/`build-prod`/`logs-prod` targets).

## Backend Core Rules & Resilience
- **FASTA Validation Protocol**: The core FASTA parser explicitly supports standard IUPAC ambiguity codes (e.g., `N`) and auto-sanitizes multi-line and whitespace formatting. 
- **API Boundary Marshalling**: All validation failures occurring at the Core Pydantic DTO layer (`ValidationError`) MUST be trapped by the API boundary endpoints (e.g., `upload`, `inference`) and returned as `400 Bad Request` to prevent bubbling up as `500 Internal Server Error`.

## ML Model Contract
- **Inverted Classes**: The XGBoost model (`Bacteria.pkl`) outputs **P(ncRNA)** (0 = coding_protein, 1 = ncRNA). The API/CSV/UI expose the raw value as `probabilidad_ncRNA` (no `1 - P` conversion). A sequence is `ncRNA` when P(ncRNA) > `NCRNA_THRESHOLD` (0.546569037437439, from the model author's `predictor_CRAB2_2.py`). The backend and `standalone.zip` MUST apply the same rule.
- **Reference**: `_model_update261030/` holds the author's reference script, model and sample predictions used to validate parity.
- Files: `backend/main.py` (`NCRNA_THRESHOLD`), `backend/app/models/Bacteria.pkl`, `frontend/public/standalone.zip`, `_model_update261030/predictor_CRAB2_2.py`, `backend/tests/test_inference.py`, `backend/tests/test_standalone.py`

## Model Training & Comparison
- **Scope**: `backend/app/training/` trains and compares XGBoost, Random Forest and SVM on the same 64 codon-frequency features the API uses (`extract_3mers`). Importable by the app (future "upload and retrain"); CLI: `python -m app.training.cli build-table|compare` from `backend/`.
- **Table contract**: `seq_id`, 64 columns `AAA..TTT`, `label` (0 = coding_protein, 1 = ncRNA), optional `group` (species). Any new data source only has to produce this table; `dataset.build_table` does it from one FASTA per class.
- **Protocol**: one stratified (group-disjoint when `group` exists) hold-out split; each model is tuned with CV on the train split only, refit with its best params, and scored once on the test split. The test split is never used for tuning (guarded by a test).
- **Output**: `results.csv`, `best_params.json`, `run_config.json` (seed, versions), per-model `cv_results_*.csv`, joblib models, and `xgboost_booster.pkl` in the same Booster format as `Bacteria.pkl` (API-compatible).
- **Tuning & threshold**: hyper-parameters are chosen by CV F1 on train only (`--scoring f1`). If the best value sits on a numeric grid edge and CV F1 < `--min-f1` (0.95), the grid is widened once for every model; at or above it the grid is left alone. The decision threshold is the F1-maximising cutoff on out-of-fold train predictions (`tuning.oof_threshold`; SVM uses the margin), applied once to the test set. The Youden cutoff (sens+spec-1, the criterion the authors report) is computed from the same OOF scores and reported as `threshold_youden` and `*_youden` metrics. Results also carry precision/recall/F1 at the default cutoff (`*_default`) and ROC/PR-AUC. The authors' `Bacteria.pkl` is scored on the same test at 0.546569 as the `authors_baseline` row (`--baseline`/`--no-baseline`; probably trained on these data, a reference only). `--stratify/--no-stratify` (default on) applies to the split and every CV. `compare` takes `--table` and/or `--coding_protein` + `--ncRNA`: a table is loaded if it exists (and its `.meta.json` FASTA hashes match), else built from the FASTA and saved (`dataset.prepare_table`, also usable with uploaded bytes by the web). Nothing is filtered by species size: `species_counts.csv`, `per_species_<model>.csv` (precision/F1 only for species with >= `--min-species-n` sequences of each class) and `run_config.json` (`species_summary`, `cv_fold_class_counts`) describe the data; a CV fold with one class logs a warning.
- **Running it**: put `cRNA.fasta`, `ncRNA.fasta` (and `cRNA_full.fasta` for the imbalanced experiment) in `backend/app/training/datasets/` (git-ignored), then from `backend/` run `bash app/training/run_experiment.sh [balanced|full|both]`; it starts a detached tmux session and writes `datasets/runs/<name>.txt` and `datasets/runs/<name>/`. The full set runs XGBoost and Random Forest only; class weights are not applied yet.
- Files: `backend/app/training/run_experiment.sh`, `backend/app/training/dataset.py`, `models.py`, `tuning.py`, `evaluation.py`, `pipeline.py`, `cli.py`, `backend/tests/test_training_dataset.py`, `backend/tests/test_training_models_tuning.py`, `backend/tests/test_training_pipeline.py`, `backend/tests/training_helpers.py`
