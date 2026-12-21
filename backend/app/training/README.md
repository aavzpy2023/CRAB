# Model training and comparison

Trains and compares XGBoost, Random Forest and SVM (RBF) to separate bacterial coding sequences (class 0) from ncRNA (class 1), using the same 64 codon-frequency features as the API.

## Pipeline

```mermaid
flowchart TD
    A["Input<br/>table CSV and/or FASTA<br/>(coding_protein, ncRNA)"] --> B{"Table exists and<br/>matches the FASTA hashes?"}
    B -- yes --> D
    B -- no --> C["Build table<br/>64 codon frequencies + label + species<br/>(optional --neg-ratio: stream-sample the CDS)"]
    C --> D["Data report<br/>sequences per species and class,<br/>single-class species (nothing is filtered)"]
    D --> E["Split 80/20<br/>stratified by class,<br/>grouped by species"]
    E --> TEST[("Test set<br/>untouched until step 6")]
    E --> TRAIN["Train 80%"]

    TRAIN --> F["Hyper-parameters, per model<br/>grid search, 5-fold CV, score = F1"]
    F --> G{"Best value on a grid edge<br/>and CV F1 below --min-f1?"}
    G -- yes --> H["Widen the grid once<br/>(same rule for every model)"]
    H --> F
    G -- no --> I["Cut-off, per model<br/>out-of-fold predictions on train<br/>F1-max (main) and Youden"]
    CB["--class-balance auto/tune<br/>weights the minority class<br/>(imbalanced runs only)"] -.-> F
    I --> J["Final fit on the whole train"]
    J --> K["Single evaluation on test"]
    TEST --> K

    K --> L["Metrics: precision, recall, F1<br/>(+ MCC, ROC-AUC, PR-AUC)<br/>at the OOF cut-off and at the default cut-off"]
    K --> M["Per-species metrics<br/>(precision/F1 only for species with<br/>enough sequences of both classes)"]
    L --> N[("Outputs<br/>results.csv, run_config.json,<br/>models/, cv_results_*.csv, per_species_*.csv")]
    M --> N
```

## Steps

1. **Input.** A table, FASTA files, or both. With both, the cached table is reused only if the FASTA hashes stored next to it match; otherwise it is rebuilt.
2. **Table.** One row per sequence: 64 codon frequencies (`AAA…TTT`), `label` (0 coding, 1 ncRNA) and `group` (species, from the Ensembl header). Sequences shorter than 3 nt are dropped, and so are those with characters outside `ACGTUN` (Ensembl CDS carry IUPAC ambiguity codes). Training counts the rejects instead of dying on them, and the tally per class goes to the console, to `<table>.meta.json` and to `run_config.json` (`parse_stats`), so the exclusion can be reported. `extract_3mers` divides by every triplet but only counts the 64 it knows, so admitting ambiguity codes would dilute all the frequencies. `--neg-ratio R` keeps `R` random CDS per ncRNA, read in one streaming pass.
3. **Data report.** Sequences per species and class, species with a single class, share of the largest species. Describes the data only.
4. **Split.** 80/20 (`--test-size`), stratified by class (`--stratify`, on by default) and grouped by species, so no species is on both sides. The test set is used once, at step 8.
5. **Hyper-parameters.** Grid search with 5-fold CV on the train set (same stratification and grouping), scored by F1. Grids: XGBoost 72 combinations, Random Forest 36, SVM 12 (with standardisation). The full grid is always searched. If the best value is on a numeric grid edge and its CV F1 is below `--min-f1` (0.95), the grid is widened once, the same for every model. For an imbalanced run, `--class-balance auto|tune` weights the minority class (`scale_pos_weight` for XGBoost, `class_weight` for RF/SVM); `tune` adds it to the grid and so doubles it. Off by default, since the balanced experiment does not need it.
6. **Cut-off.** With the chosen parameters, a separate CV gives out-of-fold predictions on the train set. The cut-off that maximises F1 is the main one; the Youden cut-off (the authors' criterion) is reported next to it. The SVM uses its margin.
7. **Final fit.** Each model is refitted on the whole train set.
8. **Evaluation.** One pass on the test set: precision, recall and F1 at the OOF cut-off and at the default cut-off (0.5; 0 for the SVM margin), plus MCC, ROC-AUC and PR-AUC.
9. **Per species.** On the test set, recall of each class per species; precision and F1 only for species with at least `--min-species-n` sequences of each class.
10. **Outputs.** `results.csv`, `best_params.json`, `run_config.json`, `species_counts.csv`, `per_species_<model>.csv`, `cv_results_<model>.csv` and `models/` (`<model>.joblib`, plus `xgboost_booster.pkl` in the format of `Bacteria.pkl`). Each model is written as soon as it finishes.

## Running it

From `backend/`, with `numpy pandas scikit-learn joblib xgboost biopython pydantic` installed and the FASTA files in `app/training/datasets/` (`cRNA.fasta`, `ncRNA.fasta`, and `cRNA_full.fasta` for the imbalanced experiment):

```bash
bash app/training/run_interactive.sh            # asks for every parameter, starts a detached tmux session
bash app/training/run_experiment.sh balanced    # non-interactive: balanced | full | both
python -m app.training.cli estimate --table app/training/datasets/table.csv \
    --coding_protein app/training/datasets/cRNA_full.fasta --ncRNA app/training/datasets/ncRNA.fasta
python -m app.training.cli compare --help       # every option
```

`estimate` counts the records and extrapolates the fit time from small measured fits. It is a rough range and tends to be low (about 2x on a medium run).
