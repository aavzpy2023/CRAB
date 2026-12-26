# CRAB: Coding RNA Analysis Benchmark

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![XGBoost](https://img.shields.io/badge/XGBoost-EB6B34?style=for-the-badge&logo=xgboost&logoColor=white)
![React 19](https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

**CRAB** is an institutional bioinformatic platform designed for high-throughput coding potential classification of transcriptomic sequences (`coding_protein` vs. `ncRNA`) using native XGBoost architectures, 64-dimensional codon relative frequency matrices, and calibrated decision thresholds.

## 📸 Platform Showcase

### (A) Dataset Submission & Model Selection
![CRAB Input Interface](crab.png)
*Figure 1: Drag-and-drop FASTA upload interface with dynamic ML model selection and instant validation.*

### (B) Interactive Results & Partitioned Export
![CRAB Results Dashboard](crab_results.png)
*Figure 2: Real-time classification table displaying coding potential, probabilities, search filters, and one-click ZIP download.*

## 🏗️ Technical Architecture

- **Backend:** FastAPI 0.110+, Python 3.11+, Uvicorn (Asynchronous ASGI).
- **ML Engine:** Native XGBoost (v2.0+) on P(ncRNA). There is no global cutoff: every model file
  ships a `<model>.json` sidecar declaring its own, and a model without one is refused rather than
  scored with somebody else's. The served `Bacteria.pkl` declares **0.488867**, fitted on
  out-of-fold predictions of the full training set.
- **Feature Engineering:** 64-dimensional non-overlapping codon matrix.
- **Parsing:** Biopython stream-based FASTA processing (`Bio.SeqIO`).
- **Frontend:** React 19 + Vite SPA (Headless hooks, JSZip, zero-I/O).

## 📂 Project Structure

```text
.
├── backend/                 # Python FastAPI Microservice
│   ├── app/
│   │   ├── models/          # Serialized Models (.pkl / .joblib)
│   │   ├── schemas/         # Primitive-bound Pydantic DTOs
│   │   ├── training/        # Model comparison (XGBoost / RF / SVM), see its README
│   │   └── utils/           # Codon Feature Extraction & Stream Parsers
│   └── tests/               # Military-Grade Pytest Suite (Hexagonal Mocks)
├── frontend/                # React 19 + Vite Single Page Application
│   └── src/
│       ├── components/      # Pure UI Views (Cards, Tables, Navbar)
│       ├── hooks/           # Headless State Hooks (Upload, Table, Export)
│       └── pages/           # Decoupled Routing Views (Home, Results)
├── standalone/              # Offline CLI + the builder of frontend/public/standalone.zip
└── nginx/                   # Reverse Proxy Configuration (Port 80)
```

## 🚀 Quick Start

### Docker Compose (Production)

```bash
make up-prod
```

Builds static assets (`npm ci && npm run build`) and serves them via Nginx,
with the backend running without `--reload`. No source bind-mounts.

### Docker Compose (Local Development)

```bash
make up
```

Runs the Vite dev server and Uvicorn with `--reload`, with source mounted
as volumes for hot-reload.

### Local Development Setup

#### Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[all]"   # the quotes matter: zsh and bash expand [all] as a glob without them
uvicorn app.main:app --reload --port 8000
```

`[all]` pulls the optional groups too: `interpret` (SHAP and matplotlib, for the figures of steps 10
and 11) and `dev` (pytest, ruff, mypy). `pip install -e .` alone installs only what serving the
model needs.

#### Reproducing the paper's numbers

The dependencies above carry lower bounds, so a fresh install takes current versions of
scikit-learn and xgboost and may report metrics that differ in the last decimals. To fit the models
with the versions the manuscript's numbers were produced with, install against the pinned set and,
for the comparison with CPAT, an R interpreter:

```bash
conda create -y -n crabenv -c conda-forge --override-channels python=3.11 r-base=4.6.2 pip
conda run -n crabenv pip install -c backend/constraints-paper.txt -e "backend[all]" "CPAT==3.0.5" six
```

`backend/constraints-paper.txt` says which versions and why; `backend/requirements-lock.txt` is the
full list of what that produced, down to the transitive dependencies. CPC2 is not on PyPI: unpack its
own release and compile the libsvm it brings (Linux or macOS, with `make` and a C++ compiler):

```bash
mkdir -p ~/crab-tools && cd ~/crab-tools
curl -L https://github.com/gao-lab/CPC2_standalone/archive/refs/tags/v1.0.1.tar.gz | tar xz
cd CPC2_standalone-1.0.1/libs/libsvm && tar xzf libsvm-3.18.tar.gz
cd libsvm-3.18 && make clean && make
```

Popcorn, which step 31 compares against, is a checkout rather than a package and ships its own
model; it is optional and nothing else needs it:

```bash
mkdir -p ~/crab-tools && cd ~/crab-tools
git clone https://github.com/btjaden/Popcorn.git
```

All three are then found without further settings. From `backend/`, this says whether anything is
missing for the whole protocol, and starts nothing:

```bash
conda run -n crabenv python -m app.training.s00_run_all --dry-run
```

**Reproducing everything takes three commands, in this order.** There is no single one, and the
reason is given under each: they need different inputs and different tools, so a machine that cannot
run one can still run the others.

```bash
# 1. The model, and most of the hours: exclusions, balanced sample, hyper-parameter search, the
#    three-way comparison, the full-data fit, every figure, the external and Rfam validations
#    (step 12 scores CPAT and CPC2 here), the inventory. Step 6 alone takes most of the time.
conda run -n crabenv python -m app.training.s00_run_all

# 2. The manuscript's own tables, read off the run the first command produced. Minutes.
conda run -n crabenv python -m app.training.s00_run_all --paper --run app/training/runs/<launch>

# 3. The comparison against Popcorn, on the sequences step 12 wrote. Minutes with enough cores.
conda run -n crabenv python -m app.training.s31_popcorn_comparison \
    --run app/training/runs/<launch>/full --jobs 48
```

Add `--dry-run` to either of the first two to see the steps and what this machine is missing before
anything starts; `--run` defaults to the newest finished run.

**Why the second is separate.** It needs two human FASTA files from Ensembl that training never asks
for, and it measures models rather than producing the released one. It is what makes **Table 2** (the
one-line rule baselines), the **fourth column of Table 1** (the logistic-regression floor), the
**significance test of Section 3.2**, the **per-species dispersion of Section 3.3** and the
**performance by sequence length** (steps 26 to 30).

**Why the third is separate.** Popcorn is a checkout this project does not install, and the second
command has to stay runnable on a machine that holds the run and nothing else. Step 31 scores the
very FASTA step 12 wrote, so the tools are compared on identical sequences, and it splits that file
to use every core, since Popcorn itself scores serially; each sequence is classified independently,
so the number of jobs changes the runtime and no result. It is run **without `-g`**: given a genome
directory Popcorn reads codon usage and hexamer frequencies out of that genome's annotation, which
CRAB is never given. The record written beside its table keeps that, and two limits the numbers have
to be read with: Popcorn's noncoding training class excludes housekeeping RNAs, which are most of
this collection, and its training genera are not published, so nothing here shows that these species
are unseen for it.

Step 29, the per-species one, reads two columns of the complete training table. A machine that only
checks the paper's numbers need not hold those 5 GB: the columns alone are enough, and the step
refuses a table whose order is not the one the model was trained on.

```bash
ssh <host> 'cut -d, -f66,67 .../table_full.csv | gzip -1' > backend/app/training/datasets/table_full_labels.csv.gz
```

To read that dispersion by phylum it also needs the lineage of the 35 external species, which
`s29_1_external_taxonomy` resolves from Ensembl's species table plus NCBI Taxonomy — from a local
`rankedlineage.dmp` with `--taxdump`, or with `--online` in one request that carries nothing but the
taxon ids. Without that table the step still reports both partitions and says the phylum is missing.

Step 30 measures the length of every record, which the table does not carry, by reading the two
FASTA files once; it caches the result as `table_full_lengths.csv.gz` and checks it row for row
against the table before attributing any length to a probability. That cache also carries the two
columns step 29 needs, so one file serves both.

The run of record behind the published numbers is `20261225_0253`; its inputs are archived at
Zenodo and its configuration, per-fold outputs and figures are in the repository.

#### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### Standalone CLI (Offline Execution)

For high-performance computing (HPC) environments or offline processing, 
use the standalone Python CLI provided in the `standalone.zip` bundle 
(available via the web platform's Downloads section).

```bash
unzip standalone.zip -d crab_cli
cd crab_cli/standalone
pip install -r requirements.txt

python crab_standalone.py -p sequences.fasta -o ./output/ -m Bacteria.pkl
```

The bundle is built from this repository by [`standalone/build_zip.py`](standalone/build_zip.py),
so it ships the same model and the same `Bacteria.json` cutoff the web platform serves.
Rebuild it after touching either.

## 🧪 Model Training

The XGBoost / Random Forest / SVM comparison lives in [`backend/app/training/`](backend/app/training/README.md) (pipeline diagram, steps and how to run it). It is numbered so it reads in order; the main steps are:

1. **Build the dataset.** ncRNA and coding sequences from Ensembl Bacteria, and declare what must not train: the species and strains that reappear in the external validation set are excluded before anything is fitted.
2. **Search hyper-parameters** on a balanced 1:1 sample.
3. **Compare the three algorithms** under one protocol, with cross-validation grouped by species so no species sits on both sides of a split. **The winner is named by the training CV F1 alone**, so the test side never chooses the algorithm.
4. **Fit the winner on all the data** and derive its decision cutoff from out-of-fold predictions, which is what the model's `<model>.json` then declares.
5. **Validate it away from home**: the external species set, the Rfam benchmark, transfer to *Homo sapiens*, and a head-to-head against CPAT and CPC2 on exactly the same sequences.
6. **Interpret and draw.** SHAP over the selected model, and the manuscript's figures from what that step already computed.

Every step runs as `python -m app.training.<step>` from `backend/`, writes into its own run folder, and records the files it read with their SHA-256. Steps 5 and 6 need data and external tools that are not in the repository; the training README says which.

Run the test suite with `make audit` (it runs pytest from `backend/`, which is where the training tests expect to start).

## 🛡️ API Endpoints

* `GET  /api/v1/models`: Scans and lists available ML models from directory.
* `POST /api/inference`: Multipart file upload with direct batch XGBoost inference.
* `POST /api/v1/fasta/upload`: FASTA syntax check and stream DTO parsing.
* `POST /api/v1/fasta/predict`: DTO-based batch inference pipeline.
* `GET /api/v1/fasta/sample`: Benchmark sample FASTA sequences.
```
