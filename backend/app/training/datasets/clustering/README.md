# Redundancy reduction: the evidence behind Methods section 2

The two CD-HIT passes that built `ncRNA.fasta` and `cRNA_full.fasta` ran in April 2026, before this
repository existed, on the co-author's own disk. The paper quotes their before-and-after counts, so
the reports that record them are kept here rather than cited from a disk only one machine can mount.
Nothing in this folder is an input to the pipeline: it is the record of how the inputs were made.

## What was run

One script, `provenance/run_cdhit.sh`, 868 lines, every line identical but for the species:

    cd-hit-est -i <species>.fasta -o <species>_cluster90.fasta -c 0.9 -n 8 -T 16 -M 0

**The same file was run in both of her folders** (`clusterncrnas/` for ncRNA, `clustermrnas/` for
coding sequences) and is byte-identical in each, SHA-256 `7e8e9c18…`, so one copy is kept. Its
input and output names are generic, which is how one script serves both classes.

Then the per-species outputs were pooled and clustered once more with the same parameters;
`cdhit_banner.txt` carries that command and the version, **CD-HIT V4.8.1 (+OpenMP)**.

Two parameters of `-c 0.9 -n 8 -T 16 -M 0` matter to the paper and the rest are resources: the 90 %
identity threshold, and the fact that CD-HIT-EST compares **both strands** by default, so
reverse-complementary duplicates were collapsed too — 602 of the ncRNA members matched on the minus
strand.

## What the reports say

`clustering_chain_ncrna.txt` is written by step 9 and is the ncRNA chain, recomputable here:

| | sequences |
|---|---|
| retrieved | 924,966 |
| after the per-species pass | 90,097 |
| less the 12 archaeal species (13,741 retrieved) | −448 |
| entering the pooled pass | **89,649** |
| after the pooled pass | **30,196** |

The report prints the last two as the remainder of one block and the input of the next, so the chain
closes inside it instead of being asserted. 30,196 is `datasets/ncRNA.fasta`, SHA-256 `5b17ea81…`.

**This is also where the archaeal exclusion happened**, and the reports are what place it: the 12
archaeal species were clustered per species and removed before the pooled pass. That is why the
co-author's `fastas_inicial/` holds 856 input FASTA against 868 reports.

Regenerate it from `backend/`:

    python -m app.training.s09_dataset_summary --no-fasta \
        --clstr app/training/datasets/clustering/ncrna/per_species \
        --clstr app/training/datasets/clustering/ncrna/ncrnas_final.fasta.clstr \
        --clstr-genus archaeoglobus --clstr-genus methanosarcina --clstr-genus pyrococcus \
        --out app/training/datasets/clustering/clustering_chain_ncrna.txt

## The coding side

Its reports are 1.6 GB, so they stay on the work PC (SSH `fd-andrey`) under
`/media/ProRNALab/NE/NE1/xgboostbacterias/todos_ncrnas/ncRNA_top3/clustermrnas/detalles/`. Step 9
read them there on 2026-12-24 and `clustering_chain_coding.txt` is its report:

- 857 per-species reports: 28,746,889 retrieved → 6,605,470 representatives.
- Between the two passes, only *Archaeoglobus fulgidus* was removed (2,645 → 2,619 representatives):
  the other 11 archaeal species never had their coding sequences clustered at all.
- `CDS_final.fasta.clstr`, 328 MB, SHA-256 `a8e4fef1be125de1440d4f4cce0103009106c09e3fa7e316342c6509d4423ec4`,
  the pooled pass: 6,602,851 → **4,254,378**, which is `cRNA_full.fasta`.

**That folder holds the pooled report beside the per-species ones**, so `--clstr` on the folder as it
is adds both passes together (35,349,740 sequences). Link the 857 reports into a folder of their own
first, `coding/per_species/`, and then:

    python -m app.training.s09_dataset_summary --no-fasta \
        --clstr app/training/datasets/clustering/coding/per_species \
        --clstr app/training/datasets/clustering/coding/CDS_final.fasta.clstr \
        --clstr-genus archaeoglobus \
        --out app/training/datasets/clustering/clustering_chain_coding.txt

`assemblies_retrieved.txt` counts her 856 input FASTA of bacterial ncRNA (`clusterncrnas/fastas_inicial/`
on the same disk) with step 9's `tally_fasta`, file by file. It is the only record of the 5,644
assemblies: the CD-HIT reports cut every header before the assembly name.

## Files

`MANIFEST.sha256` covers every file here, `per_species/` included, so the git-ignored copy can be
checked after any transfer:

    sha256sum -c MANIFEST.sha256

- `provenance/run_cdhit.sh` — her script, kept so the parameters survive. Never run it: its paths
  are hers, and the clustering is not repeated.
- `cdhit_banner.txt` — the version and the pooled command, transcribed from logs we cannot read.
- `ncrna/ncrnas_final.fasta.clstr` — the pooled ncRNA pass, 4 MB, tracked.
- `ncrna/per_species/` — her 868 per-species ncRNA reports, 44 MB, git-ignored.
- `clustering_chain_ncrna.txt`, `clustering_chain_coding.txt` — step 9's reports, tracked.
- `assemblies_retrieved.txt` — assemblies, strains and species behind the retrieved ncRNA, tracked.
