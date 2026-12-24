"""Step 12 — score the external validation set with CPAT and CPC2, exactly as step 7 scores CRAB.

This is what produces the CPAT and CPC2 columns of the paper's External Validation section. Step 7
scores our own model there; this one scores the two published tools it is compared against, on the
same sequences and through the same metric code (``evaluation.external_metrics``), so that a
difference between the three columns is a difference between the tools and nothing else.

What "the same sequences" means, and why it needs a file of its own: step 7 drops records that carry
an IUPAC ambiguity code or are shorter than three bases, while CPAT and CPC2 would read whatever
FASTA they are handed. So this step first writes ``external_sequences.fasta``, the surviving records
and only those, and every tool reads that one file. The claim that the three were compared on one
set is then a file a reviewer can count, not a sentence to be trusted.

The identifiers in it are generated here. The external FASTA name their species in the file name,
not in the header, and CPAT upper-cases an identifier and cuts it at the first space; keeping a map
from a plain upper-case identifier back to species, class and original header is what survives both
tools intact. ``external_sequences.csv`` is that map.

Neither tool is a Python dependency of this project: both are run as external programs, and the
step says what to install when it cannot find them. CPAT additionally needs R, which is what fits
its logistic model.

The two tools are not symmetric, and the section says so. CPAT is trainable, so it is retrained here
on the same balanced collections CRAB used — the co-author's own CPAT model was built before
``Bacillus_subtilis_best7613`` was excluded, and that assembly contributes 2,449 coding sequences
identical to those of *Synechocystis*, a species of this very external set. Reusing it would let
CPAT into the comparison carrying a leak that CRAB no longer has. CPC2 ships a pre-built
species-neutral classifier and no retraining procedure, so it is applied as distributed.

Run it from ``backend/``::

    python -m app.training.s12_compare_tools_cpc2_cpat --run app/training/runs/<date>_<time>/full
    python -m app.training.s12_compare_tools_cpc2_cpat --only cpc2        # skip the CPAT model building
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import (assembly_from_header, binomial, is_excluded,
                                              iter_clean_records, new_parse_stats, read_exclusions,
                                              species_from_header)
    from app.training.modules.coding_tools import (CPAT_HOME, CPC2_HOME, build_cpat_model,
                                                   check_covered, cpat_scores, cpc2_scores,
                                                   cross_validated_cutoff,
                                                   equal_sensitivity_cutoff, generated_id,
                                                   merged)
    from app.training.modules.evaluation import external_metrics
    from app.training.modules.steps import (DATA, RUNS, banner, need_file, require_backend_cwd,
                                            step_dir)
    from app.training.s01_audit_external_set import CODING_GLOB, CODING_SUBDIR, NCRNA_GLOB
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s12_compare_tools_cpc2_cpat\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s12"
EXTERNAL_DIR = DATA / "ncRNA_top1"
TOOLS = ("cpat", "cpc2")



def external_sequences(external_dir: Path, out_dir: Path) -> Tuple[Path, pd.DataFrame]:
    """Write every sequence step 7 scores into one FASTA, and the map back to species and class.

    The filter is ``iter_clean_records``, the one the training pipeline uses, so what the tools read
    is what our own model reads. A species whose coding file is missing contributes its ncRNA only,
    exactly as in step 7.
    """
    coding = {p.name.split(".")[0]: p for p in (external_dir / CODING_SUBDIR).glob(CODING_GLOB)}
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta = out_dir / "external_sequences.fasta"
    rows, index = [], 0
    with fasta.open("w", encoding="utf-8") as handle:
        for ncrna_file in sorted(external_dir.glob(NCRNA_GLOB)):
            label = ncrna_file.name.split(".")[0]
            species = binomial(label) or label
            for source, is_ncrna in ((ncrna_file, True), (coding.get(label), False)):
                if source is None:
                    continue
                stats = new_parse_stats()
                for original, sequence in iter_clean_records(source.read_bytes(), stats):
                    index += 1
                    name = generated_id(index, is_ncrna)
                    handle.write(f">{name}\n{sequence}\n")
                    rows.append({"id": name, "species": species, "assembly": label,
                                 "true_class": "ncRNA" if is_ncrna else "coding_protein",
                                 "source_file": source.name, "original_id": original})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "external_sequences.csv", index=False)
    return fasta, table


def training_fasta(ncrna: Path, coding: Path, exclusions: List[str], out_dir: Path) -> Tuple[Path, Path, pd.DataFrame]:
    """The balanced collections CPAT is retrained on, cleaned and with the exclusions applied.

    The same records CRAB's balanced table is built from, so the two trainable tools learn from one
    collection. Written out rather than streamed because CPAT reads files, not iterators.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = frozenset(exclusions)
    paths, rows = {}, []
    for kind, source in (("noncoding", ncrna), ("coding", coding)):
        paths[kind] = out_dir / f"cpat_train_{kind}.fa"
        stats = new_parse_stats()
        kept = 0
        with paths[kind].open("w", encoding="utf-8") as handle:
            for header, sequence in iter_clean_records(source.read_bytes(), stats):
                if is_excluded(assembly_from_header(header), excluded):
                    continue
                kept += 1
                name = generated_id(kept, kind == "noncoding")
                handle.write(f">{name}\n{sequence}\n")
                rows.append({"id": name, "kind": kind,
                             "species": species_from_header(header) or "unknown"})
    return paths["coding"], paths["noncoding"], pd.DataFrame(rows)






def metrics_per_species(table: pd.DataFrame, ncrna_score: pd.Series, pred: pd.Series,
                        tool: str) -> List[Dict]:
    """One row per species for one tool, through the metric code step 7 uses."""
    rows = []
    for species, block in table.groupby("species"):
        y = (block["true_class"] == "ncRNA").to_numpy().astype(int)
        ids = block["id"]
        row = {"tool": tool, "species": species,
               "n_ncRNA": int(y.sum()), "n_coding": int((y == 0).sum())}
        row.update(external_metrics(y, ncrna_score.loc[ids].to_numpy(),
                                    pred.loc[ids].to_numpy().astype(int)))
        rows.append(row)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="a finished run, to write beside its own external_validation.csv")
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--out", type=Path, default=None, help="where to write (default: <run>/s12_compare_tools_cpc2_cpat)")
    parser.add_argument("--work", type=Path, default=None,
                        help="scratch folder for the tools' own files (default: <out>/tools)")
    parser.add_argument("--only", choices=TOOLS, help="run one tool instead of both")
    parser.add_argument("--ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--coding", type=Path, default=DATA / f"cRNA_sample_seed{DEFAULT_SEED}.fasta",
                        help="the balanced coding sample CPAT is retrained on")
    parser.add_argument("--exclude-file", type=Path, default=DATA / "excluded_assemblies.txt")
    parser.add_argument("--cpat-home", type=Path, default=CPAT_HOME)
    parser.add_argument("--cpc2-home", type=Path, default=CPC2_HOME)
    parser.add_argument("--cpc2-python", default=str(CPAT_HOME / "python"),
                        help="interpreter for CPC2; it needs biopython and six")
    parser.add_argument("--cpat-cutoff", type=float, default=None,
                        help="coding-probability cutoff for a reused CPAT model")
    parser.add_argument("--cpat-cutoff-folds", type=int, default=10,
                        help="folds, grouped by species, whose held-out probabilities give CPAT's "
                             "cutoff; 0 reads it off the training collections instead")
    parser.add_argument("--cpat-model", type=Path, default=None,
                        help="reuse a logit model instead of building one (its hexamer table must "
                             "sit beside it as <prefix>.hexamer.tsv)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "CPAT and CPC2 on the external validation set")

    out = args.out or (step_dir(args.run, __file__) if args.run else RUNS)
    out.mkdir(parents=True, exist_ok=True)
    work = args.work or (out / "tools")
    work.mkdir(parents=True, exist_ok=True)

    if not args.external_dir.is_dir():
        raise SystemExit(f"{STEP}: external set not found at {args.external_dir}")
    fasta, table = external_sequences(args.external_dir, work)
    print(f"   {len(table):,} sequences over {table.species.nunique()} species -> {fasta}")
    print(f"   {int((table.true_class == 'ncRNA').sum()):,} ncRNA, "
          f"{int((table.true_class != 'ncRNA').sum()):,} coding")

    wanted = [args.only] if args.only else list(TOOLS)
    rows, provenance = [], {"external_sequences": len(table), "tools": {}}

    if "cpat" in wanted:
        if args.cpat_model:
            hexamer, logit = args.cpat_model.with_suffix(".hexamer.tsv"), args.cpat_model
            if args.cpat_cutoff is None:
                raise SystemExit(f"{STEP}: --cpat-model needs --cpat-cutoff; a model carries no "
                                 "cutoff of its own, and guessing one would decide CPAT's F1")
            trained_on = {"reused": str(args.cpat_model), "cutoff": args.cpat_cutoff}
        else:
            coding_fa, noncoding_fa, records = training_fasta(
                need_file(args.ncrna), need_file(args.coding),
                read_exclusions(args.exclude_file), work)
            print(f"   CPAT is retrained on {len(records):,} sequences "
                  f"({int((records.kind == 'noncoding').sum()):,} ncRNA + "
                  f"{int((records.kind == 'coding').sum()):,} coding)")
            hexamer, logit = build_cpat_model(coding_fa, noncoding_fa, work / "bacterial",
                                              args.cpat_home)
            if args.cpat_cutoff_folds:
                print(f"   deriving CPAT's cutoff from {args.cpat_cutoff_folds} folds grouped by "
                      "species, so it rests on sequences its model has not seen")
                cutoff, how = cross_validated_cutoff(records, coding_fa, noncoding_fa, work,
                                                     args.cpat_home, args.cpat_cutoff_folds,
                                                     DEFAULT_SEED, keep=out)
                how["rule"] = "sensitivity == specificity on out-of-fold coding probabilities"
            else:
                train_scores = cpat_scores(merged(coding_fa, noncoding_fa, work / "cpat_train.fa"),
                                           hexamer, logit, work / "cpat_train", args.cpat_home)
                train_y = np.array([1 if n.endswith("N") else 0 for n in train_scores.index])
                cutoff = equal_sensitivity_cutoff(train_y, train_scores.to_numpy())
                how = {"rule": "sensitivity == specificity on the training collections"}
            trained_on = {"coding": str(coding_fa), "noncoding": str(noncoding_fa),
                          "sequences": len(records), "cutoff": cutoff, "cutoff_from": how}
            print(f"   CPAT cutoff on coding probability: {cutoff:.4f} "
                  f"({how['rule']}, its authors' two-graph ROC)")

        scores = cpat_scores(fasta, hexamer, logit, work / "cpat_external", args.cpat_home)
        cutoff = trained_on["cutoff"]
        check_covered(scores.index, table, "CPAT")
        # The tools answer "how coding is this?"; the paper's positive class is ncRNA, so both the
        # score and the call are turned round here, once, rather than in every metric.
        rows += metrics_per_species(table, 1.0 - scores, (scores <= cutoff).astype(int), "CPAT")
        provenance["tools"]["CPAT"] = trained_on

    if "cpc2" in wanted:
        answer = cpc2_scores(fasta, work / "cpc2_external", args.cpc2_home, args.cpc2_python)
        check_covered(answer.index, table, "CPC2")
        rows += metrics_per_species(table, 1.0 - answer["coding_probability"],
                                    (answer["label"] == "noncoding").astype(int), "CPC2")
        provenance["tools"]["CPC2"] = {"model": "as distributed, pre-built",
                                       "home": str(args.cpc2_home)}

    comparison = pd.DataFrame(rows).sort_values(["tool", "species"])
    target = out / "external_comparison.csv"
    comparison.to_csv(target, index=False)
    (out / "external_comparison_meta.json").write_text(json.dumps(provenance, indent=2))
    print(f"\n   wrote {target}")
    print(comparison.groupby("tool")[["f1", "mcc", "auc"]].mean().round(4).to_string())
    print("\n   CRAB's own column is step 7's; all three were scored on the sequences of "
          f"{fasta.name}")
    return 0




if __name__ == "__main__":
    raise SystemExit(main())
