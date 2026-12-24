"""Step 13 — CRAB, CPAT and CPC2 on Homo sapiens, the paper's cross-domain transferability test.

This produces the Cross-Domain Transferability section. It is step 12's experiment moved to a
distant eukaryote, and it is a separate step rather than a mode of step 12 because the manuscript
treats it as a separate test (user decision, 2026-12-23) and because here CRAB is scored here too,
while in step 12 its column comes from step 7.

What the section claims, and therefore what this step must guarantee:

* **One set of sequences, one set of labels.** Both FASTA are read through ``iter_clean_records``,
  the filter the training pipeline uses, and written into a single file with identifiers generated
  here. The class of a sequence is read from that map, never from its position in the file. The
  co-author's own workbook was tabulated the other way: the Ensembl release-115 files hold 203,749
  ncRNA and 245,535 CDS, which is what her CPAT row was scored against, while her CRAB and CPC2 rows
  were scored against a labelling of 227,645 and 221,639 — the same 449,284 sequences with 23,896 of
  them on the wrong side. That is the failure this layout makes impossible: the truth counts are
  computed once, before any tool runs, and every tool's row is checked against them.
* **A threshold that was not fitted here.** CRAB keeps the cutoff its sidecar declares, derived from
  out-of-fold predictions on bacterial training data. Applying a bacterial threshold unchanged to
  human sequences is what makes this a transferability test rather than a second validation.
* **CPAT in whichever domain is asked for.** By default its model is rebuilt from the same bacterial
  collections CRAB learned from, so that both tools are equally far from home. ``--cpat-model``
  with ``--cpat-cutoff`` scores with a model CPAT's authors published for human instead, which
  answers the other question — CRAB away from home against CPAT at home — and the two are not the
  same experiment, so the choice is recorded in the output.

The coding class is CDS without untranslated regions. In bacteria that hardly matters; in human it
does, because CPAT and CPC2 were built for full-length transcripts and a bare CDS is a cleaner
coding signal than the mRNA they expect. Nothing here can correct that, and the section says so.

Usage:
    python -m app.training.s13_transfer_human --ncrna PATH --coding PATH --run RUN_DIR
    python -m app.training.s13_transfer_human --ncrna PATH --coding PATH --model PATH --only crab

Neither FASTA is in the repository. Both come from Ensembl release 115, the snapshot that Ensembl
Bacteria release 62 belongs to:
    Homo_sapiens.GRCh38.ncrna.fa.gz
    Homo_sapiens.GRCh38.cds.all.fa.gz
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.coding_tools import (CPAT_HOME, CPC2_HOME, build_cpat_model,
                                                   check_covered, cpat_scores, cpc2_scores,
                                                   cross_validated_cutoff, generated_id,
                                                   read_generated)
    from app.training.modules.dataset import (FEATURE_COLUMNS, iter_clean_records, new_parse_stats,
                                              read_exclusions)
    from app.training.modules.evaluation import decision_scores, external_metrics
    from app.training.modules.steps import (DATA, RUNS, banner, need_file, require_backend_cwd,
                                            step_dir)
    from app.training.s12_compare_tools_cpc2_cpat import training_fasta
    from app.utils.feature_extraction import extract_3mers
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s13_transfer_human\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s13"
ORGANISM = "Homo_sapiens.GRCh38"
TOOLS = ("crab", "cpat", "cpc2")


def human_sequences(ncrna: Path, coding: Path, out_dir: Path) -> Tuple[Path, pd.DataFrame]:
    """Both FASTA as one file with generated identifiers, and the map back to class and header.

    The map is the only statement of what each sequence is. Writing it before any tool runs is what
    keeps the three columns comparable: a tool can disagree about a sequence, it cannot disagree
    about what the sequence was.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta = out_dir / "human_sequences.fasta"
    rows, index, sources = [], 0, {}
    for source, is_ncrna in ((ncrna, True), (coding, False)):
        kind = "ncRNA" if is_ncrna else "coding_protein"
        stats = new_parse_stats()
        kept = 0
        with fasta.open("a" if index else "w", encoding="utf-8") as handle:
            for original, sequence in iter_clean_records(source.read_bytes(), stats):
                index += 1
                kept += 1
                name = generated_id(index, is_ncrna)
                handle.write(f">{name}\n{sequence}\n")
                rows.append({"id": name, "true_class": kind,
                             "source_file": source.name, "original_id": original})
        dropped = stats["skipped_invalid"] + stats["skipped_short"]
        # Every count the section quotes, stated rather than derived: a number in the manuscript
        # should be copied from this file, never recomputed by hand from two others.
        sources[kind] = {"file": str(source), "bytes": source.stat().st_size,
                         "records_in_file": kept + dropped, "kept": kept, "skipped": dropped,
                         "skipped_invalid": stats["skipped_invalid"],
                         "skipped_short": stats["skipped_short"]}
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "human_sequences.csv", index=False)
    table.attrs["sources"] = sources
    return fasta, table


def crab_scores(fasta: Path, model_path: Path, batch: int = 50_000) -> pd.Series:
    """P(ncRNA) per identifier, from the model file a finished run or the deployment holds.

    Read in batches because the human set is an order of magnitude larger than any one bacterial
    species and the feature matrix is 64 columns wide.
    """
    import joblib

    model = joblib.load(model_path)
    sequences = read_generated(fasta)
    names = list(sequences)
    pieces = []
    for start in range(0, len(names), batch):
        chunk = names[start:start + batch]
        frame = pd.DataFrame([extract_3mers(sequences[name], FEATURE_COLUMNS) for name in chunk],
                             columns=FEATURE_COLUMNS)
        pieces.append(pd.Series(decision_scores(model, frame), index=chunk, dtype=float))
    return pd.concat(pieces) if pieces else pd.Series(dtype=float)


def truth(table: pd.DataFrame) -> Tuple[np.ndarray, pd.Index]:
    """The labels and the identifiers they belong to, in one fixed order for every tool."""
    ids = pd.Index(table["id"].astype(str))
    return (table["true_class"] == "ncRNA").to_numpy().astype(int), ids


def metrics_row(tool: str, y: np.ndarray, ncrna_score: np.ndarray, pred: np.ndarray,
                note: str) -> Dict:
    """One row of the comparison table, through the metric code steps 7 and 12 use."""
    return {"tool": tool, "organism": ORGANISM, "model": note,
            "n_ncRNA": int((y == 1).sum()), "n_coding": int((y == 0).sum()),
            **external_metrics(y, ncrna_score, pred)}


def same_truth_for_every_tool(rows: List[Dict]) -> None:
    """Refuse a table whose tools disagree about what the sequences are.

    ``n_ncRNA`` and ``n_coding`` are properties of the data, so they cannot differ between tools.
    They did differ across the co-author's human rows, by 23,896 sequences, and the metrics of the
    two rows on the wrong side of that count were all computed from the wrong labelling. One
    assertion here is cheaper than finding it again.
    """
    counts = {(row["n_ncRNA"], row["n_coding"]) for row in rows}
    if len(counts) > 1:
        detail = ", ".join(f"{row['tool']}: {row['n_ncRNA']}/{row['n_coding']}" for row in rows)
        raise SystemExit(f"{STEP}: the tools disagree about the class counts ({detail}). "
                         "The truth comes from one map, so this is a bug, not a result.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ncrna", type=Path, required=True,
                        help="Homo_sapiens.GRCh38.ncrna.fa (decompressed)")
    parser.add_argument("--coding", type=Path, required=True,
                        help="Homo_sapiens.GRCh38.cds.all.fa (decompressed)")
    parser.add_argument("--run", type=Path, default=None,
                        help="a finished run, whose model scores the CRAB column")
    parser.add_argument("--model", type=Path, default=None,
                        help="score with this model instead of a run's (its .json sidecar must "
                             "sit beside it, since the cutoff is never guessed)")
    parser.add_argument("--out", type=Path, default=None,
                        help="where the table is written (default: <run>/s13_transfer_human)")
    parser.add_argument("--work", type=Path, default=None, help="scratch for the tools' own files")
    parser.add_argument("--only", choices=TOOLS, default=None, help="run a single tool")
    parser.add_argument("--train-ncrna", type=Path, default=DATA / "ncRNA.fasta",
                        help="the ncRNA collection CPAT's bacterial model is rebuilt from")
    parser.add_argument("--train-coding", type=Path,
                        default=DATA / f"cRNA_sample_seed{DEFAULT_SEED}.fasta",
                        help="the coding collection CPAT's bacterial model is rebuilt from")
    parser.add_argument("--exclude-file", type=Path, default=DATA / "excluded_assemblies.txt")
    parser.add_argument("--cpat-home", type=Path, default=CPAT_HOME)
    parser.add_argument("--cpc2-home", type=Path, default=CPC2_HOME)
    parser.add_argument("--cpc2-python", default=str(CPAT_HOME / "python"))
    parser.add_argument("--cpat-model", type=Path, default=None,
                        help="score with a published CPAT model (e.g. their human one) instead of "
                             "rebuilding the bacterial one; needs --cpat-cutoff")
    parser.add_argument("--cpat-cutoff", type=float, default=None,
                        help="coding-probability cutoff of a reused CPAT model (0.364 is the one "
                             "its authors publish for human)")
    parser.add_argument("--cpat-cutoff-folds", type=int, default=10,
                        help="folds, grouped by species, behind a rebuilt model's cutoff")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, f"CRAB, CPAT and CPC2 on {ORGANISM}")

    out = args.out or (step_dir(args.run, __file__) if args.run else RUNS)
    out.mkdir(parents=True, exist_ok=True)
    work = args.work or (out / "human")
    work.mkdir(parents=True, exist_ok=True)

    fasta, table = human_sequences(need_file(args.ncrna), need_file(args.coding), work)
    y, ids = truth(table)
    print(f"   {len(table):,} sequences -> {fasta}")
    print(f"   {int((y == 1).sum()):,} ncRNA, {int((y == 0).sum()):,} coding "
          f"({(y == 1).mean():.1%} ncRNA, so this set is near balanced)")
    sources = table.attrs.get("sources", {})
    for kind, info in sources.items():
        print(f"   {kind}: {info['records_in_file']:,} in {Path(info['file']).name}, "
              f"{info['kept']:,} kept, {info['skipped']:,} dropped by the shared filter")

    wanted = [args.only] if args.only else list(TOOLS)
    rows, provenance = [], {"organism": ORGANISM, "release": "Ensembl 115 (GRCh38)",
                            "sources": sources, "sequences": len(table),
                            "n_ncRNA": int((y == 1).sum()), "n_coding": int((y == 0).sum()),
                            "ncRNA_share": round(float((y == 1).mean()), 4), "tools": {}}

    if "crab" in wanted:
        from app.training.s07_validate_external import find_model

        model_path, threshold = find_model(args.run, args.model)
        print(f"   CRAB: {model_path.name} at its own cutoff {threshold:.6f}, "
              "derived on bacterial training data and not re-estimated here")
        scores = crab_scores(fasta, model_path)
        check_covered(scores.index, table, "CRAB")
        scores = scores.reindex(ids)
        rows.append(metrics_row("CRAB", y, scores.to_numpy(),
                                (scores.to_numpy() > threshold).astype(int),
                                f"{model_path.name} @ {threshold:.6f}"))
        provenance["tools"]["CRAB"] = {"model": str(model_path), "cutoff": threshold,
                                       "cutoff_origin": "bacterial out-of-fold, unchanged"}

    if "cpat" in wanted:
        if args.cpat_model:
            if args.cpat_cutoff is None:
                raise SystemExit(f"{STEP}: --cpat-model needs --cpat-cutoff; a model carries no "
                                 "cutoff of its own, and guessing one would decide CPAT's F1")
            hexamer, logit = args.cpat_model.with_suffix(".hexamer.tsv"), args.cpat_model
            cutoff, note = args.cpat_cutoff, f"published model {args.cpat_model.name}"
            provenance["tools"]["CPAT"] = {"reused": str(args.cpat_model), "cutoff": cutoff}
        else:
            coding_fa, noncoding_fa, records = training_fasta(
                need_file(args.train_ncrna), need_file(args.train_coding),
                read_exclusions(args.exclude_file), work)
            print(f"   CPAT is rebuilt on the same {len(records):,} bacterial sequences CRAB "
                  "learned from, so both tools are equally far from home")
            hexamer, logit = build_cpat_model(coding_fa, noncoding_fa, work / "bacterial",
                                              args.cpat_home)
            cutoff, how = cross_validated_cutoff(records, coding_fa, noncoding_fa, work,
                                                 args.cpat_home, args.cpat_cutoff_folds,
                                                 DEFAULT_SEED, keep=out)
            note = "bacterial model, rebuilt here"
            provenance["tools"]["CPAT"] = {"sequences": len(records), "cutoff": cutoff,
                                           "cutoff_from": how}
        print(f"   CPAT cutoff on coding probability: {cutoff:.4f}")
        coding_prob = cpat_scores(fasta, hexamer, logit, work / "cpat_human", args.cpat_home)
        check_covered(coding_prob.index, table, "CPAT")
        coding_prob = coding_prob.reindex(ids)
        # The tool answers "how coding is this?" and the paper's positive class is ncRNA.
        rows.append(metrics_row("CPAT", y, 1.0 - coding_prob.to_numpy(),
                                (coding_prob.to_numpy() <= cutoff).astype(int), note))

    if "cpc2" in wanted:
        scored = cpc2_scores(fasta, work / "cpc2_human", args.cpc2_home, args.cpc2_python)
        check_covered(scored.index, table, "CPC2")
        scored = scored.reindex(ids)
        rows.append(metrics_row("CPC2", y, 1.0 - scored["coding_probability"].to_numpy(),
                                (scored["label"] == "noncoding").to_numpy().astype(int),
                                "as distributed, pre-built"))
        provenance["tools"]["CPC2"] = {"model": "as distributed, pre-built",
                                       "home": str(args.cpc2_home)}

    same_truth_for_every_tool(rows)
    frame = pd.DataFrame(rows)
    target = out / "human_comparison.csv"
    frame.to_csv(target, index=False)
    (out / "human_comparison_meta.json").write_text(json.dumps(provenance, indent=2),
                                                    encoding="utf-8")
    print(f"\n   wrote {target}")
    print(frame.set_index("tool")[["f1", "mcc", "auc"]].round(4).to_string())
    print("\n   the coding class is CDS without UTRs, which favours no tool equally: CPAT and CPC2"
          "\n   were built for full-length transcripts, and the section has to say so")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
