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

    python -m app.training.s12_compare_tools --run app/training/runs/full_20261222_1850
    python -m app.training.s12_compare_tools --only cpc2        # skip the CPAT model building
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import (assembly_from_header, binomial, is_excluded,
                                              iter_clean_records, new_parse_stats, read_exclusions,
                                              species_from_header)
    from app.training.modules.evaluation import external_metrics
    from app.training.modules.steps import DATA, RUNS, banner, need_file, require_backend_cwd
    from app.training.s01_audit_external_set import CODING_GLOB, CODING_SUBDIR, NCRNA_GLOB
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s12_compare_tools\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s12"
EXTERNAL_DIR = DATA / "ncRNA_top1"
TOOLS = ("cpat", "cpc2")

#: Where the two programs are looked for when no flag names them. Neither is installed by this
#: project: CPAT is a Python package of its own (``pip install CPAT``, plus R), and CPC2 is a
#: repository that is cloned and whose bundled libsvm is compiled.
CPAT_HOME = Path.home() / ".local/share/crab-tools/cpat-venv/bin"
CPC2_HOME = Path.home() / ".local/share/crab-tools/cpc2-src/CPC2_standalone-1.0.1"


def generated_id(index: int, is_ncrna: bool) -> str:
    """An identifier that survives both tools: upper case, no space, unique, and never truncated."""
    return f"X{index:06d}{'N' if is_ncrna else 'C'}"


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


def tool_binary(name: str, home: Path, hint: str) -> Path:
    """A program this step runs but does not install; say how to get it rather than crash later."""
    found = shutil.which(name) or (home / name if (home / name).is_file() else None)
    if found is None:
        raise SystemExit(f"{STEP}: {name} not found (looked on PATH and in {home}).\n    {hint}")
    return Path(found)


def run(command: List[str], cwd: Optional[Path] = None, env: Optional[Dict] = None) -> None:
    """Run one of the tools, and let its own message through when it fails."""
    print(f"   $ {' '.join(str(part) for part in command)}")
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{STEP}: {command[0]} failed ({result.returncode})\n{result.stderr[-2000:]}")


def build_cpat_model(coding: Path, noncoding: Path, prefix: Path, cpat_home: Path) -> Tuple[Path, Path]:
    """CPAT's hexamer table and logistic model, built from our own collections.

    Both are CPAT's own programs; nothing here reimplements them. The logit model is fitted by R,
    through the script ``make_logitModel`` writes beside it.
    """
    hexamer = prefix.with_suffix(".hexamer.tsv")
    make_hexamer = tool_binary("make_hexamer_tab", cpat_home, "pip install CPAT")
    make_logit = tool_binary("make_logitModel", cpat_home, "pip install CPAT")
    with hexamer.open("w", encoding="utf-8") as handle:
        result = subprocess.run([str(make_hexamer), "-c", str(coding), "-n", str(noncoding)],
                                stdout=handle, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{STEP}: make_hexamer_tab failed\n{result.stderr[-2000:]}")
    run([str(make_logit), "-x", str(hexamer), "-c", str(coding), "-n", str(noncoding),
         "-o", str(prefix)])
    return hexamer, prefix.with_suffix(".logit.RData")


def cpat_scores(fasta: Path, hexamer: Path, logit: Path, prefix: Path, cpat_home: Path) -> pd.Series:
    """Coding probability per identifier, including the sequences CPAT finds no ORF in.

    CPAT writes those to ``*.no_ORF.txt`` and leaves them out of the probability table. Dropping
    them would mean CPAT scoring fewer sequences than the other two tools, which is the asymmetry
    this step exists to avoid; they are given a coding probability of 0 instead. That is CPAT's own
    logic — no open reading frame is its strongest evidence of a non-coding sequence — and it is
    what the co-author's own tables did, since her counts add up to every sequence.
    """
    cpat = tool_binary("cpat", cpat_home, "pip install CPAT (and install R)")
    run([str(cpat), "-x", str(hexamer), "-d", str(logit), "-g", str(fasta), "-o", str(prefix)])
    return parse_cpat(prefix)


def parse_cpat(prefix: Path) -> pd.Series:
    """Read what a CPAT run left behind, the sequences it found no ORF in included."""
    best = pd.read_csv(f"{prefix}.ORF_prob.best.tsv", sep="\t")
    scores = pd.Series(best["Coding_prob"].to_numpy(), index=best["seq_ID"].astype(str), dtype=float)
    no_orf = Path(f"{prefix}.no_ORF.txt")
    if no_orf.is_file():
        missing = [line.strip() for line in no_orf.read_text().splitlines() if line.strip()]
        scores = pd.concat([scores, pd.Series(0.0, index=missing, dtype=float)])
    return scores[~scores.index.duplicated()]


def cpc2_scores(fasta: Path, out_prefix: Path, cpc2_home: Path, python: str) -> pd.DataFrame:
    """CPC2's coding probability and its own label, per identifier.

    CPC2 is applied exactly as distributed: its pre-built classifier, and the label it decides
    itself. It documents no adjustable cutoff, which is why the comparison leans on AUC.
    """
    script = cpc2_home / "bin" / "CPC2.py"
    if not script.is_file():
        raise SystemExit(f"{STEP}: CPC2 not found at {script}.\n"
                         "    Download the Python 3 release and compile its bundled libsvm:\n"
                         "    https://github.com/gao-lab/CPC2_standalone/releases (v1.0.1)")
    env = {**os.environ, "CPC_HOME": str(cpc2_home)}
    run([python, str(script), "-i", str(fasta), "-o", str(out_prefix)], cwd=cpc2_home, env=env)
    table = pd.read_csv(f"{out_prefix}.txt", sep="\t")
    table = table.rename(columns={table.columns[0]: "id"})
    return table.set_index(table["id"].astype(str))[["coding_probability", "label"]]


def equal_sensitivity_cutoff(y: np.ndarray, coding_prob: np.ndarray) -> float:
    """CPAT's own recipe for a cutoff: where sensitivity and specificity meet.

    Its authors read the cutoff off a two-graph ROC, at the crossing point of the two curves rather
    than at the maximum of any single metric; their published table gives one figure for both
    sensitivity and specificity per species, which is only possible at that crossing. ``y`` is 1 for
    ncRNA, so sensitivity here is recall of the coding class: a sequence is called coding when its
    probability is above the cutoff.
    """
    coding, ncrna = (y == 0), (y == 1)
    if not coding.any() or not ncrna.any():
        return 0.5
    grid = np.unique(np.round(coding_prob, 4))
    gaps = [(abs((coding_prob[coding] > t).mean() - (coding_prob[ncrna] <= t).mean()), t)
            for t in grid]
    return float(min(gaps)[1])


def _read_generated(path: Path) -> Dict[str, str]:
    """The two-line records this step wrote itself, by identifier."""
    lines = path.read_text(encoding="utf-8").splitlines()
    headers, sequences = lines[0::2], lines[1::2]
    if len(headers) != len(sequences) or not all(h.startswith(">") for h in headers):
        raise SystemExit(f"{STEP}: {path} is not the one-line-per-sequence FASTA this step writes")
    return dict(zip((h[1:] for h in headers), sequences))


def cross_validated_cutoff(records: pd.DataFrame, coding: Path, noncoding: Path, work: Path,
                           cpat_home: Path, folds: int, seed: int) -> Tuple[float, Dict]:
    """CPAT's cutoff from out-of-fold probabilities, the way its authors derive theirs.

    The cutoff decides CPAT's F1 and MCC, so taking it from the collections the model was just
    fitted to would read it off predictions the model has already seen. CPAT's authors derive
    theirs from a ten-fold cross-validation; the folds are grouped by species here, as CRAB's own
    threshold is, which is the harder split and keeps the one number that is tuned per tool from
    being tuned under two different rules.
    """
    sequences = {**_read_generated(coding), **_read_generated(noncoding)}
    y = (records["kind"] == "noncoding").to_numpy().astype(int)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    out_of_fold, membership = {}, {}
    for number, (train, held) in enumerate(
            splitter.split(records, y, groups=records["species"]), start=1):
        fold = work / f"cpat_fold{number:02d}"
        fold.mkdir(parents=True, exist_ok=True)
        written = {}
        for kind in ("coding", "noncoding"):
            rows = records.iloc[train]
            written[kind] = fold / f"train_{kind}.fa"
            written[kind].write_text(
                "".join(f">{name}\n{sequences[name]}\n" for name in rows[rows["kind"] == kind]["id"]),
                encoding="utf-8")
        held_fa = fold / "held_out.fa"
        held_fa.write_text(
            "".join(f">{name}\n{sequences[name]}\n" for name in records.iloc[held]["id"]),
            encoding="utf-8")
        hexamer, logit = build_cpat_model(written["coding"], written["noncoding"],
                                          fold / "bacterial", cpat_home)
        scored = cpat_scores(held_fa, hexamer, logit, fold / "held_out", cpat_home)
        out_of_fold.update(scored.to_dict())
        membership.update(dict.fromkeys(scored.index, number))
        print(f"      fold {number}/{folds}: {len(train):,} trained on, {len(scored):,} held out, "
              f"{records.iloc[held]['species'].nunique()} species")
        # The sequences are reproducible from the seed; the probabilities are what the cutoff needs.
        shutil.rmtree(fold, ignore_errors=True)

    probabilities = pd.Series(out_of_fold).reindex(records["id"])
    if probabilities.isna().any():
        raise SystemExit(f"{STEP}: {int(probabilities.isna().sum())} training sequences came back "
                         "from no fold, so the cutoff would rest on part of the collection")
    frame = records.assign(fold=records["id"].map(membership).to_numpy(),
                           coding_prob=probabilities.to_numpy())
    frame.to_csv(work / "cpat_out_of_fold.csv", index=False)
    cutoff = equal_sensitivity_cutoff(y, probabilities.to_numpy())
    return cutoff, {"folds": folds, "seed": seed, "grouped_by": "species",
                    "out_of_fold": str(work / "cpat_out_of_fold.csv")}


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
    parser.add_argument("--out", type=Path, default=None, help="where to write (default: <run>/)")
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

    out = args.out or (args.run if args.run else RUNS)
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
                                                     DEFAULT_SEED)
                how["rule"] = "sensitivity == specificity on out-of-fold coding probabilities"
            else:
                train_scores = cpat_scores(_merged(coding_fa, noncoding_fa, work / "cpat_train.fa"),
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
        _check_covered(scores.index, table, "CPAT")
        # The tools answer "how coding is this?"; the paper's positive class is ncRNA, so both the
        # score and the call are turned round here, once, rather than in every metric.
        rows += metrics_per_species(table, 1.0 - scores, (scores <= cutoff).astype(int), "CPAT")
        provenance["tools"]["CPAT"] = trained_on

    if "cpc2" in wanted:
        answer = cpc2_scores(fasta, work / "cpc2_external", args.cpc2_home, args.cpc2_python)
        _check_covered(answer.index, table, "CPC2")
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


def _merged(coding: Path, noncoding: Path, target: Path) -> Path:
    """The two training files as one, to score CPAT's own training collections in a single pass."""
    target.write_bytes(coding.read_bytes().rstrip() + b"\n" + noncoding.read_bytes())
    return target


def _check_covered(scored, table: pd.DataFrame, tool: str) -> None:
    """Refuse a result that does not cover every sequence; a silent gap would bias the comparison."""
    missing = set(table["id"]) - set(scored)
    if missing:
        raise SystemExit(f"{STEP}: {tool} returned no score for {len(missing):,} of "
                         f"{len(table):,} sequences, so it did not read the same set as the others "
                         f"(first: {sorted(missing)[:3]})")


if __name__ == "__main__":
    raise SystemExit(main())
