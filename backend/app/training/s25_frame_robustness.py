"""Step 25 — what the model requires of its input, measured on the external set.

CRAB reads non-overlapping codons from position 0 of whatever it is given, so everything it has
learnt about coding sequence is expressed in the reading frame of the record it was trained on. This
step states the consequence instead of leaving it implied: the same shipped model, at its own
cutoff, scored on the same external sequences after transformations that a real input may well carry
— a 5' offset of one or two nucleotides, untranslated flanks, assembled fragments, the opposite
strand. The reference row is the untransformed set, so every other row is read against the number
the External Validation section reports.

Nothing is refitted. This is scoring only, which is why the whole table costs minutes: the point is
not a better model, it is an honest statement of the input contract, and a reviewer asked for it in
one table rather than in a sentence.

Two properties of the transformations matter for reading the result:

- **A shift that preserves the frame is not a shift.** Dropping or adding three nucleotides keeps
  every codon boundary, and the metrics barely move; dropping or adding one or two destroys them.
  The pair is in the table on purpose, because it separates "the model is fragile" from "the model
  requires a frame".
- **Random flanks are read in the CDS frame**, so they carry stop codons by chance, which is also
  what a real 5' UTR does when it is read as if it were coding. The flank rows are therefore not a
  worst case invented for the table; they are what happens to an untrimmed transcript.

Each condition draws from its own generator, seeded from the run's seed and the condition's name,
so a condition added to or removed from the list does not change the numbers of the others. The
reverse-complement and fixed-offset rows are deterministic and reproduce exactly.

Run it from ``backend/``::

    python -m app.training.s25_frame_robustness --run app/training/runs/<date>_<time>/full
    python -m app.training.s25_frame_robustness --model app/models/Bacteria.pkl --only reference,offset

``--tools both`` asks the same question of CPAT and CPC2, on the three conditions of
``TOOL_CONDITIONS``, so the table can say whether a 5' shift costs the other tools what it costs
CRAB. It needs CPAT, R and CPC2 installed, which is why it is not part of ``s00_run_all``: the rows
that chain writes are CRAB's, and the tools are added afterwards on a machine that has them.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import FEATURE_COLUMNS, binomial, iter_clean_records, new_parse_stats
    from app.training.modules.steps import DATA, banner, check_packages, require_backend_cwd, step_dir
    from app.training.s01_audit_external_set import CODING_GLOB, CODING_SUBDIR, NCRNA_GLOB
    from app.training.s07_validate_external import EXTERNAL_DIR, find_model
    from app.utils.feature_extraction import KMER_KEYS, extract_3mers
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s25_frame_robustness\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s25"
TOOL = "CRAB"

#: The conditions CPAT and CPC2 are also scored on, under ``--tools``.
#:
#: Three rows and not the whole table: each one costs a pass of both tools over the external set, and
#: these are the three that answer the question the others cannot. ``as given`` must reproduce the
#: published comparison, or the other two mean nothing; the 1-nt shift is where CRAB collapses, so it
#: is where the tools have to be asked the same question; and the random 300-nt window is the
#: assembled-fragment case a reader of the Discussion will think of first.
TOOL_CONDITIONS = (
    "as given",
    "drop 1 nt 5' (both classes)",
    "both classes: 300-nt window, random start",
)
CHECK_SEQUENCES = 200  # how many sequences the vectorised extractor is checked against the reference on

_BASES = "ACGT"
_CODE = np.full(256, 4, np.uint8)  # anything not ACGT lands on 4 and is dropped from the numerator
for _i, _c in enumerate(_BASES):
    _CODE[ord(_c)] = _i
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def codon_frequencies(sequence: str) -> np.ndarray:
    """The 64 codon frequencies of one sequence, in ``KMER_KEYS`` order.

    This is ``extract_3mers`` rewritten over NumPy, and it exists only because this step extracts
    features from the whole external set two dozen times over; the pure-Python reference would turn
    minutes into an hour. ``check_extractor`` asserts the two agree before any row is computed, so
    the reference stays the definition of a feature and this is only a faster route to it.

    Like the reference, it counts non-overlapping codons from position 0, divides by how many there
    are — a codon holding an ambiguity code included, which is why ``_CODE`` sends those to a bin
    that is then discarded — and returns zeros for a sequence shorter than one codon.
    """
    coded = _CODE[np.frombuffer(sequence.encode(), np.uint8)]
    codons = len(coded) // 3
    if codons == 0:
        return np.zeros(64, np.float32)
    triples = coded[:3 * codons].reshape(codons, 3)
    usable = (triples < 4).all(axis=1)
    index = triples[:, 0].astype(int) * 16 + triples[:, 1] * 4 + triples[:, 2]
    return (np.bincount(index[usable], minlength=64) / codons).astype(np.float32)


def check_extractor(sequences: Sequence[str], how_many: int = CHECK_SEQUENCES) -> None:
    """Refuse to go on unless the fast extractor still agrees with ``extract_3mers``.

    Sampled across the set rather than from its head, so both classes and both length regimes are
    covered. A mismatch here would silently move every number in the table.
    """
    step = max(1, len(sequences) // how_many)
    for sequence in sequences[::step]:
        fast = codon_frequencies(sequence)
        reference = np.asarray(extract_3mers(sequence, KMER_KEYS), dtype=np.float32)
        if not np.allclose(fast, reference, atol=1e-6):
            raise SystemExit(
                f"{STEP}: the vectorised codon extractor disagrees with extract_3mers on a "
                f"sequence of {len(sequence)} nt. Refusing to report a table computed with it."
            )


def read_external(external_dir: Path) -> pd.DataFrame:
    """The external set as sequences, with the species and label of each.

    Step 7 extracts features straight out of the FASTA and never keeps the sequence; this step has
    to transform the sequence itself, so it reads the same files through the same cleaner and holds
    the result. One row per usable record: ``species``, ``assembly``, ``y`` (1 = ncRNA), ``seq``.
    """
    coding = {p.name.split(".")[0]: p for p in (external_dir / CODING_SUBDIR).glob(CODING_GLOB)}
    rows = []
    for ncrna_file in sorted(external_dir.glob(NCRNA_GLOB)):
        label = ncrna_file.name.split(".")[0]
        species = binomial(label) or label
        for source, is_ncrna in ((ncrna_file, 1), (coding.get(label), 0)):
            if source is None:
                continue
            stats = new_parse_stats()
            for _, sequence in iter_clean_records(source.read_bytes(), stats):
                rows.append((species, label, is_ncrna, sequence))
    if not rows:
        raise SystemExit(f"{STEP}: no usable sequence in {external_dir}")
    return pd.DataFrame(rows, columns=["species", "assembly", "y", "seq"])


def generator(seed: int, condition: str) -> np.random.Generator:
    """One generator per condition, so the list's order does not decide the numbers.

    A single generator consumed down the list makes every row depend on the rows above it: adding a
    condition then silently changes the ones that follow, and a table that cannot be extended
    without moving its own numbers is not reproducible in any useful sense.
    """
    return np.random.default_rng([seed, zlib.crc32(condition.encode())])


def random_bases(rng: np.random.Generator, length: int) -> str:
    return "".join(np.asarray(list(_BASES))[rng.integers(0, 4, length)])


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def window(sequence: str, length: int, rng: np.random.Generator, in_frame: bool = False) -> str:
    """A ``length``-nt piece from a random start; shorter sequences are returned whole.

    ``in_frame`` rounds the start down to a codon boundary, which is the difference between an
    assembled fragment whose frame is unknown and one whose frame happens to be right. The two rows
    are what separate "CRAB cannot read fragments" from "CRAB cannot find the frame of a fragment".
    """
    if len(sequence) <= length:
        return sequence
    start = int(rng.integers(0, len(sequence) - length + 1))
    if in_frame:
        start -= start % 3
    return sequence[start:start + length]


class Condition:
    """One row of the table: a name, what it does to a sequence, and which class it does it to."""

    def __init__(self, name: str, family: str, transform: Optional[Callable[[str, np.random.Generator], str]],
                 coding_only: bool = False, note: str = "") -> None:
        self.name = name
        self.family = family
        self.transform = transform
        self.coding_only = coding_only
        self.note = note

    def apply(self, sequences: Sequence[str], labels: np.ndarray, seed: int) -> List[str]:
        if self.transform is None:
            return list(sequences)
        rng = generator(seed, self.name)
        if self.coding_only:
            return [self.transform(s, rng) if y == 0 else s for s, y in zip(sequences, labels)]
        return [self.transform(s, rng) for s in sequences]


def conditions() -> List[Condition]:
    """Every condition the table reports, grouped by the question it answers.

    ``reference`` is the untransformed set and must reproduce the External Validation section.
    ``offset`` moves the 5' end, ``flank`` leaves the record whole but adds untranslated sequence
    around it, ``window`` keeps only a fragment, and ``strand`` reads the other strand. The ±3 rows
    of ``offset`` are the controls: they move the end without breaking the frame.
    """
    rows: List[Condition] = [Condition("as given", "reference", None, note="the published result")]

    for n in (1, 2, 3):
        kept = ", frame kept" if n == 3 else ""
        rows.append(Condition(f"drop {n} nt 5' (both classes{kept})", "offset",
                              lambda s, _rng, n=n: s[n:]))
    for n in (1, 2, 3):
        kept = ", frame kept" if n == 3 else ""
        rows.append(Condition(f"add {n} random nt 5' (both classes{kept})", "offset",
                              lambda s, rng, n=n: random_bases(rng, n) + s))
    for n in (1, 2):
        rows.append(Condition(f"CDS only: drop {n} nt 5'", "offset",
                              lambda s, _rng, n=n: s[n:], coding_only=True))
        rows.append(Condition(f"CDS only: add {n} random nt 5'", "offset",
                              lambda s, rng, n=n: random_bases(rng, n) + s, coding_only=True))

    for n in (30, 60, 100, 101, 102):
        rows.append(Condition(f"CDS only: prepend {n} random nt 5' (length % 3 = {n % 3})", "flank",
                              lambda s, rng, n=n: random_bases(rng, n) + s, coding_only=True))
    rows.append(Condition("CDS only: append 100 random nt 3'", "flank",
                          lambda s, rng: s + random_bases(rng, 100), coding_only=True))

    for length in (100, 300, 1000):
        rows.append(Condition(f"CDS only: {length}-nt window, random start", "window",
                              lambda s, rng, length=length: window(s, length, rng), coding_only=True))
    rows.append(Condition("CDS only: 300-nt window, in-frame start", "window",
                          lambda s, rng: window(s, 300, rng, in_frame=True), coding_only=True))
    rows.append(Condition("both classes: 300-nt window, random start", "window",
                          lambda s, rng: window(s, 300, rng)))
    rows.append(Condition("both classes: 300-nt window, in-frame start", "window",
                          lambda s, rng: window(s, 300, rng, in_frame=True)))

    rows.append(Condition("reverse complement (both classes)", "strand",
                          lambda s, _rng: reverse_complement(s)))
    rows.append(Condition("CDS only: reverse complement", "strand",
                          lambda s, _rng: reverse_complement(s), coding_only=True))
    return rows


def score(model, sequences: Sequence[str]) -> np.ndarray:
    """P(ncRNA) for every sequence, through the same scorer step 7 uses."""
    from app.training.modules.evaluation import decision_scores

    features = pd.DataFrame(np.stack([codon_frequencies(s) for s in sequences]),
                            columns=FEATURE_COLUMNS)
    return decision_scores(model, features)


def measure(condition: Condition, scores: np.ndarray, y: np.ndarray, species: np.ndarray,
            threshold: Optional[float] = None, pred: Optional[np.ndarray] = None,
            tool: str = TOOL) -> tuple[Dict, List[Dict]]:
    """The summary row of one condition, and the per-species rows it was averaged from.

    Both come from ``external_metrics``, the function step 7 and step 12 report through, so a
    difference between this table and the External Validation section is a difference between the
    inputs and never between two spellings of a metric. The per-species mean is what the paper
    quotes; the pooled value is kept beside it because AUC over the pool is what collapses most
    visibly, and a reader comparing the two should not have to recompute either.

    ``pred`` is given when the call does not come from a cutoff on the score — CPC2 emits a label of
    its own — and is otherwise derived from ``threshold``, exactly as step 7 derives it.
    """
    from app.training.modules.evaluation import external_metrics

    if pred is None:
        if threshold is None:
            raise ValueError("measure needs either a threshold or the calls themselves")
        pred = (scores > threshold).astype(int)
    pooled = external_metrics(y, scores, pred)

    per_species = []
    for name in np.unique(species):
        mask = species == name
        if y[mask].min() == y[mask].max():  # one class only: F1 and MCC would not mean the same thing
            continue
        row = {"tool": tool, "condition": condition.name, "family": condition.family,
               "species": name, "n": int(mask.sum())}
        row.update(external_metrics(y[mask], scores[mask], pred[mask]))
        per_species.append(row)

    frame = pd.DataFrame(per_species)
    summary = {
        "tool": tool,
        "condition": condition.name,
        "family": condition.family,
        "transformed": "coding only" if condition.coding_only else "both classes",
        "n": int(len(y)),
        "auc": pooled["auc"],
        "f1_pooled": pooled["f1"],
        "mcc_pooled": pooled["mcc"],
        "f1_mean_species": float(frame["f1"].mean()) if len(frame) else float("nan"),
        "mcc_mean_species": float(frame["mcc"].mean()) if len(frame) else float("nan"),
        "species_measured": int(len(frame)),
        "cds_called_ncrna_pct": 100.0 * (1.0 - pooled["recall_coding"]),
        "ncrna_recall_pct": 100.0 * pooled["recall_ncRNA"],
        "note": condition.note,
    }
    return summary, per_species


def write_transformed_fasta(sequences: Sequence[str], is_ncrna: np.ndarray, path: Path) -> pd.Series:
    """One FASTA of the transformed set for the external tools, and the identifier of each record.

    The identifiers are ``generated_id``'s, the ones step 12 writes, because CPAT and CPC2 both
    rewrite headers and neither survives the Ensembl ones. Order follows ``read_external``, which is
    the order step 12 writes in as well, so a row of this table and a row of that one describe the
    same sequence.
    """
    from app.training.modules.coding_tools import generated_id

    names = []
    with path.open("w", encoding="utf-8") as handle:
        for index, (sequence, ncrna) in enumerate(zip(sequences, is_ncrna), start=1):
            name = generated_id(index, bool(ncrna))
            names.append(name)
            handle.write(f">{name}\n{sequence}\n")
    return pd.Series(names, name="id")


def cpat_cutoff_of_record(run: Optional[Path]) -> Optional[float]:
    """The cutoff step 12 derived for CPAT on this run, so both tables read CPAT the same way.

    Rederiving it here would be a second cutoff from a second cross-validation, and CPAT's reference
    row would then disagree with the published comparison for a reason that has nothing to do with
    the frame. Returns None when the run holds no step 12, and the caller must then be given one.
    """
    if run is None:
        return None
    meta = run / "s12_compare_tools_cpc2_cpat" / "external_comparison_meta.json"
    if not meta.is_file():
        return None
    recorded = json.loads(meta.read_text()).get("tools", {}).get("CPAT", {}).get("cutoff")
    return float(recorded) if recorded is not None else None


def tool_rows(conditions_wanted: Sequence[Condition], sequences: Sequence[str], y: np.ndarray,
              species: np.ndarray, seed: int, work: Path, args) -> tuple[List[Dict], List[Dict], Dict]:
    """CPAT's and CPC2's rows for the conditions named, and what was run to get them.

    The tools are scored on the transformed sequences and nothing else changes: CPAT keeps the model
    and the cutoff of the published comparison, CPC2 is pre-built and has neither. That is the whole
    point of these rows — whether a 5' shift costs the other tools what it costs CRAB is a property
    of the tools as they are published, not of tools refitted for this table.

    Both answer "how coding is this?", so the score and the call are turned round once here, as step
    12 does, because the paper's positive class is ncRNA.
    """
    from app.training.modules.coding_tools import (build_cpat_model, check_covered, cpat_scores,
                                                   cpc2_scores)
    from app.training.s12_compare_tools_cpc2_cpat import training_fasta
    from app.training.modules.dataset import read_exclusions

    work.mkdir(parents=True, exist_ok=True)
    summaries, per_species, provenance = [], [], {}

    cutoff = args.cpat_cutoff if args.cpat_cutoff is not None else cpat_cutoff_of_record(args.run)
    if "cpat" in args.tools and cutoff is None:
        raise SystemExit(
            f"{STEP}: CPAT needs the cutoff the published comparison used, and this run holds no "
            "s12_compare_tools_cpc2_cpat/external_comparison_meta.json to read it from. Give it "
            "with --cpat-cutoff, or run step 12 on this run first.")

    hexamer = logit = None
    if "cpat" in args.tools:
        coding_fa, noncoding_fa, records = training_fasta(
            args.ncrna, args.coding, read_exclusions(args.exclude_file), work)
        print(f"   CPAT is rebuilt from {len(records):,} training sequences, and read at the "
              f"cutoff of record, {cutoff:.4f}")
        hexamer, logit = build_cpat_model(coding_fa, noncoding_fa, work / "bacterial", args.cpat_home)
        provenance["CPAT"] = {"coding": str(coding_fa), "noncoding": str(noncoding_fa),
                              "sequences": len(records), "cutoff": cutoff,
                              "cutoff_from": "step 12 of this run, unchanged"}
    if "cpc2" in args.tools:
        provenance["CPC2"] = {"model": "as distributed, pre-built", "home": str(args.cpc2_home)}

    for condition in conditions_wanted:
        slug = str(abs(zlib.crc32(condition.name.encode())))
        fasta = work / f"condition_{slug}.fasta"
        ids = write_transformed_fasta(condition.apply(sequences, y, seed), y == 1, fasta)
        lookup = pd.DataFrame({"id": ids, "species": species, "y": y})

        if "cpat" in args.tools:
            coding_probability = cpat_scores(fasta, hexamer, logit, work / f"cpat_{slug}",
                                             args.cpat_home)
            check_covered(coding_probability.index, lookup, "CPAT")
            aligned = coding_probability.loc[ids].to_numpy()
            summary, rows = measure(condition, 1.0 - aligned, y, species,
                                    pred=(aligned <= cutoff).astype(int), tool="CPAT")
            summaries.append(summary)
            per_species.extend(rows)
            print(f"     CPAT  {condition.name:46s} AUC {summary['auc']:.3f}  "
                  f"F1 {summary['f1_mean_species']:.3f}")

        if "cpc2" in args.tools:
            answer = cpc2_scores(fasta, work / f"cpc2_{slug}", args.cpc2_home, args.cpc2_python)
            check_covered(answer.index, lookup, "CPC2")
            aligned = answer.loc[ids]
            summary, rows = measure(
                condition, 1.0 - aligned["coding_probability"].to_numpy(), y, species,
                pred=(aligned["label"] == "noncoding").to_numpy().astype(int), tool="CPC2")
            summaries.append(summary)
            per_species.extend(rows)
            print(f"     CPC2  {condition.name:46s} AUC {summary['auc']:.3f}  "
                  f"F1 {summary['f1_mean_species']:.3f}")

        if not args.keep_fasta:
            fasta.unlink(missing_ok=True)

    return summaries, per_species, provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None, help="a finished training run (step 6)")
    parser.add_argument("--model", type=Path, default=None, help="a model file, instead of a run")
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="seed the per-condition generators are derived from")
    parser.add_argument("--only", default=None,
                        help="comma-separated families to compute (reference is always included)")
    parser.add_argument("--out", type=Path, default=None,
                        help="CSV to write (default: <run>/s25_frame_robustness/)")
    parser.add_argument("--tools", default=None,
                        help="also score CPAT and CPC2 on the conditions of TOOL_CONDITIONS "
                             "('both', 'cpat' or 'cpc2'); needs CPAT, R and CPC2 installed")
    parser.add_argument("--tool-conditions", default=None,
                        help="comma-separated condition names for --tools (default: TOOL_CONDITIONS)")
    parser.add_argument("--cpat-cutoff", type=float, default=None,
                        help="CPAT's cutoff (default: the one step 12 of this run derived)")
    parser.add_argument("--work", type=Path, default=None,
                        help="scratch folder for the tools (default: <out>/tools)")
    parser.add_argument("--keep-fasta", action="store_true",
                        help="keep the transformed FASTA the tools read; they are large")
    parser.add_argument("--ncrna", type=Path, default=DATA / "ncRNA.fasta",
                        help="ncRNA collection CPAT is rebuilt from, as in step 12")
    parser.add_argument("--coding", type=Path, default=DATA / f"cRNA_sample_seed{DEFAULT_SEED}.fasta",
                        help="balanced coding sample CPAT is rebuilt from, as in step 12")
    parser.add_argument("--exclude-file", type=Path, default=DATA / "excluded_assemblies.txt")
    parser.add_argument("--cpat-home", type=Path, default=None)
    parser.add_argument("--cpc2-home", type=Path, default=None)
    parser.add_argument("--cpc2-python", default="python3",
                        help="interpreter for CPC2; it needs biopython and six")
    args = parser.parse_args(argv)

    if args.tools:
        from app.training.modules.coding_tools import CPAT_HOME, CPC2_HOME
        from app.training.s12_compare_tools_cpc2_cpat import TOOLS

        if args.tools not in ("both", *TOOLS):
            parser.error(f"--tools takes 'both', {' or '.join(repr(t) for t in TOOLS)}")
        args.tools = list(TOOLS) if args.tools == "both" else [args.tools]
        args.cpat_home = args.cpat_home or CPAT_HOME
        args.cpc2_home = args.cpc2_home or CPC2_HOME
    else:
        args.tools = []

    require_backend_cwd()
    check_packages()
    banner(STEP, "how much of CRAB's result depends on the reading frame of its input")

    from app.utils.model_loader import load_model

    model_path, threshold = find_model(args.run, args.model)
    model = load_model(str(model_path))
    print(f"   model: {model_path}\n   cutoff: {threshold:.6f} (its own sidecar)")

    table = read_external(args.external_dir)
    sequences, y, species = table.seq.tolist(), table.y.values, table.species.values
    print(f"   {len(table)} sequences, {int(y.sum())} ncRNA / {int((y == 0).sum())} coding, "
          f"{table.species.nunique()} species")
    check_extractor(sequences)
    print(f"   codon extraction agrees with extract_3mers on {CHECK_SEQUENCES} sequences")

    wanted = conditions()
    if args.only:
        families = {f.strip() for f in args.only.split(",")} | {"reference"}
        wanted = [c for c in wanted if c.family in families]
    print(f"   {len(wanted)} conditions, nothing refitted\n")

    summaries, per_species = [], []
    for condition in wanted:
        scores = score(model, condition.apply(sequences, y, args.seed))
        summary, rows = measure(condition, scores, y, species, threshold)
        summaries.append(summary)
        per_species.extend(rows)
        print(f"     {condition.name:52s} AUC {summary['auc']:.3f}  "
              f"F1 {summary['f1_mean_species']:.3f}  "
              f"CDS called ncRNA {summary['cds_called_ncrna_pct']:5.1f} %")

    out_dir = step_dir(args.run, __file__) if args.run else Path(".")
    out = args.out or (out_dir / "frame_robustness.csv")

    tools_provenance = {}
    if args.tools:
        names = ([n.strip() for n in args.tool_conditions.split(",")] if args.tool_conditions
                 else list(TOOL_CONDITIONS))
        by_name = {c.name: c for c in conditions()}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SystemExit(f"{STEP}: no such condition: {unknown}. "
                             f"The names are in `conditions()`.")
        print(f"\n   {', '.join(args.tools)} on {len(names)} of those conditions\n")
        tool_summaries, tool_rows_per_species, tools_provenance = tool_rows(
            [by_name[n] for n in names], sequences, y, species, args.seed,
            args.work or (out_dir / "tools"), args)
        summaries.extend(tool_summaries)
        per_species.extend(tool_rows_per_species)

    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(out, index=False)
    pd.DataFrame(per_species).to_csv(out.with_name("frame_robustness_per_species.csv"), index=False)
    print(f"\n   wrote {out}")
    print(f"   wrote {out.with_name('frame_robustness_per_species.csv')}")

    out.with_name("frame_robustness_meta.json").write_text(json.dumps({
        "model": str(model_path),
        "threshold": threshold,
        "external_dir": str(args.external_dir),
        "sequences": int(len(table)),
        "species": int(table.species.nunique()),
        "seed": args.seed,
        "conditions": [c.name for c in wanted],
        "positive_class": "ncRNA",
        "refitted": False,
        "tools": {TOOL: {"model": str(model_path), "cutoff": threshold}, **tools_provenance},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
