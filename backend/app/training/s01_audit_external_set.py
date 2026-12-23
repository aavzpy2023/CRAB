"""Step 1 — audit the external validation set: is it really disjoint from the training data?

The paper's External Validation section compares CRAB with CPAT and CPC2 on species the model never
saw (named, not numbered: its number in the manuscript may move). This step is
what lets that sentence be written, and it runs BEFORE any training, because what it finds here is
what step 2 then removes from the training data.

Run from ``backend/``::

    python -m app.training.s01_audit_external_set app/training/datasets/ncRNA_top1 \
        --train-ncrna app/training/datasets/ncRNA.fasta \
        --train-coding app/training/datasets/cRNA_full.fasta

It answers the three questions a reviewer asks of that section, at the level each one lives on:

1. *Species.* Does any external species appear in the training headers? Compared as the binomial
   ``Genus_species`` (``dataset.binomial``), the unit the split groups by, so a strain name never
   hides a species that is in fact shared.
2. *Assembly.* Does an external file come from the very Ensembl file a training sequence came from?
   The co-author includes such species on purpose, as the "seen during training" contrast, so a hit
   here is expected for them and a defect for anything she flagged as external.
3. *Sequence.* Is any external sequence byte-identical to a training one? Reported split by whether
   the training copy belongs to the same species or to another one. Identity across species is
   normal for conserved ncRNA and is not leakage of the species kind, but it has to be counted,
   because an engineered genome can carry another organism's genes under its own name: the training
   assembly ``Bacillus_subtilis_best7613`` holds the *Synechocystis* sp. PCC 6803 genome, so 2,449 of
   the 3,564 external *Synechocystis* CDS are in the training data under a *Bacillus* label. No naming
   rule can catch that; only this comparison can, and only against the complete coding FASTA: on the
   balanced subsample the same overlap measures 21.

Sequences are matched on content, upper-cased and with U folded to T, never on identifiers: the
co-author's ids are opaque 15-char tokens, and the same sequence can carry two different ones.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, Optional, Set, Tuple

import pandas as pd

try:
    from app.training.modules.dataset import binomial, species_from_header
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s01_audit_external_set\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

NCRNA_GLOB = "*.ncrna.fa*"
CODING_SUBDIR = "CDS"
CODING_GLOB = "*.cds.all.fa*"


def _records(path: Path) -> Iterator[Tuple[str, str]]:
    """``(header, sequence)`` pairs, joining wrapped lines; tolerant of odd bytes in the headers."""
    header: Optional[str] = None
    buf: list[str] = []
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(buf)
                header, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
    if header is not None:
        yield header, "".join(buf)


def _key(sequence: str) -> str:
    return sequence.upper().replace("U", "T")


def _assembly(name: str) -> str:
    """The Ensembl file name an external file was cut from, as the training headers spell it.

    The co-author appends her own suffix to the ncRNA files (``...ncrna.fa_strain1.fa``); the part
    before the first ``.`` is the assembly label the grouping reads.
    """
    return name


def index_training(ncrna: Path, coding: Path) -> Tuple[Dict[str, Set[str]], Set[str], Set[str]]:
    """Sequence -> the species it belongs to in training, plus the species and source file names."""
    origin: Dict[str, Set[str]] = defaultdict(set)
    species: Set[str] = set()
    sources: Set[str] = set()
    for path in (ncrna, coding):
        for header, sequence in _records(path):
            name = species_from_header(header)
            origin[_key(sequence)].add(name or "")
            if name:
                species.add(name)
            if "|" in header:
                sources.add(header.split("|", 1)[1].strip())
    return origin, species, sources


def audit(external_dir: Path, origin, train_species, train_sources) -> pd.DataFrame:
    """One row per external FASTA, with its overlap against the training data."""
    rows = []
    for kind, folder, pattern in (("ncRNA", external_dir, NCRNA_GLOB),
                                  ("coding", external_dir / CODING_SUBDIR, CODING_GLOB)):
        for path in sorted(folder.glob(pattern)):
            name = binomial(path.name.split(".")[0])
            same = other = total = 0
            donors: Set[str] = set()
            for _, sequence in _records(path):
                total += 1
                found = origin.get(_key(sequence))
                if not found:
                    continue
                if name in found:
                    same += 1
                else:
                    other += 1
                    donors |= {d for d in found if d}
            rows.append({
                "species": name, "class": kind, "file": path.name, "n": total,
                "species_in_training": name in train_species,
                "assembly_in_training": _assembly(path.name) in train_sources,
                "same_species_copies": same, "other_species_copies": other,
                "donors": ", ".join(sorted(donors)),
            })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("external_dir", type=Path, help=f"folder of per-species ncRNA FASTA, with {CODING_SUBDIR}/ inside")
    parser.add_argument("--train-ncrna", type=Path, required=True)
    parser.add_argument("--train-coding", type=Path, required=True,
                        help="the FULL coding FASTA; a balanced subsample only gives a lower bound")
    parser.add_argument("--csv", type=Path, default=None, help="write the per-file table here")
    args = parser.parse_args(argv)

    origin, train_species, train_sources = index_training(args.train_ncrna, args.train_coding)
    print(f"training: {len(origin)} unique sequences, {len(train_species)} species, {len(train_sources)} source files")

    table = audit(args.external_dir, origin, train_species, train_sources)
    if table.empty:
        print(f"no FASTA found under {args.external_dir}")
        return 1
    if args.csv:
        table.to_csv(args.csv, index=False)

    shared = table["same_species_copies"] + table["other_species_copies"]
    print(f"\nexternal: {len(table)} files, {int(table.n.sum())} sequences, "
          f"{int(table.species.nunique())} species")
    print(f"species also in training: {sorted(table.loc[table.species_in_training, 'species'].unique())}")
    print(f"\nsequences identical to a training one: {int(shared.sum())} "
          f"({int(table.same_species_copies.sum())} from the same species, "
          f"{int(table.other_species_copies.sum())} from another)")
    hits = table[shared > 0]
    if len(hits):
        print("\n" + hits[["species", "class", "n", "species_in_training", "assembly_in_training",
                           "same_species_copies", "other_species_copies", "donors"]]
              .to_string(index=False, max_colwidth=40))

    # The verdict: a species the co-author treats as external must share nothing of its own.
    leak = table[~table.species_in_training & (table.same_species_copies > 0)]
    print("\nEXTERNAL SPECIES WITH THEIR OWN SEQUENCES IN TRAINING:",
          "none" if leak.empty else ", ".join(leak.species.unique()))
    cross = table[~table.species_in_training & (table.other_species_copies > 0)]
    if not cross.empty:
        print("External sequences identical to ANOTHER species' training sequence (check each: an "
              "engineered genome can carry another organism's genes):")
        for _, row in cross.iterrows():
            print(f"  {row.species} ({row['class']}): {row.other_species_copies} of {row.n} <- {row.donors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
