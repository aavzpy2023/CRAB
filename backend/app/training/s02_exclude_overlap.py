"""Step 2 — declare which assemblies are removed from the training data, and why.

The external validation set is kept exactly as it is, because other results in the paper are built on
it. The cleaning therefore happens on the training side: anything that overlaps the external set is
taken out of training, and what remains is the training set from there on (user decision,
2026-12-22).

What is removed, and what deliberately is not:

* ``Bacillus_subtilis_best7613`` **is removed.** BEST7613 is an engineered *B. subtilis* strain that
  carries the whole genome of *Synechocystis* sp. PCC 6803, so 2,449 of the 3,564 coding sequences of
  the external *Synechocystis* set (69 %) are byte-identical to training sequences filed under a
  *Bacillus* name, and every one of them comes from this single assembly. No rule based on species
  names can see this; only step 1's content comparison finds it, and only against the complete coding
  FASTA: the balanced 30,196-CDS subsample showed the same overlap as 21 sequences, because a
  subsample divides contamination by the sampling fraction. The evidence is in
  ``runs/external_audit_20261222/full_cds_matches.txt``.
* **The 13 species the co-author marks as seen during training stay in.** They are not an oversight:
  the External Validation section compares, on purpose, how the model does on species it saw against
  species it never saw,
  and removing them would destroy that comparison.
* A handful of external ncRNA are identical to a training ncRNA **of another genus**. Those are
  conserved sequences such as tRNA, they are not the same organism, and they are left alone; step 1
  counts them so the paper can say how many there are.

This step writes no new FASTA. The exclusion is a declared list, applied when the table is built and
recorded in each run's ``run_config.json``; rewriting a 4 GB file to drop 29 sequences would only
create a second copy of the data that someone could run by mistake.

Run it from ``backend/``::

    python -m app.training.s02_exclude_overlap             # write the declared list
    python -m app.training.s02_exclude_overlap --check     # verify it against the training FASTA
"""
import argparse
from pathlib import Path
from typing import Dict, List

try:
    from app.training.modules.dataset import assembly_from_header, is_excluded, read_exclusions
    from app.training.modules.steps import DATA, banner, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s02_exclude_overlap\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s02"
EXCLUSIONS_FILE = DATA / "excluded_assemblies.txt"

#: Assembly label -> why it is excluded. The label is the part of an Ensembl file name before the
#: first dot, exactly as the training headers carry it after the ``|``.
EXCLUDED: Dict[str, str] = {
    "Bacillus_subtilis_best7613": (
        "engineered strain carrying the complete Synechocystis sp. PCC 6803 genome; 2449 of the 3564 "
        "coding sequences of the external Synechocystis validation set (69%) are identical to coding "
        "sequences of this assembly (measured against the complete coding FASTA; see "
        "runs/external_audit_20261222/full_cds_matches.txt)"
    ),
}


def write_list(path: Path = EXCLUSIONS_FILE) -> Path:
    """Write the declared exclusions as a commented text file, one label per line."""
    lines = [
        "# Assemblies excluded from the TRAINING data, so that the external validation set of",
        "# the External Validation section stays untouched. One label per line; '#' starts a comment.",
        "# Written by app/training/s02_exclude_overlap.py — edit that file, not this one.",
        "",
    ]
    for label, reason in sorted(EXCLUDED.items()):
        lines += [f"# {reason}", label, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def read_list(path: Path = EXCLUSIONS_FILE) -> List[str]:
    """The labels in an exclusions file. Thin alias of ``dataset.read_exclusions``."""
    return read_exclusions(path)


def count_in_fasta(path: Path, labels: List[str]) -> Dict[str, int]:
    """How many records of ``path`` each excluded label accounts for.

    Reads line by line: the coding FASTA is gigabytes and must never be loaded whole here.
    """
    counts = {label: 0 for label in labels}
    total = 0
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if not line.startswith(">"):
                continue
            total += 1
            assembly = assembly_from_header(line[1:])
            for label in labels:
                if is_excluded(assembly, frozenset([label])):
                    counts[label] += 1
                    break
    counts["__total__"] = total
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="count how many training records the exclusions remove")
    parser.add_argument("--ncRNA", dest="ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "declare what is excluded from the training data")

    path = write_list()
    print(f"   wrote {path} with {len(EXCLUDED)} excluded assembly label(s):")
    for label, reason in sorted(EXCLUDED.items()):
        print(f"     {label}\n       {reason}")

    if args.check:
        labels = read_list(path)
        for name, fasta in (("ncRNA", args.ncrna), ("coding", args.coding)):
            if not Path(fasta).is_file():
                print(f"   {name}: {fasta} not here, skipped")
                continue
            counts = count_in_fasta(need_file(fasta), labels)
            removed = sum(v for k, v in counts.items() if k != "__total__")
            print(f"   {name}: {removed} of {counts['__total__']} records removed "
                  f"({', '.join(f'{k}={v}' for k, v in counts.items() if k != '__total__')})")

    print("\n   next: python -m app.training.s03_sample_balanced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
