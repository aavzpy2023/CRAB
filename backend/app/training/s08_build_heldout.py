"""Step 8 — build a test FASTA from the species a finished run never trained on.

A run whose split is grouped by species leaves every species either wholly in train or wholly in
test, so the species listed in ``per_species_<model>.csv`` are exactly those whose sequences took no
part in the fit. Drawing from them gives a file that can be fed to the running application, or to
any other predictor, without the result being flattered by sequences the model has already seen.
This is the check the paper's deployed model needs, and it is why the step reads a run folder rather
than taking a species list by hand.

Two files come out of one draw. The small one is for looking at the interface; the complete one is
for measuring. Each carries a CSV of the true class beside it, keyed by record id, so predictions can
be scored without parsing headers. In both files every ncRNA comes first and the coding sequences
after them.

The draw is deterministic: species are visited in a fixed shuffled order and taken one at a time, so
a small sample is spread over many species instead of being dominated by the largest. A sequence the
training parser would have rejected is never emitted.

The records are streamed, not parsed into memory, because the complete coding FASTA is several GB.

Run it from ``backend/``::

    python -m app.training.s08_build_heldout --run app/training/runs/full_20261222_1850
    python -m app.training.s08_build_heldout --n-per-class 100 --coding app/training/datasets/cRNA_sample_seed2027.fasta
"""
import argparse
import csv
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import MIN_SEQUENCE_LENGTH, clean_sequence, species_from_header
    from app.training.modules.steps import DATA, banner, check_packages, finished_runs, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s08_build_heldout\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s08"
SAMPLES = Path("app/samples")
#: Record of one draw: the source header, its sequence as written, its species, its class.
Record = Tuple[str, str, str, str]


def held_out_species(run_dir: Path, model: str) -> set:
    """Species of a run's test side. Per-species metrics are computed there and nowhere else."""
    path = need_file(run_dir / f"per_species_{model}.csv",
                     f"step 5 or 6 writes it; {run_dir} has no per-species table for {model}")
    with path.open() as fh:
        return {row["group"] for row in csv.DictReader(fh)}


def iter_records(path: Path) -> Iterator[Tuple[str, str]]:
    """Stream (header, sequence) pairs; the module's own parser wants the whole file in memory."""
    header, chunks = None, []
    with path.open() as fh:
        for line in fh:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def collect(path: Path, keep: set) -> Dict[str, List[Tuple[str, str]]]:
    """Records of the kept species, grouped by species, skipping what training skips."""
    by_species: Dict[str, List[Tuple[str, str]]] = {}
    for header, sequence in iter_records(path):
        species = species_from_header(header)
        if species not in keep:
            continue
        try:
            cleaned = clean_sequence(sequence)
        except ValueError:
            continue
        if len(cleaned) < MIN_SEQUENCE_LENGTH:
            continue
        by_species.setdefault(species, []).append((header, sequence))
    return by_species


def round_robin(by_species: Dict[str, List[Tuple[str, str]]], n: int,
                rng: random.Random) -> List[Tuple[str, str, str]]:
    """Take n records one species at a time, so a small sample stays diverse."""
    order = sorted(by_species)
    rng.shuffle(order)
    pools = {s: rng.sample(by_species[s], len(by_species[s])) for s in order}
    picked: List[Tuple[str, str, str]] = []
    while len(picked) < n and any(pools[s] for s in order):
        for species in order:
            if not pools[species]:
                continue
            header, sequence = pools[species].pop()
            picked.append((header, sequence, species))
            if len(picked) == n:
                break
    return picked


def write_fasta(path: Path, records: List[Record], width: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for header, sequence, _species, _cls in records:
            fh.write(f">{header}\n")
            for i in range(0, len(sequence), width):
                fh.write(sequence[i:i + width] + "\n")


def write_truth(path: Path, records: List[Record]) -> None:
    """The answer key, in the FASTA's own order, so the two files read side by side."""
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "species", "true_class"])
        for header, _sequence, species, cls in records:
            writer.writerow([header.split("|")[0], species, cls])


def truth_path(fasta: Path) -> Path:
    return fasta.with_name(fasta.stem + "_truth.csv")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="a finished run (default: the newest finished full_*)")
    parser.add_argument("--model", default="xgboost", help="whose per-species table names the species")
    parser.add_argument("--ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta")
    parser.add_argument("--n-per-class", type=int, default=60, help="records per class in the small file")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-out", type=Path, default=SAMPLES / "bacteria_heldout.fasta")
    parser.add_argument("--full-out", type=Path, default=DATA / "bacteria_heldout_full.fasta")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "build a test FASTA from held-out species")

    # The menu passes --run with whatever was typed, so an empty answer means "choose for me".
    run_dir = args.run if args.run and str(args.run) not in ("", ".") else None
    if run_dir is None:
        runs = finished_runs("full_*")
        if not runs:
            print("   no finished full_* run found; pass --run")
            return 1
        run_dir = runs[0]
        print(f"   no --run given, taking the newest finished run: {run_dir}")

    keep = held_out_species(run_dir, args.model)
    print(f"   {run_dir.name}: {len(keep)} species wholly in the test side, so never trained on")

    sources = {"ncRNA": need_file(args.ncrna), "coding_protein": need_file(args.coding)}
    rng = random.Random(args.seed)
    sample: List[Record] = []
    complete: List[Record] = []
    for cls, source in sources.items():
        by_species = collect(source, keep)
        total = sum(len(v) for v in by_species.values())
        print(f"     {cls}: {len(by_species)} of those species present, {total} records in {source}")
        complete += [(h, s, sp, cls) for sp, recs in sorted(by_species.items()) for h, s in recs]
        drawn = round_robin(by_species, args.n_per_class, rng)
        if len(drawn) < args.n_per_class:
            print(f"     WARNING: {cls} yielded only {len(drawn)} of the {args.n_per_class} asked for")
        sample += [(h, s, sp, cls) for h, s, sp in drawn]

    # The user's order: every ncRNA first, the coding sequences after them. sort() is stable, so the
    # round-robin over species survives inside each class.
    class_order = list(sources)
    sample.sort(key=lambda r: class_order.index(r[3]))
    complete.sort(key=lambda r: class_order.index(r[3]))

    for path, records in ((args.sample_out, sample), (args.full_out, complete)):
        write_fasta(path, records)
        write_truth(truth_path(path), records)
        counts = {cls: sum(1 for r in records if r[3] == cls) for cls in class_order}
        print(f"\n   wrote {path}: {len(records)} records {counts}")
        print(f"   wrote {truth_path(path)}")

    print(f"\n   seed {args.seed}, species from {run_dir.name}/per_species_{args.model}.csv")
    print("   clean for a model from THIS run only: another model's training data is unknown.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
