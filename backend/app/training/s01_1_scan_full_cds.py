"""Step 1.1 — the same audit as step 1, when the coding FASTA lives on another machine.

Step 1 needs both sides in one place. The complete coding FASTA is 4.38 GB and usually sits on the
machine that does the training, while the external validation set sits on the laptop, and copying
either one takes longer than the check itself. This step splits the work in two so that only a small
file travels:

1. ``--export-hashes FILE`` — run where the external set is. Writes one sha256 per external coding
   sequence, with its species. About 12 MB for 140,000 sequences.
2. ``--hashes FILE --coding FASTA`` — run where the big FASTA is. Streams it once and reports every
   training sequence whose content matches an external one, naming the assembly it came from.

Give both ``--external-dir`` and ``--coding`` and it does the whole thing locally, with no hash file.

Why it must be run against the FULL file and never a subsample: on 2026-12-22 the balanced 30,196-CDS
sample said 21 *Synechocystis* sequences were in the training data. The full file said **2,449**, that
is 69 % of that species, all of them from ``Bacillus_subtilis_best7613``. A subsample divides this
kind of contamination by the sampling fraction and makes a serious problem look like a footnote.

**The big FASTA is always a path you give, never something this step downloads.** It is published on
Zenodo; a reader downloads it once, wherever they have room for it, and passes
``--coding /path/to/cRNA_full.fasta``. The default only points at ``datasets/`` for convenience: an
external drive or any other location works the same, and nothing here touches the network.

Run it from ``backend/``::

    # on the laptop, where the external set is
    python -m app.training.s01_1_scan_full_cds --external-dir app/training/datasets/ncRNA_top1 \
        --export-hashes /tmp/external_cds_hashes.tsv
    # on the training machine, after copying that file over
    python -m app.training.s01_1_scan_full_cds --hashes /tmp/external_cds_hashes.tsv \
        --coding app/training/datasets/cRNA_full.fasta --report app/training/runs/external_audit.txt
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, Set, Tuple

try:
    from app.training.modules.dataset import assembly_from_header, binomial
    from app.training.modules.steps import DATA, banner, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s01_1_scan_full_cds\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s01_1"
CODING_SUBDIR = "CDS"
CODING_GLOB = "*.cds.all.fa*"


def stream_records(path: Path) -> Iterator[Tuple[str, str]]:
    """``(header, sequence)`` pairs, never holding more than one sequence in memory.

    The whole point of this step: a 4.38 GB FASTA cannot be read into memory, and the records are
    line-wrapped, so they have to be joined as they come.
    """
    header, chunks = None, []
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def digest(sequence: str) -> str:
    """Content key: upper case with U folded to T, so an RNA copy of a DNA sequence still matches.

    Identifiers are deliberately not used. The co-author's are opaque 15-character tokens, and the
    same sequence can carry two different ones.
    """
    return hashlib.sha256(sequence.upper().replace("U", "T").encode()).hexdigest()


def export_hashes(external_dir: Path, out: Path) -> int:
    """Write ``sha256<TAB>species`` for every external coding sequence."""
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out, "w", encoding="utf-8") as handle:
        for fasta in sorted((external_dir / CODING_SUBDIR).glob(CODING_GLOB)):
            species = binomial(fasta.name.split(".")[0])
            for _, sequence in stream_records(fasta):
                handle.write(f"{digest(sequence)}\t{species}\n")
                written += 1
    return written


def load_hashes(path: Path) -> Dict[str, Set[str]]:
    """``sha256 -> the external species carrying it``; one hash can belong to several species."""
    wanted: Dict[str, Set[str]] = defaultdict(set)
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            key, species = line.rstrip("\n").split("\t")
            wanted[key].add(species)
    return wanted


def scan(coding: Path, wanted: Dict[str, Set[str]]) -> Tuple[Counter, int]:
    """One pass over the coding FASTA: count matches per (external species, training assembly)."""
    hits: Counter = Counter()
    read = 0
    for header, sequence in stream_records(coding):
        read += 1
        found = wanted.get(digest(sequence))
        if found:
            label = assembly_from_header(header) or header
            for species in found:
                hits[(species, label)] += 1
    return hits, read


def write_report(hits: Counter, read: int, wanted: Dict[str, Set[str]], out: Path) -> None:
    """The evidence behind the paper's claim, kept in the repository next to the runs."""
    lines = [
        "External validation set vs the FULL training coding FASTA",
        f"distinct external coding sequences: {len(wanted)}",
        f"training coding sequences read:     {read}",
        f"matching training sequences:        {sum(hits.values())}",
        "",
        "external species <- training assembly  x matches",
    ]
    lines += [f"  {species:34s} <- {label}  x{n}"
              for (species, label), n in sorted(hits.items(), key=lambda kv: -kv[1])]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--external-dir", type=Path, default=None,
                        help=f"folder with {CODING_SUBDIR}/ inside; needed to export or to scan locally")
    parser.add_argument("--export-hashes", type=Path, default=None,
                        help="write the hashes here and stop (run this where the external set is)")
    parser.add_argument("--hashes", type=Path, default=None, help="hash file written by --export-hashes")
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta",
                        help="path to the COMPLETE coding FASTA, wherever you downloaded it; a "
                             "subsample understates the overlap")
    parser.add_argument("--report", type=Path, default=None, help="write the report here as well")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "external set against the full coding FASTA")

    if args.export_hashes:
        if args.external_dir is None:
            raise SystemExit("--export-hashes needs --external-dir")
        written = export_hashes(args.external_dir, args.export_hashes)
        size = args.export_hashes.stat().st_size / 1048576
        print(f"   {written} hashes -> {args.export_hashes} ({size:.1f} MB)")
        print("   copy that file to the training machine and run this step there with --hashes")
        return 0

    if args.hashes:
        wanted = load_hashes(need_file(args.hashes))
    elif args.external_dir:
        wanted = defaultdict(set)
        for fasta in sorted((args.external_dir / CODING_SUBDIR).glob(CODING_GLOB)):
            species = binomial(fasta.name.split(".")[0])
            for _, sequence in stream_records(fasta):
                wanted[digest(sequence)].add(species)
    else:
        raise SystemExit("Give --hashes FILE, or --external-dir to read the external set directly")
    print(f"   external coding sequences: {len(wanted)} distinct")

    coding = need_file(args.coding, "this step is only worth running on the complete FASTA")
    print(f"   streaming {coding} ({coding.stat().st_size / 1073741824:.2f} GB), one pass")
    hits, read = scan(coding, wanted)
    print(f"   training coding sequences read: {read}\n   matching training sequences: {sum(hits.values())}")
    for (species, label), n in sorted(hits.items(), key=lambda kv: -kv[1])[:15]:
        print(f"     {species:34s} <- {label}  x{n}")
    if len(hits) > 15:
        print(f"     ... {len(hits) - 15} more pairs, see the report")
    if args.report:
        write_report(hits, read, wanted, args.report)
        print(f"   wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
