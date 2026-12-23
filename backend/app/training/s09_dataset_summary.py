"""Step 9 — count what the datasets hold, and write the counts to a text file.

The data section of the paper quotes four different units of the same collection: sequences, genome
assemblies, strain designations and binomial species. They are easy to confuse — an earlier draft
reported a strain count as an assembly count — so every figure it quotes is recomputed here from the
files themselves and written out with the file each number came from. Nothing is estimated.

The units, from coarse to fine:

- **binomial species** (``Escherichia_coli``) is the unit the training split groups by.
- **strain designation** (``Escherichia_coli_str_k_12_substr_mg1655``) names an isolate. One strain
  can be sequenced more than once, so this is not an assembly count.
- **genome assembly** (``..._gca_000005845``) is one Ensembl record, and one downloaded FASTA.
- **sequence** is one record inside a FASTA.

Two stages of the pipeline can be summarised. Point ``--ncrna`` and ``--coding`` at the FASTA that
train the model to describe the data as used. Point ``--dir`` at a folder holding one FASTA per
assembly, as the download leaves it, to describe the data as downloaded: there the counts come from
the file names alone, so a folder of several GB is summarised in a moment.

``--check-gca`` answers a different question: are these accessions present at all. It is how the
claim that no archaeal sequence reaches the training data is verified rather than asserted.

Run it from ``backend/``::

    python -m app.training.s09_dataset_summary
    python -m app.training.s09_dataset_summary --dir /path/to/CDS/fasta --check-gca archaea_gca.txt
"""
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Set

try:
    from app.training.modules.dataset import assembly_from_header, binomial, is_excluded, read_exclusions
    from app.training.modules.steps import (DATA, RUNS, banner, need_file, require_backend_cwd,
                                            stamp, step_dir)
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s09_dataset_summary\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s09"

#: The accession inside an assembly label. Ensembl writes it lowercase in a file name
#: (``_gca_000005845``) and uppercase in its species table (``GCA_000005845.1``).
GCA_RE = re.compile(r"_gca_(\d+)", re.IGNORECASE)

#: Width of the label column in the report, so the numbers line up under each other.
_PAD = 30


def strain_from_label(label: str) -> Optional[str]:
    """Strain designation of an assembly label: everything before its ``_gca_`` accession.

    ``Bacillus_subtilis_subsp_natto_best195_gca_000009045`` gives
    ``Bacillus_subtilis_subsp_natto_best195``. No part of training uses this unit — it is reported
    only because the manuscript quotes it, and because quoting it as an assembly count is the
    mistake this step exists to prevent.
    """
    if not label:
        return None
    return GCA_RE.split(label)[0] or None


def gca_from_label(label: str) -> Optional[str]:
    """Bare accession digits of an assembly label, for comparing against a list of accessions."""
    found = GCA_RE.search(label or "")
    return found.group(1) if found else None


def label_from_filename(name: str) -> str:
    """Assembly label of a downloaded file name, which is the header's label plus the Ensembl suffix.

    ``Escherichia_coli_gca_000005845.ASM584v2.cds.all.fa`` gives
    ``Escherichia_coli_gca_000005845``: everything up to the assembly name.
    """
    return name.split(".", 1)[0].strip()


class Tally:
    """The four units counted over one source, plus what a declared exclusion would remove."""

    def __init__(self, source: str, kind: str):
        self.source = source
        self.kind = kind
        self.records = 0
        self.excluded = 0
        self.unparsed = 0
        self.assemblies: Set[str] = set()
        self.strains: Set[str] = set()
        self.species: Set[str] = set()
        self.accessions: Set[str] = set()

    def add_label(self, label: Optional[str]) -> None:
        self.records += 1
        if not label:
            self.unparsed += 1
            return
        self.assemblies.add(label)
        strain = strain_from_label(label)
        if strain:
            self.strains.add(strain)
        species = binomial(label)
        if species:
            self.species.add(species)
        accession = gca_from_label(label)
        if accession:
            self.accessions.add(accession)

    def lines(self) -> List[str]:
        out = [f"{self.kind}: {self.source}"]
        label = "files" if self.kind == "FOLDER" else "sequences"
        out.append(_row(label, self.records))
        if self.excluded:
            out.append(_row("dropped by the exclusions", self.excluded))
            out.append(_row("remaining", self.records - self.excluded))
        if self.unparsed:
            out.append(_row("without a readable label", self.unparsed))
        out.append(_row("genome assemblies", len(self.assemblies)))
        out.append(_row("strain designations", len(self.strains)))
        out.append(_row("binomial species", len(self.species)))
        return out


def _row(label: str, value: int) -> str:
    return f"  {label:<{_PAD}} {value:>12,}"


def iter_headers(path: Path) -> Iterable[str]:
    """Yield each record's header, reading only the ``>`` lines.

    One pass and no memory beyond a line, because the complete coding FASTA is several GB.
    """
    with open(path, "rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                yield line[1:].decode("utf-8", "replace").strip()


def tally_fasta(path: Path, exclude: frozenset = frozenset()) -> Tally:
    """Count one FASTA. ``exclude`` is counted, not applied: the report says what it would remove."""
    tally = Tally(str(path), "FASTA")
    for header in iter_headers(path):
        label = assembly_from_header(header)
        tally.add_label(label)
        if exclude and is_excluded(label, exclude):
            tally.excluded += 1
    return tally


def tally_folder(path: Path, suffixes: tuple = (".fa", ".fasta")) -> Tally:
    """Count a folder holding one FASTA per assembly, from the file names alone."""
    if not path.is_dir():
        raise SystemExit(f"Missing folder: {path} — --dir takes a folder of per-assembly FASTA")
    tally = Tally(str(path), "FOLDER")
    for entry in sorted(path.iterdir()):
        if entry.is_file() and entry.name.lower().endswith(suffixes):
            tally.add_label(label_from_filename(entry.name))
    return tally


def combined_lines(tallies: List[Tally], kind: str, title: str) -> List[str]:
    """The same units over the sources of one kind at once, plus the overlap between two of them.

    A species or an assembly can appear in one class and not the other, so the union is not the sum
    and the paper cannot add the per-class figures together.

    Kinds are never mixed. A folder of downloads and the FASTA built from it describe the same
    collection at two different stages, so uniting them would answer no question and would read as a
    count of the data actually used, which it is not.
    """
    group = [t for t in tallies if t.kind == kind]
    if len(group) < 2:
        return []
    out = [title, _row("sequences" if kind == "FASTA" else "files", sum(t.records for t in group))]
    for name, attr in (("genome assemblies", "assemblies"), ("strain designations", "strains"),
                       ("binomial species", "species")):
        union: Set[str] = set()
        for tally in group:
            union |= getattr(tally, attr)
        out.append(_row(name, len(union)))
    if len(group) == 2:
        first, second = group
        out.append(_row("species in both", len(first.species & second.species)))
        out.append(_row("assemblies in both", len(first.assemblies & second.assemblies)))
    return out


def read_accessions(path: Path) -> Set[str]:
    """Accession digits listed in a file, one per line, with or without the ``GCA_`` prefix.

    Only the first run of digits is taken, so ``GCA_000004.1`` and ``gca_000004`` are the same
    accession: the version suffix Ensembl's species table carries is not part of the identity.
    """
    found = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.split("#", 1)[0].strip()
        digits = re.search(r"(\d+)", text) if text else None
        if digits:
            found.add(digits.group(1))
    return found


def check_lines(path: Path, tallies: List[Tally]) -> List[str]:
    """How many of the listed accessions each source actually contains."""
    wanted = read_accessions(path)
    out = [f"ACCESSIONS CHECKED: {path}", _row("accessions listed", len(wanted))]
    for tally in tallies:
        hits = wanted & tally.accessions
        out.append(_row(f"present in {Path(tally.source).stem}", len(hits)))
        for accession in sorted(hits)[:10]:
            out.append(f"      gca_{accession}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Count the datasets and write the counts to a text file.")
    parser.add_argument("--ncrna", default=str(DATA / "ncRNA.fasta"))
    parser.add_argument("--coding", default=str(DATA / "cRNA_full.fasta"))
    parser.add_argument("--dir", action="append", default=[], metavar="PATH",
                        help="folder with one FASTA per assembly, counted from file names; repeatable")
    parser.add_argument("--exclude-file", default=str(DATA / "excluded_assemblies.txt"),
                        help="assemblies declared out of training; counted, not applied")
    parser.add_argument("--check-gca", metavar="PATH",
                        help="file of GCA accessions to look for in every source")
    parser.add_argument("--no-fasta", action="store_true",
                        help="summarise only the folders given with --dir")
    parser.add_argument("--run", help="a run folder, to keep the report with that run's other "
                                      "output in <run>/s09/")
    parser.add_argument("--out", help="where to write the report (default: <run>/s09/, or runs/dataset_summary_<stamp>.txt)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "dataset summary")

    exclude = frozenset()
    exclude_path = Path(args.exclude_file)
    if exclude_path.exists():
        exclude = frozenset(read_exclusions(exclude_path))

    tallies: List[Tally] = []
    if not args.no_fasta:
        for path in (Path(args.ncrna), Path(args.coding)):
            need_file(path, "pass --ncrna/--coding, or --no-fasta to summarise only folders")
            print(f"reading {path} ...")
            tallies.append(tally_fasta(path, exclude))
    for folder in args.dir:
        path = Path(folder)
        print(f"reading {path} ...")
        tallies.append(tally_folder(path))

    if not tallies:
        parser.error("nothing to summarise: give --ncrna/--coding or --dir")

    report: List[str] = ["CRAB dataset summary",
                         f"written {datetime.now().strftime('%Y-%m-%d %H:%M')}"]
    if exclude:
        report.append(f"exclusions declared in {exclude_path}: {', '.join(sorted(exclude))}")
    report.append("")
    for tally in tallies:
        report += tally.lines() + [""]
    for kind, title in (("FASTA", "ALL FASTA TOGETHER"), ("FOLDER", "ALL FOLDERS TOGETHER")):
        section = combined_lines(tallies, kind, title)
        if section:
            report += section + [""]
    if args.check_gca:
        report += check_lines(need_file(Path(args.check_gca)), tallies) + [""]

    if args.out:
        out = Path(args.out)
    elif args.run:
        out = step_dir(Path(args.run), STEP) / "dataset_summary.txt"
    else:
        out = RUNS / f"dataset_summary_{stamp()}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
