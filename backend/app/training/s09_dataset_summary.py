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

A declared exclusion is counted, not applied: the source FASTA is described as it is, and the report
says what the exclusion would remove. Because the paper quotes both sides, every unit is printed
twice when an exclusion is declared — over the whole file, and ``remaining`` over the records that
actually train. An exclusion names an assembly, so a species that keeps other assemblies survives
while its assembly and strain counts fall; quoting a unit without saying which side it is on is the
mistake this step exists to prevent.

Two stages of the pipeline can be summarised. Point ``--ncrna`` and ``--coding`` at the FASTA that
train the model to describe the data as used. Point ``--dir`` at a folder holding one FASTA per
assembly, as the download leaves it, to describe the data as downloaded: there the counts come from
the file names alone, so a folder of several GB is summarised in a moment.

``--check-gca`` answers a different question: are these accessions present at all. It is how the
claim that no archaeal sequence reaches the training data is verified rather than asserted.

``--clstr`` summarises the CD-HIT reports of the redundancy reduction that built those FASTA, which
happened before this project started and is documented only by those reports. A ``.clstr`` lists
every input sequence under the cluster it fell into, so it carries the input count, the number of
clusters and the representative kept per cluster -- that is, the step's before and after. Pass
``--clstr-genus`` to subtotal the genera that were discarded between the two clustering passes: the
remainder it leaves is what entered the pooled pass, so the report itself shows the chain closing
instead of asserting it.

Run it from ``backend/``::

    python -m app.training.s09_dataset_summary
    python -m app.training.s09_dataset_summary --dir /path/to/CDS/fasta --check-gca archaea_gca.txt
    python -m app.training.s09_dataset_summary --no-fasta \\
        --clstr app/training/datasets/clustering/ncrna/per_species \\
        --clstr app/training/datasets/clustering/ncrna/ncrnas_final.fasta.clstr \\
        --clstr-genus archaeoglobus --clstr-genus methanosarcina --clstr-genus pyrococcus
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
        # The same three units over the records a declared exclusion leaves behind. Counted
        # separately because an exclusion names an assembly, so a strain or a species can lose one
        # assembly and keep others: the survivors cannot be derived by subtracting one.
        self.kept_assemblies: Set[str] = set()
        self.kept_strains: Set[str] = set()
        self.kept_species: Set[str] = set()

    def add_label(self, label: Optional[str], excluded: bool = False) -> None:
        self.records += 1
        if excluded:
            self.excluded += 1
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
        if not excluded:
            self.kept_assemblies.add(label)
            if strain:
                self.kept_strains.add(strain)
            if species:
                self.kept_species.add(species)

    def units(self) -> List[tuple]:
        """Each unit as ``(name, over every record, over the records that remain)``."""
        return [("genome assemblies", self.assemblies, self.kept_assemblies),
                ("strain designations", self.strains, self.kept_strains),
                ("binomial species", self.species, self.kept_species)]

    def lines(self) -> List[str]:
        out = [f"{self.kind}: {self.source}"]
        label = "files" if self.kind == "FOLDER" else "sequences"
        out.append(_row(label, self.records))
        if self.excluded:
            out.append(_row("dropped by the exclusions", self.excluded))
            out.append(_row("remaining", self.records - self.excluded))
        if self.unparsed:
            out.append(_row("without a readable label", self.unparsed))
        for name, every, kept in self.units():
            out.append(_row(name, len(every)))
            # The sequence rows above are already net of the exclusion, so without this the block
            # would carry two numbers from either side of the same filter and say which for neither.
            if self.excluded:
                out.append(_row(f"{name} remaining", len(kept)))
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
    """Count one FASTA. ``exclude`` is counted, not applied: the report says what it would remove.

    Every unit is counted twice, over the whole file and over what the exclusion leaves, because the
    paper quotes both: the collection as downloaded and the records that actually train.
    """
    tally = Tally(str(path), "FASTA")
    for header in iter_headers(path):
        label = assembly_from_header(header)
        tally.add_label(label, excluded=bool(exclude) and is_excluded(label, exclude))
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
    records = sum(t.records for t in group)
    dropped = sum(t.excluded for t in group)
    out = [title, _row("sequences" if kind == "FASTA" else "files", records)]
    # Without these the total would be the only figure in the report on the wrong side of the
    # exclusion, sitting under per-file blocks that each end at a remaining.
    if dropped:
        out.append(_row("dropped by the exclusions", dropped))
        out.append(_row("remaining", records - dropped))
    for name, attr, kept_attr in (("genome assemblies", "assemblies", "kept_assemblies"),
                                  ("strain designations", "strains", "kept_strains"),
                                  ("binomial species", "species", "kept_species")):
        union: Set[str] = set()
        kept_union: Set[str] = set()
        for tally in group:
            union |= getattr(tally, attr)
            kept_union |= getattr(tally, kept_attr)
        out.append(_row(name, len(union)))
        if dropped:
            out.append(_row(f"{name} remaining", len(kept_union)))
    if len(group) == 2:
        first, second = group
        out.append(_row("species in both", len(first.species & second.species)))
        out.append(_row("assemblies in both", len(first.assemblies & second.assemblies)))
    return out


class ClstrTally:
    """Input, clusters and representatives recorded by one or more CD-HIT ``.clstr`` reports.

    A report names no parameter and no version, so this counts only what it does record. The
    representative of a cluster is the member line ending in ``*``; every other member line is a
    sequence that was collapsed into it.
    """

    def __init__(self, source: str):
        self.source = source
        self.reports = 0
        self.clusters = 0
        self.sequences = 0
        self.representatives = 0

    def add(self, path: Path) -> None:
        clusters = sequences = representatives = 0
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith(">Cluster"):
                    clusters += 1
                elif line.strip():
                    sequences += 1
                    if line.rstrip().endswith("*"):
                        representatives += 1
        self.reports += 1
        self.clusters += clusters
        self.sequences += sequences
        self.representatives += representatives

    def lines(self, label: str = "") -> List[str]:
        out = [f"CD-HIT reports: {label or self.source}"] if label != "-" else []
        out += [_row("reports read", self.reports),
                _row("input sequences", self.sequences),
                _row("clusters", self.clusters),
                _row("representatives kept", self.representatives)]
        return out


def is_clstr_of_genus(path: Path, genera: Set[str]) -> bool:
    """Whether a per-species report belongs to one of ``genera``, by the file name's first token."""
    return path.name.split("_", 1)[0].lower() in genera


def clstr_lines(paths: List[Path], genera: Set[str]) -> List[str]:
    """Report one CD-HIT source, with the subtotal of ``genera`` and the remainder beside it.

    The remainder is the point of the subtotal: when genera were discarded between two clustering
    passes, the representatives left here must equal the input of the next pass.
    """
    report: List[str] = []
    for given in paths:
        reports = sorted(given.glob("*.clstr")) if given.is_dir() else [given]
        if not reports:
            report += [f"CD-HIT reports: {given}", _row("reports read", 0), ""]
            continue
        total = ClstrTally(str(given))
        listed = ClstrTally("listed genera")
        rest = ClstrTally("remainder")
        for path in reports:
            total.add(path)
            (listed if genera and is_clstr_of_genus(path, genera) else rest).add(path)
        report += total.lines()
        if genera and listed.reports:
            report.append(f"  of {', '.join(sorted(genera))}")
            report += ["  " + line for line in listed.lines("-")]
            report.append("  leaving")
            report += ["  " + line for line in rest.lines("-")]
        report.append("")
    return report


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
    parser.add_argument("--clstr", action="append", default=[], metavar="PATH",
                        help="a CD-HIT .clstr report, or a folder of them; repeatable")
    parser.add_argument("--clstr-genus", action="append", default=[], metavar="NAME",
                        help="subtotal the per-species reports of this genus, and the remainder "
                             "beside it; repeatable")
    parser.add_argument("--no-fasta", action="store_true",
                        help="summarise only the folders given with --dir or the reports given "
                             "with --clstr")
    parser.add_argument("--run", help="a run folder, to keep the report with that run's other "
                                      "output in <run>/s09_dataset_summary/")
    parser.add_argument("--out", help="where to write the report (default: <run>/s09_dataset_summary/, or runs/dataset_summary_<stamp>.txt)")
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

    clstr_paths = [need_file(Path(p), "a .clstr report, or a folder of them") if not Path(p).is_dir()
                   else Path(p) for p in args.clstr]
    if not tallies and not clstr_paths:
        parser.error("nothing to summarise: give --ncrna/--coding, --dir or --clstr")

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
    if clstr_paths:
        for path in clstr_paths:
            print(f"reading {path} ...")
        report += clstr_lines(clstr_paths, {g.lower() for g in args.clstr_genus})

    if args.out:
        out = Path(args.out)
    elif args.run:
        out = step_dir(Path(args.run), __file__) / "dataset_summary.txt"
    else:
        out = RUNS / f"dataset_summary_{stamp()}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
