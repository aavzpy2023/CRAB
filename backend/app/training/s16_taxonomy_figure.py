"""Step 16: draw the taxonomy of the training species, with what each phylum contributes.

A circular tree of every species the run was trained on, closed by a ring coloured by phylum, and
beside it the species, ncRNA and coding sequences of each phylum. The counts are read from the run's
own ``species_counts.csv``, after exclusions and rejected records, so the figure cannot disagree
with the model it describes.

**It is a taxonomy, not a phylogeny.** The levels are NCBI's ranks and every species sits at the
same radius: no branch length was estimated, so there is no scale bar and the caption must say so.

The lineage comes from NCBI through the ``taxonomy_id`` Ensembl publishes for each assembly, never
from the genus in the name, because names lie: ``[Flavobacterium] thermophilum`` is a Bacillota.
Resolving it needs NCBI's ``rankedlineage.dmp`` and ``merged.dmp`` (from ``new_taxdump.tar.gz``,
180 MB compressed), so it is done once and leaves ``datasets/species_taxonomy.csv``, which is
versioned. That is what lets ``s00_run_all`` end by drawing this figure with nobody watching: a new
run brings its own counts and finds the lineages already there. Only a species the table does not
hold needs the dump again, and then the step stops and names it.

Run it from ``backend/``::

    python -m app.training.s16_taxonomy_figure                   # draw the newest full run
    python -m app.training.s16_taxonomy_figure --taxdump DIR     # resolve the lineages first
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.dataset import assembly_from_header, binomial, sha256_file
    from app.training.modules.steps import DATA, banner, finished_runs, need_file, require_backend_cwd, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s16_taxonomy_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s16"

#: Outermost last. Each rank is one circle of the tree; the species is the tip.
RANKS = ("phylum", "class", "order", "family", "genus")

#: Field of each rank in ``rankedlineage.dmp``.
_DUMP_FIELD = {"genus": 3, "family": 4, "order": 5, "class": 6, "phylum": 7}

#: Fixed per phylum, not by position, so a phylum keeps its colour if the data change. Okabe-Ito.
PHYLUM_COLOURS = {
    "Pseudomonadota": "#CC79A7",
    "Bacillota": "#56B4E9",
    "Actinomycetota": "#E69F00",
    "Cyanobacteriota": "#0072B2",
    "Bacteroidota": "#009E73",
    "Chloroflexota": "#F0E442",
    "Deferribacterota": "#D55E00",
    "Thermodesulfobacteriota": "#000000",
}


class Tree(NamedTuple):
    """Line work of the tree in polar coordinates: angles in radians, radii in ranks."""

    spokes: List[Tuple[float, float, float]]  # angle, inner radius, outer radius
    arcs: List[Tuple[float, float, float]]  # radius, first angle, last angle


def accession_number(label: str) -> Optional[str]:
    """Digits of the GCA in an assembly label; the version is left out, as Ensembl's labels do."""
    head, found, tail = label.lower().rpartition("gca_")
    digits = tail.split(".", 1)[0]
    return digits if found and digits.isdigit() else None


def read_species_table(path: Path):
    """``(taxid per GCA number, taxids per species)`` of Ensembl's species table."""
    import pandas as pd

    table = pd.read_csv(path, sep="\t", index_col=False, dtype=str, quoting=3)
    by_accession: Dict[str, str] = {}
    by_species: Dict[str, Counter] = defaultdict(Counter)
    for label, accession, taxid in zip(table["species"], table["assembly_accession"], table["taxonomy_id"]):
        number = accession_number(accession) if isinstance(accession, str) else None
        if number:
            by_accession[number] = taxid
        by_species[binomial(label.split("_gca_", 1)[0])][taxid] += 1
    return by_accession, by_species


def species_taxids(species: Iterable[str], fastas: Iterable[Path], species_table: Path) -> Dict[str, Tuple[Counter, str]]:
    """Taxids of every species and how they were found.

    ``assembly``: from the assemblies whose sequences are in the FASTA. ``species table``: from every
    Ensembl assembly of that name, for the species whose sequences are only in the full coding FASTA.
    """
    by_accession, by_species = read_species_table(species_table)
    assemblies = set()
    for fasta in fastas:
        with open(fasta, encoding="utf-8") as handle:
            assemblies.update(assembly_from_header(line[1:]) for line in handle if line.startswith(">"))
    seen: Dict[str, Counter] = defaultdict(Counter)
    for label in filter(None, assemblies):
        taxid = by_accession.get(accession_number(label) or "")
        if taxid:
            seen[binomial(label.split("_gca_", 1)[0])][taxid] += 1
    found = {}
    for name in species:
        if name in seen:
            found[name] = (seen[name], "assembly")
        elif name in by_species:
            found[name] = (by_species[name], "species table")
        else:
            raise SystemExit(f"{name} is in no assembly of {species_table}")
    return found


def read_lineages(taxdump: Path, taxids: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """Lineage of each taxid, following the ids NCBI has merged since the release."""
    merged = {}
    with open(need_file(taxdump / "merged.dmp"), encoding="utf-8") as handle:
        for line in handle:
            old, new = line.split("|")[:2]
            merged[old.strip()] = new.strip()
    current = {taxid: merged.get(taxid, taxid) for taxid in taxids}
    wanted = set(current.values())
    lineages = {}
    with open(need_file(taxdump / "rankedlineage.dmp"), encoding="utf-8") as handle:
        for line in handle:
            if line.split("\t", 1)[0] in wanted:
                fields = [field.strip() for field in line.split("|")]
                lineages[fields[0]] = {rank: fields[at] for rank, at in _DUMP_FIELD.items()}
    missing = sorted(taxid for taxid, now in current.items() if now not in lineages)
    if missing:
        raise SystemExit(f"NCBI's taxonomy has no lineage for {len(missing)} taxids: {missing[:10]}")
    return {taxid: lineages[now] for taxid, now in current.items()}


def resolve_taxonomy(taxids: Dict[str, Tuple[Counter, str]], lineages: Dict[str, Dict[str, str]]):
    """One row per species with its lineage.

    A species name can cover several taxids (its strains, or the isolates of a ``Genus_sp``); the
    lineage carried by most assemblies is used, because the species group is the unit of the split and
    of every count, and is not divided here. ``other_phyla`` names the phyla that vote left out.
    """
    import pandas as pd

    rows = []
    for name, (found, how) in sorted(taxids.items()):
        votes: Counter = Counter()
        for taxid, n in sorted(found.items()):
            votes[tuple(lineages[taxid][rank] for rank in RANKS)] += n
        lineage = votes.most_common(1)[0][0]
        if not lineage[0]:
            raise SystemExit(f"{name} has no phylum in NCBI's taxonomy")
        others = sorted({vote[0] for vote in votes} - {lineage[0]})
        rows.append({"species": name, **dict(zip(RANKS, lineage)),
                     "resolved_by": how, "other_phyla": ";".join(others)})
    return pd.DataFrame(rows)


def with_counts(lineages, counts):
    """The run's species, each with its lineage and its sequences; a species without one is refused."""
    missing = sorted(set(counts["group"]) - set(lineages["species"]))
    if missing:
        raise SystemExit(
            f"{len(missing)} species of this run have no saved lineage: {', '.join(missing[:5])}\n"
            "Unpack https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/new_taxdump/new_taxdump.tar.gz and run\n"
            "    python -m app.training.s16_taxonomy_figure --taxdump DIR")
    return lineages.merge(counts[["group", "n_ncRNA", "n_coding"]], left_on="species",
                          right_on="group", validate="one_to_one").drop(columns="group")


def phylum_counts(taxonomy):
    """Species and sequences per phylum, largest first."""
    summary = taxonomy.groupby("phylum").agg(
        n_species=("species", "size"), n_ncRNA=("n_ncRNA", "sum"), n_coding=("n_coding", "sum"))
    return summary.sort_values(["n_species", "n_ncRNA"], ascending=False).reset_index()


def order_tips(taxonomy, phyla: List[str]):
    """Species in drawing order: by phylum as listed, then grouped rank by rank."""
    position = {phylum: i for i, phylum in enumerate(phyla)}
    keyed = taxonomy.assign(_phylum=taxonomy["phylum"].map(position))
    return keyed.sort_values(["_phylum", *RANKS[1:], "species"]).drop(columns="_phylum").reset_index(drop=True)


def layout(tips) -> Tree:
    """Place the tree: tips evenly round the circle, each node midway between its outer children.

    A rank NCBI leaves empty makes no node; its children hang from the rank above.
    """
    import math

    step = 2 * math.pi / len(tips)
    tip_radius = len(RANKS) + 1
    spokes: List[Tuple[float, float, float]] = []
    arcs: List[Tuple[float, float, float]] = []

    def place(rows: List[Tuple[int, Tuple[str, ...]]], depth: int, radius: int) -> float:
        """Draw what hangs from one node and return the node's angle."""
        children: List[Tuple[float, int]] = []
        groups: Dict[str, List[Tuple[int, Tuple[str, ...]]]] = defaultdict(list)
        for row in rows:
            groups[row[1][depth] if depth < len(RANKS) else ""].append(row)
        for taxon, members in groups.items():
            if depth >= len(RANKS):
                children.extend((index * step, tip_radius) for index, _ in members)
            elif taxon:
                children.append((place(members, depth + 1, depth + 1), depth + 1))
            else:
                children.extend(unranked(members, depth + 1))
        angles = [angle for angle, _ in children]
        spokes.extend((angle, radius, outer) for angle, outer in children)
        if len(angles) > 1 and radius:
            arcs.append((radius, min(angles), max(angles)))
        return (min(angles) + max(angles)) / 2

    def unranked(rows, depth: int) -> List[Tuple[float, int]]:
        """Children of rows whose rank at ``depth - 1`` is empty, looked for one rank further out."""
        if depth >= len(RANKS):
            return [(index * step, tip_radius) for index, _ in rows]
        found: List[Tuple[float, int]] = []
        groups: Dict[str, List[Tuple[int, Tuple[str, ...]]]] = defaultdict(list)
        for row in rows:
            groups[row[1][depth]].append(row)
        for taxon, members in groups.items():
            found.extend([(place(members, depth + 1, depth + 1), depth + 1)] if taxon
                         else unranked(members, depth + 1))
        return found

    place(list(enumerate(tips[list(RANKS)].itertuples(index=False, name=None))), 0, 0)
    return Tree(spokes, arcs)


def draw_tree(ax, tips) -> None:
    """The tree and its phylum ring, on plain axes so that the PDF stays a few hundred paths."""
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Wedge

    tree = layout(tips)
    start = np.pi / 2

    def xy(angle, radius):
        return np.column_stack([radius * np.cos(start - angle), radius * np.sin(start - angle)])

    lines = [xy(np.array([a, a]), np.array([r0, r1])) for a, r0, r1 in tree.spokes]
    lines += [xy(np.linspace(a0, a1, max(2, int((a1 - a0) * 60))), r) for r, a0, a1 in tree.arcs]
    ax.add_collection(LineCollection(lines, colors="0.25", linewidths=0.3, capstyle="round"))

    inner, outer = len(RANKS) + 1.12, len(RANKS) + 1.42
    step = 360 / len(tips)
    first = 0
    for phylum, size in tips.groupby("phylum", sort=False).size().items():
        lead = 90 - (first - 0.5) * step
        ax.add_patch(Wedge((0, 0), outer, lead - size * step, lead, width=outer - inner,
                           facecolor=PHYLUM_COLOURS[phylum], linewidth=0))
        first += size
    ax.set(xlim=(-outer, outer), ylim=(-outer, outer), aspect="equal")
    ax.axis("off")


def draw_key(ax, summary) -> None:
    """The phyla as a small table: a swatch, the name and the three counts."""
    from matplotlib.patches import Rectangle

    columns = ((0.60, "Species", "n_species"), (0.78, "ncRNA", "n_ncRNA"), (1.0, "CDS", "n_coding"))
    n = len(summary)
    ax.set(xlim=(0, 1), ylim=(n + 1.6, -1.2))
    ax.axis("off")
    ax.text(0, -0.2, "Phylum", weight="bold", va="center")
    for x, title, _ in columns:
        ax.text(x, -0.2, title, weight="bold", ha="right", va="center")
    for y, row in enumerate(summary.itertuples(index=False), start=1):
        ax.add_patch(Rectangle((0, y - 0.32), 0.035, 0.64, facecolor=PHYLUM_COLOURS[row.phylum], linewidth=0))
        ax.text(0.055, y, row.phylum, va="center")
        for x, _, field in columns:
            ax.text(x, y, f"{getattr(row, field):,}", ha="right", va="center")
    ax.plot([0, 1], [n + 0.55] * 2, color="0.25", linewidth=0.5)
    ax.text(0.055, n + 1.1, "Total", va="center")
    for x, _, field in columns:
        ax.text(x, n + 1.1, f"{summary[field].sum():,}", ha="right", va="center")


def figure_taxonomy(taxonomy, out: Path, sources: List[str], venue: str) -> Path:
    summary = phylum_counts(taxonomy)
    unknown = sorted(set(summary["phylum"]) - set(PHYLUM_COLOURS))
    if unknown:
        raise SystemExit(f"no colour declared in PHYLUM_COLOURS for: {', '.join(unknown)}")
    width = ps.width_mm("double", venue)[0]
    fig, (key, tree) = ps.figure(width="double", height_mm=width * 0.58, venue=venue, ncols=2,
                                 gridspec_kw={"width_ratios": (0.42, 0.58)})
    box = key.inset_axes((0, 0.22, 1, 0.56))
    key.axis("off")
    draw_key(box, summary)
    draw_tree(tree, order_tips(taxonomy, list(summary["phylum"])))
    summary.to_csv(out / "phylum_counts.csv", index=False)
    return ps.save(fig, out / "fig_taxonomy.pdf", data=sources,
                   rows=f"{len(taxonomy)} species, {summary['n_ncRNA'].sum():,} ncRNA, "
                        f"{summary['n_coding'].sum():,} CDS", also=["png"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", help="run whose species_counts.csv to draw (default: the newest full one)")
    parser.add_argument("--taxdump", help="folder with NCBI's rankedlineage.dmp and merged.dmp; "
                                          "resolves the lineages again")
    parser.add_argument("--taxonomy", default=str(DATA / "species_taxonomy.csv"),
                        help="the saved lineages (written by --taxdump)")
    parser.add_argument("--fasta", nargs="+", default=[str(DATA / "ncRNA.fasta"),
                                                       str(DATA / "cRNA_sample_seed2027.fasta")],
                        help="FASTA whose headers name the assemblies (only read with --taxdump)")
    parser.add_argument("--out", help="where to write (default: <run>/s16_taxonomy_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "taxonomy of the training species")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH
    import pandas as pd

    if args.run:
        run = Path(args.run)
    else:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    counts_path = need_file(run / "species_counts.csv")
    counts = pd.read_csv(counts_path)
    out = Path(args.out) if args.out else step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    table_path = Path(args.taxonomy)

    if args.taxdump:
        species_table = need_file(DATA / "species_EnsemblBacteria.txt")
        # The species already saved are resolved again too, so the table never mixes two dumps and
        # resolving for a smaller run never drops the species of a larger one.
        saved = set(pd.read_csv(table_path)["species"]) if table_path.is_file() else set()
        taxids = species_taxids(saved | set(counts["group"]), [need_file(Path(f)) for f in args.fasta], species_table)
        dump = Path(args.taxdump)
        lineages = read_lineages(dump, {taxid for found, _ in taxids.values() for taxid in found})
        resolve_taxonomy(taxids, lineages).to_csv(table_path, index=False)
        ranked = dump / "rankedlineage.dmp"
        table_path.with_suffix(".csv.meta.json").write_text(json.dumps({
            "source": "NCBI Taxonomy, new_taxdump",
            "rankedlineage_dated": datetime.fromtimestamp(ranked.stat().st_mtime, timezone.utc).date().isoformat(),
            "rankedlineage_sha256": sha256_file(ranked),
            "assemblies_from": [Path(f).name for f in args.fasta],
        }, indent=2) + "\n", encoding="utf-8")

    lineages_table = pd.read_csv(need_file(table_path, "resolve the lineages once with --taxdump DIR"),
                                 keep_default_na=False)
    taxonomy = with_counts(lineages_table, counts)

    path = figure_taxonomy(taxonomy, out, [str(table_path), str(counts_path)], args.venue)
    print(phylum_counts(taxonomy).to_string(index=False))
    for row in taxonomy[taxonomy["other_phyla"] != ""].itertuples():
        print(f"   {row.species}: drawn as {row.phylum}, but some of its assemblies are {row.other_phyla}")
    print(f"   {path}  (+ .png, + .prov.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
