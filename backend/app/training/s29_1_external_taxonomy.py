"""Step 29.1 — the lineage of each external species, so the dispersion can be read by phylum.

``species_taxonomy.csv`` covers the training species only, and 22 of the 35 external species are
not among them: without their lineage, the one thing the external set is good for — showing how
the model behaves on a phylum it was never trained on — cannot be stated. This step resolves them
and writes ``datasets/external_taxonomy.csv``, which ``s29_species_dispersion`` reads.

**How a species is resolved.** Its Ensembl assembly label carries the GCA accession, and Ensembl's
own species table gives the NCBI taxid of that assembly; both files are already here, so the
mapping is local and exact. Only the lineage of those taxids is fetched, from NCBI Taxonomy.

**Two sources, same columns.** With ``--taxdump`` the lineages come from a local
``rankedlineage.dmp``, as ``s16_taxonomy_figure`` reads it, and nothing leaves the machine. Without
it, and only with ``--online``, the 35 taxids are sent to NCBI's E-utilities in one request. The
meta file records which source was used and when, so the table can be rebuilt and checked.

Run it from ``backend/``::

    python -m app.training.s29_1_external_taxonomy --taxdump ~/taxdump   # offline, preferred
    python -m app.training.s29_1_external_taxonomy --online             # one request to NCBI
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

try:
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    raise SystemExit(
        "s29_1: run it from backend/ as a module: python -m app.training.s29_1_external_taxonomy"
    ) from exc

STEP = "s29.1"

DATA = Path("app/training/datasets")

#: NCBI Taxonomy, used only when no local dump is given and ``--online`` is passed.
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

RANKS = ("phylum", "class", "order", "family", "genus")

#: Column of each rank in ``rankedlineage.dmp``, as s16 reads it.
_DUMP_FIELD = {"genus": 3, "family": 4, "order": 5, "class": 6, "phylum": 7}


def accession(label: str) -> str | None:
    """Digits of the GCA accession in an Ensembl assembly label."""
    found = re.search(r"gca[_]?(\d+)", label.lower())
    return found.group(1) if found else None


def taxid_by_accession(species_table: Path) -> dict:
    """NCBI taxid of every assembly in Ensembl's species table, by GCA number."""
    mapping = {}
    with species_table.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 5:
                found = re.search(r"GCA_(\d+)", fields[5])
                if found:
                    mapping[found.group(1)] = fields[3]
    return mapping


def external_species(run: Path) -> list:
    """``(species, assembly)`` of every species the external validation scored."""
    path = need_file(run / "s07_validate_external" / "external_validation.csv",
                     "s07_validate_external writes it")
    with path.open(encoding="utf-8") as handle:
        return [(row["species"], row["assembly"]) for row in csv.DictReader(handle)]


def lineages_from_dump(taxdump: Path, taxids: set) -> dict:
    """The ranked lineage of each taxid, read from a local NCBI dump."""
    path = need_file(Path(taxdump) / "rankedlineage.dmp")
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = [part.strip() for part in line.split("|")]
            if fields and fields[0] in taxids:
                found[fields[0]] = {rank: fields[column] for rank, column in _DUMP_FIELD.items()}
    return found


def lineages_from_ncbi(taxids: list) -> dict:
    """The ranked lineage of each taxid, from one request to NCBI Taxonomy.

    The request carries nothing but the taxids: no identifier of this project or its author.
    """
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    query = urllib.parse.urlencode({"db": "taxonomy", "id": ",".join(taxids), "retmode": "xml"})
    request = urllib.request.Request(f"{EUTILS}?{query}", headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed https URL
        document = ET.fromstring(response.read())
    found = {}
    for taxon in document.findall("Taxon"):
        taxid = taxon.findtext("TaxId")
        ranks = {node.findtext("Rank"): node.findtext("ScientificName")
                 for node in taxon.findall("./LineageEx/Taxon")}
        ranks[taxon.findtext("Rank")] = taxon.findtext("ScientificName")
        found[taxid] = {rank: ranks.get(rank, "") for rank in RANKS}
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="run whose external set to resolve (default: the newest full one)")
    parser.add_argument("--taxdump", type=Path, help="folder with NCBI's rankedlineage.dmp (offline)")
    parser.add_argument("--online", action="store_true",
                        help="ask NCBI Taxonomy for the lineages when no dump is given")
    parser.add_argument("--species-table", type=Path, default=DATA / "species_EnsemblBacteria.txt")
    parser.add_argument("--out", type=Path, default=DATA / "external_taxonomy.csv")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "lineage of the external species")

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]

    species = external_species(run)
    taxids = taxid_by_accession(need_file(args.species_table))
    resolved, missing = {}, []
    for name, assembly in species:
        number = accession(assembly)
        taxid = taxids.get(number) if number else None
        if taxid:
            resolved[name] = taxid
        else:
            missing.append(name)
    if missing:
        raise SystemExit(f"{STEP}: no taxid for {', '.join(missing)}; their assemblies are not in "
                         f"{args.species_table}")

    wanted = sorted(set(resolved.values()))
    if args.taxdump:
        lineages = lineages_from_dump(args.taxdump, set(wanted))
        source = {"source": "NCBI Taxonomy, rankedlineage.dmp", "dump": str(args.taxdump)}
    elif args.online:
        lineages = lineages_from_ncbi(wanted)
        source = {"source": "NCBI Taxonomy, E-utilities efetch", "url": EUTILS}
    else:
        raise SystemExit(f"{STEP}: give --taxdump <folder> to resolve offline, or --online to ask NCBI")

    unresolved = [name for name, taxid in resolved.items() if taxid not in lineages]
    if unresolved:
        raise SystemExit(f"{STEP}: the source returned no lineage for {', '.join(sorted(unresolved))}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["species", *RANKS, "taxid", "resolved_by"])
        for name, taxid in sorted(resolved.items()):
            lineage = lineages[taxid]
            writer.writerow([name, *(lineage.get(rank, "") for rank in RANKS), taxid, "assembly"])
    meta = {
        "step": STEP,
        "run": str(run),
        "species": len(resolved),
        "taxids": len(wanted),
        "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "species_table": str(args.species_table),
        **source,
    }
    meta_path = Path(f"{args.out}.meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    phyla = sorted({lineages[taxid]["phylum"] for taxid in resolved.values()})
    print(f"\n   {len(resolved)} species, {len(wanted)} taxids, {len(phyla)} phyla")
    print(f"   {', '.join(phyla)}")
    print(f"\n{STEP}: {args.out}\n{STEP}: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
