"""Step 15 — inventory every artefact a published number rests on, and say what becomes of it.

The repository holds the code and the results; it cannot hold the inputs, which are gigabytes. So a
reader who wants to check a number has to be told where the file is, that it is the right file, and
whether to expect it in the Zenodo record or to rebuild it. This step writes that down once, from
the machine it runs on.

Four dispositions, and choosing between them is the point of the inventory:

- ``zenodo`` — an original that nothing can regenerate. A retrieval from Ensembl cannot be repeated
  byte for byte, because a release is replaced; a draw made before the project declared its seed
  cannot be redrawn at all. These go in the record.
- ``repo`` — small enough to be versioned, so it is already published with the code.
- ``rebuilt`` — a step regenerates it from the two above, deterministically. Uploading these would
  inflate the record with gigabytes anyone can remake, and worse, freeze them: a Zenodo record is
  immutable, so a rebuilt file that the code later changes would sit there contradicting the code.
  The row names the step that remakes it instead.
- ``external`` — somebody else's file, cited rather than redistributed. The row carries its size and
  hash so a reader can tell whether their download is the same one.

Two things every row needs and that a path alone does not give. **The host**, because these files
live on three machines and a bare path resolves to nothing on the wrong one. And the **SHA-256**,
because the Zenodo record only proves anything if the file deposited is byte for byte the file that
produced the numbers; this project already hashes for that reason in ``table.csv.meta.json``, in
each figure's ``.prov.json`` and in ``datasets/rfam/MANIFEST.sha256``.

A declared artefact that is absent is recorded as absent, not skipped and not guessed: run the step
on each machine and each one fills in its own view. A folder is summarised by its file count, its
total bytes and a digest of its contents' digests, so the same folder on two machines can be
compared without listing it file by file.

**One inventory per run**, inside the run it describes (user decision, 2026-12-24), so each run
keeps the digests of the data it was made from. Step 0 ends with it. The scoring steps (7 and 10 to
14) come after that, so step 18 writes it again when the run is published: that one is complete, and
is the one the Zenodo record follows.

Run it from ``backend/``::

    python -m app.training.s15_artifact_inventory                # the published run
    python -m app.training.s15_artifact_inventory --run app/training/runs/<date>_<time>
    python -m app.training.s15_artifact_inventory --no-hash      # sizes only, no reading
"""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, NamedTuple, Tuple

try:
    from app.training.modules.steps import RUNS, banner, published_launch, require_backend_cwd, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s15_artifact_inventory\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s15"

#: The machine the paper's runs were executed on, for artefacts too large to keep anywhere else.
WORK_PC = "fd-andrey:~/Projects/__GITHUB__aavzpy2023/CRAB/backend"

#: The co-author's external disk, mounted only on the work PC.
LAB_DISK = "fd-andrey:/media/ProRNALab/NE/NE1/xgboostbacterias"


class Artifact(NamedTuple):
    """One declared artefact. ``host`` empty means it is expected wherever the repository is."""

    path: str
    kind: str
    disposition: str
    written_by: str
    read_by: str
    host: str = ""
    note: str = ""


#: Declared, never discovered. A folder walk would inventory whatever happens to be lying about,
#: and the question this answers -- what must be published -- is a judgement, not a listing.
ARTIFACTS: Tuple[Artifact, ...] = (
    # ----- originals: the record exists for these -----
    Artifact("app/training/datasets/ncRNA.fasta", "file", "zenodo",
             "the co-author's CD-HIT passes, April 2026", "s03, s04, s06, s09, s10",
             note="30,196 representatives; see datasets/clustering/ for how it was built"),
    Artifact("app/training/datasets/cRNA_full.fasta", "file", "zenodo",
             "the co-author's CD-HIT passes, April 2026", "s03, s04, s06, s09", host=WORK_PC,
             note="4.38 GB, never on the laptop; the whole coding collection"),
    Artifact("app/training/datasets/cRNA_sample_seed2027.fasta", "file", "zenodo",
             "s03_sample_balanced", "s04, s05, s09",
             note="the declared 1:1 draw; published so the balanced run needs no 4.38 GB download"),
    Artifact("app/training/datasets/ncRNA_top1", "folder", "zenodo",
             "the co-author's download scripts", "s01, s07, s12",
             note="the external validation set: 35 species, both classes"),
    Artifact("app/training/datasets/rfam", "folder", "zenodo",
             "the co-author, 13-18 December 2026", "s14, s14_1",
             note="region table, clustered FASTA, BLASTN exclusions, her Infernal summaries"),
    Artifact("app/training/datasets/clustering", "folder", "zenodo",
             "the co-author's CD-HIT passes, April 2026", "s09 --clstr, s17",
             note="eight files are tracked; per_species/ is the 44 MB that are not"),
    # ----- already published with the code -----
    Artifact("app/training/datasets/species_EnsemblBacteria.txt", "file", "repo",
             "Ensembl Bacteria", "nothing; it is the evidence of release 62"),
    Artifact("app/training/datasets/archaeal_assemblies_removed.txt", "file", "repo",
             "the co-author", "s09 --check-gca", note="the 73 assemblies the paper says were excluded"),
    Artifact("app/training/datasets/species_taxonomy.csv", "file", "repo",
             "s16_taxonomy_figure --taxdump", "s16_taxonomy_figure",
             note="NCBI lineage of each training species; the dump it came from is in .meta.json"),
    Artifact("app/samples/bacteria_heldout.fasta", "file", "repo", "s08_build_heldout",
             "the interface", note="120 records the model never trained on"),
    Artifact("app/training/datasets/external_audit/full_cds_matches.txt", "file", "repo",
             "s01_1_scan_full_cds", "s02_exclude_overlap",
             note="why Bacillus_subtilis_best7613 is excluded; made on the work PC, 2026-12-22"),
    # ----- a step remakes these: do not upload -----
    Artifact("app/training/datasets/table.csv", "file", "rebuilt", "build-table", "s04, s05, s06",
             note="the 64 frequencies per sequence; .meta.json beside it carries its fingerprint"),
    Artifact("app/training/datasets/bacteria_heldout_full.fasta", "file", "rebuilt",
             "s08_build_heldout", "nothing; it is a check of the split",
             note="12,121 records over the 170 species left wholly in test"),
    Artifact("app/training/datasets/excluded_assemblies.txt", "file", "rebuilt",
             "s02_exclude_overlap", "build-table, s09", note="holds Bacillus_subtilis_best7613"),
    # ----- somebody else's: cite, do not redistribute -----
    Artifact("app/training/datasets/Homo_sapiens.GRCh38.ncrna.fa", "file", "external",
             "Ensembl release 115", "s13_transfer_human",
             note="203,749 records; the gz is 41,032,763 bytes, which tells release 115 from current"),
    Artifact("app/training/datasets/Homo_sapiens.GRCh38.cds.all.fa", "file", "external",
             "Ensembl release 115", "s13_transfer_human",
             note="245,535 records; the gz is 31,915,256 bytes, 30 M against current_fasta's 35 M"),
    Artifact(f"{LAB_DISK}/todos_ncrnas/ncRNA_top3/clustermrnas/detalles", "folder", "external",
             "the co-author's CD-HIT passes, April 2026", "s09 --clstr", host=LAB_DISK,
             note="1.6 GB of coding .clstr; the pooled one records 6,602,851 -> 4,254,378"),
)

#: What is known of one run only: where its large files stayed, and the names they have there.
RUN_FILES_ELSEWHERE = {
    "20261223_2012": {
        "s10_shap/shap_values.npz": (WORK_PC, "814 MB, there under the short name full/s10/"),
        "s12_compare_tools_cpc2_cpat/tools": (WORK_PC, "389 MB, there under the short name full/s12/"),
        "s13_transfer_human/human": (WORK_PC, "1.4 GB, there under the short name full/s13/"),
    },
}


def winner_of(launch: Path) -> str:
    """The model name the run's own ``results.csv`` gives, so the estimator is named, not guessed."""
    from app.training.modules.pipeline import select_winner

    try:
        return str(select_winner(RUNS / launch.name / "full")["model"])
    except (OSError, KeyError, ValueError, IndexError):
        return "the winning model"


def artifacts_of(launch: Path) -> Tuple[Artifact, ...]:
    """The inputs every run shares, the published model, and what this run made."""
    published = published_launch()
    folder = RUNS / launch.name
    elsewhere = RUN_FILES_ELSEWHERE.get(launch.name, {})

    def remade(name: str, kind: str, read_by: str, note: str) -> Artifact:
        host, where = elsewhere.get(name, ("", ""))
        return Artifact(f"{folder.as_posix()}/full/{name}", kind, "rebuilt", name.split("/")[0], read_by,
                        host=host, note=f"{note}; {where}" if where else note)

    return ARTIFACTS + (
        Artifact("app/models/Bacteria.pkl", "file", "repo", "s18_publish_run", "the API",
                 note=f"the published model, from run {published or 'unknown'}; its cutoff is in Bacteria.json"),
        Artifact(folder.as_posix(), "folder", "repo", "the whole chain",
                 "the manuscript" if launch.name == published else "nothing; it is not the published run",
                 note="results, models and figures. Its measured size and digest cover the ignored files "
                      "sitting inside it too, and leave out this inventory"),
        # Audit r3 R1: three of the run's own meta files name this estimator as the model they
        # scored with, and it was the only artefact here with no disposition at all.
        Artifact(f"{folder.as_posix()}/full/models/{winner_of(launch)}.joblib", "file", "rebuilt",
                 "s06_train_full", "s07, s10, s13, s14",
                 note="the fitted estimator the metas of steps 7, 13 and 14 name; git-ignored, and "
                      "app/models/Bacteria.pkl is the same model as a Booster, which scores identically"),
        remade("s10_shap/shap_values.npz", "file", "s11_shap_figures",
               "the figures are redrawn from it without recomputing SHAP"),
        remade("s11_shap_figures/fig_shap_dependence.csv", "file", "nothing",
               "one row per sequence and panel; deletable at any time"),
        remade("s12_compare_tools_cpc2_cpat/tools", "folder", "nothing",
               "CPAT's rebuilt model and both tools' raw output. For runs before 2026-12-24 it also "
               "holds cpat_out_of_fold.csv, the only record of how CPAT's cutoff was derived; since "
               "then the step keeps that table beside its own results instead"),
        remade("s13_transfer_human/human", "folder", "nothing",
               "the human sequence map and both tools' raw output; cpat_out_of_fold.csv likewise"),
        remade("s25_frame_robustness/tools", "folder", "nothing",
               "CPAT's model rebuilt for the frame-robustness table and both tools' raw output on the "
               "transformed sequences. The transformed FASTA themselves are deleted as each condition "
               "is scored unless --keep-fasta is given, since each is a copy of the external set"),
    )


#: Columns of the inventory, measured ones after declared ones.
FIELDS = ("path", "kind", "disposition", "written_by", "read_by", "host", "present", "files",
          "bytes", "sha256", "note")

ORDER = ("zenodo", "repo", "rebuilt", "external")

#: Dispositions where a missing file is a finding. A ``rebuilt`` artefact is meant to come and go:
#: it is deleted to reclaim the disk and remade by its step, so reporting its absence as a fault
#: would train the reader to ignore the one list that must never be ignored.
MUST_EXIST = ("zenodo", "repo", "external")


def digest_file(path: Path) -> str:
    """SHA-256 of a file, read in blocks so a 4 GB FASTA does not enter memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_folder(path: Path, with_hash: bool = True) -> Tuple[int, int, str]:
    """Files, total bytes and a digest of the folder's contents.

    The digest hashes one ``<sha256>  <relative path>`` line per file, sorted, so it answers "is
    this the same folder" without the caller having to compare a listing. It changes if a file is
    added, removed, renamed or edited. This step's own folder is left out: it sits inside the run it
    measures, and would change the digest every time it was written.
    """
    own = Path(__file__).stem
    files = sorted(p for p in path.rglob("*")
                   if p.is_file() and own not in p.relative_to(path).parts)
    total = sum(p.stat().st_size for p in files)
    if not with_hash:
        return len(files), total, ""
    lines = "".join(f"{digest_file(p)}  {p.relative_to(path).as_posix()}\n" for p in files)
    return len(files), total, hashlib.sha256(lines.encode()).hexdigest()


def measure(artifact: Artifact, with_hash: bool = True) -> dict:
    """Fill one row: the declared fields, plus what this machine can see of the artefact."""
    row = artifact._asdict()
    path = Path(artifact.path)
    row.update(present="no", files="", bytes="", sha256="")
    if artifact.kind == "folder" and path.is_dir():
        files, total, digest = digest_folder(path, with_hash)
        row.update(present="yes", files=files, bytes=total, sha256=digest)
    elif artifact.kind == "file" and path.is_file():
        row.update(present="yes", files=1, bytes=path.stat().st_size,
                   sha256=digest_file(path) if with_hash else "")
    return row


def declaration_errors(artifacts: Tuple[Artifact, ...]) -> List[str]:
    """Faults in the declaration itself, which no measurement would reveal."""
    errors = []
    seen = set()
    for artifact in artifacts:
        if artifact.kind not in ("file", "folder"):
            errors.append(f"{artifact.path}: kind must be file or folder, not {artifact.kind!r}")
        if artifact.disposition not in ORDER:
            errors.append(f"{artifact.path}: disposition must be one of {ORDER}, "
                          f"not {artifact.disposition!r}")
        if artifact.path in seen:
            errors.append(f"{artifact.path}: declared twice")
        seen.add(artifact.path)
        path = Path(artifact.path)
        if artifact.kind == "file" and path.is_dir():
            errors.append(f"{artifact.path}: declared a file, found a folder")
        if artifact.kind == "folder" and path.is_file():
            errors.append(f"{artifact.path}: declared a folder, found a file")
    return errors


def _mb(value) -> str:
    return f"{value / (1 << 20):,.1f} MB" if isinstance(value, int) else "-"


def summary_lines(rows: List[dict]) -> List[str]:
    """The report a person reads before building the deposit: what to upload, and what is missing."""
    out = [f"CRAB artefact inventory, as seen from this machine on "
           f"{datetime.now().strftime('%Y-%m-%d %H:%M')}", ""]
    for disposition in ORDER:
        group = [r for r in rows if r["disposition"] == disposition]
        here = [r for r in group if r["present"] == "yes"]
        total = sum(r["bytes"] for r in here if isinstance(r["bytes"], int))
        out.append(f"{disposition}: {len(group)} declared, {len(here)} present here, {_mb(total)}")
        for row in group:
            if row["present"] == "yes":
                mark = " "
            elif row["host"] or disposition == "rebuilt":
                mark = "-"  # absent on purpose: it lives elsewhere, or a step remakes it
            else:
                mark = "!"
            where = f"  [{row['host'].split(':')[0]}]" if row["host"] else ""
            out.append(f"  {mark} {row['path']}{where}")
        out.append("")
    missing = [r for r in rows if r["present"] == "no" and not r["host"]
               and r["disposition"] in MUST_EXIST]
    if missing:
        out += ["ABSENT HERE AND NOT DECLARED AS LIVING ELSEWHERE:"]
        out += [f"  {r['path']}" for r in missing]
        out += ["", "Either the file is gone, or its row needs a host.", ""]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Inventory the artefacts behind the paper's numbers.")
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder to inventory (default: the published run)")
    parser.add_argument("--no-hash", action="store_true",
                        help="record sizes only, without reading the files")
    parser.add_argument("--out", help="where to write the inventory "
                                      "(default: <run>/s15_artifact_inventory/)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "artefact inventory")

    launch = args.run or RUNS / published_launch()
    if launch.name == "full":
        launch = launch.parent
    if launch.resolve().parent != RUNS.resolve() or not launch.is_dir():
        raise SystemExit(f"{STEP}: {launch} is not a launch folder of {RUNS}/")
    print(f"   run: {launch.name}")
    artifacts = artifacts_of(launch)
    errors = declaration_errors(artifacts)
    if errors:
        print("the declaration is wrong, so nothing was written:")
        for error in errors:
            print(f"  {error}")
        return 1

    rows = []
    for artifact in artifacts:
        print(f"measuring {artifact.path} ...")
        rows.append(measure(artifact, not args.no_hash))

    folder = Path(args.out) if args.out else step_dir(launch, __file__)
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "artifacts_inventory.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    report = [f"Run {launch.name}", *summary_lines(rows)]
    (folder / "artifacts_inventory.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"written to {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
