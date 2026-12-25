"""Step 3 — draw the balanced coding sample that phase 1 compares the three models on.

Phase 1 answers one question: of XGBoost, Random Forest and SVM, which one is best? Answering it on
all ~4.3 M coding sequences is impossible, because an SVM does not scale to that size, so the
comparison runs on a 1:1 set: every ncRNA of ``ncRNA.fasta``, plus as many coding sequences drawn
from ``cRNA_full.fasta``.

Why this is a step of its own, instead of happening inside the training command: the sample IS data,
and a reader has to be able to get the same one. It is written to
``datasets/cRNA_sample_seed<SEED>.fasta``, the file name says which seed drew it, and the seed is
the project's single declared seed (``app.training.DEFAULT_SEED``). The first version of this
dataset was drawn by a script that set no seed at all and can never be drawn again; that is the
mistake this step exists to not repeat.

Run it from ``backend/``::

    python -m app.training.s03_sample_balanced
    python -m app.training.s03_sample_balanced --neg-ratio 1 --seed 2027
"""
import argparse
import hashlib
from pathlib import Path

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.steps import DATA, banner, check_packages, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s03_sample_balanced\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s03"


def sample_path(seed: int) -> Path:
    """Where the drawn sample goes: the name carries the seed, so two draws never collide."""
    return DATA / f"cRNA_sample_seed{seed}.fasta"


def draw(coding: Path, ncrna: Path, seed: int, neg_ratio: float, out: Path,
         exclude: frozenset = frozenset()) -> dict:
    """Write ``neg_ratio`` coding sequences per ncRNA to ``out`` and report what was drawn.

    The declared exclusions are applied on BOTH sides of the ratio, before the draw: the ncRNA are
    counted without them and the drawn coding sequences never include them. Applying them afterwards,
    when the table is built, would take its own records out of each class independently and leave a
    "1:1" set with different counts per class.
    """
    from app.training.modules.dataset import count_records, sample_fasta_records

    n_ncrna = count_records(ncrna, exclude)
    k = int(round(n_ncrna * neg_ratio))
    if exclude:
        print(f"   excluded from both classes before drawing: {', '.join(sorted(exclude))}")
    print(f"   ncRNA: {n_ncrna}  ->  drawing {k} coding sequences (ratio {neg_ratio:g}, seed {seed})")

    drawn = sample_fasta_records(coding, k, seed, exclude)
    out.write_bytes(drawn)
    digest = hashlib.sha256(drawn).hexdigest()
    print(f"   wrote {out} ({len(drawn) / 1048576:.1f} MB)\n   sha256 {digest}")
    return {"n_ncRNA": n_ncrna, "k": k, "seed": seed, "neg_ratio": neg_ratio, "sha256": digest,
            "excluded": sorted(exclude)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta",
                        help="path to the complete coding FASTA the sample is drawn from, "
                             "wherever you downloaded it")
    parser.add_argument("--ncRNA", dest="ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--neg-ratio", type=float, default=1.0, help="coding sequences per ncRNA")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true", help="redraw even if the file is already there")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "draw the balanced coding sample")

    out = sample_path(args.seed)
    if out.is_file() and not args.force:
        # The same seed over the same source draws the same bytes, so there is nothing to gain by
        # redrawing, and a reader who downloaded the published sample must not have it overwritten.
        print(f"   {out} already exists — keeping it (use --force to redraw)")
        return 0

    need_file(args.ncrna, "put the ncRNA FASTA in datasets/")
    need_file(args.coding, "the full coding FASTA, or download the published sample instead")
    # Imported here, not at the top: check_packages() above must be the one to report a missing
    # dependency, and both of these reach app.training.modules.dataset, which needs them all.
    from app.training.modules.dataset import read_exclusions
    from app.training.s02_exclude_overlap import EXCLUSIONS_FILE

    exclude = frozenset(read_exclusions(EXCLUSIONS_FILE))
    draw(args.coding, args.ncrna, args.seed, args.neg_ratio, out, exclude)
    print("\n   next: python -m app.training.s04_tune_hyperparameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
