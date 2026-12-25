"""Build frontend/public/samples.zip, the test data the Downloads page offers.

Named explicitly rather than by listing app/samples/, which also holds working files that
have no business in a public download. Entries carry a fixed timestamp so two builds of the
same inputs are byte-identical, as standalone/build_zip.py does.

    python _scripts/dev/build_samples_zip.py
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "backend" / "app" / "samples"
TARGET = ROOT / "frontend" / "public" / "samples.zip"
FIXED_DATE = (1980, 1, 1, 0, 0, 0)

# The held-out pair is the point of the download: 120 sequences of species the model never
# trained on, with the labels to check the predictions against. The two small class files
# stay for a quick look at the format.
CONTENTS = [
    "bacteria_heldout.fasta",
    "bacteria_heldout_truth.csv",
    "coding.fasta",
    "noncoding.fasta",
]


def create_samples_zip() -> int:
    missing = [name for name in CONTENTS if not (SOURCE_DIR / name).is_file()]
    if missing:
        print(f"Error: missing sample(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TARGET, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for name in CONTENTS:
            info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zipf.writestr(info, (SOURCE_DIR / name).read_bytes())

    print(f"Successfully built {TARGET.relative_to(ROOT)}")
    for name in CONTENTS:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(create_samples_zip())
