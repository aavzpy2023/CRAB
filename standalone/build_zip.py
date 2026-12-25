"""Build frontend/public/standalone.zip from the files in the repository.

The bundle used to exist only as a committed binary, so the model it shipped
could drift from app/models/ without anything noticing. The zip is now derived:
rebuild it after any change to the model, its sidecar or the CLI.

    python standalone/build_zip.py

Entries carry a fixed timestamp so two builds of the same inputs are
byte-identical, the way the paper's figures carry no creation date.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "frontend" / "public" / "standalone.zip"
ARCHIVE_ROOT = "standalone"
FIXED_DATE = (1980, 1, 1, 0, 0, 0)

# source in the repository -> name inside the archive
CONTENTS = {
    ROOT / "standalone" / "crab_standalone.py": "crab_standalone.py",
    ROOT / "standalone" / "README_STANDALONE.md": "README_STANDALONE.md",
    ROOT / "standalone" / "requirements.txt": "requirements.txt",
    ROOT / "backend" / "app" / "models" / "Bacteria.pkl": "Bacteria.pkl",
    ROOT / "backend" / "app" / "models" / "Bacteria.json": "Bacteria.json",
    ROOT / "backend" / "app" / "samples" / "bacteria_heldout.fasta": "example.fasta",
}


def build() -> int:
    missing = [str(p.relative_to(ROOT)) for p in CONTENTS if not p.is_file()]
    if missing:
        print(f"Error: missing input(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    # The CLI refuses to score without a cutoff, so a bundle without one is dead on arrival.
    sidecar = ROOT / "backend" / "app" / "models" / "Bacteria.json"
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    threshold = meta.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        print(f"Error: {sidecar.name} declares no numeric 'threshold'", file=sys.stderr)
        return 1

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TARGET, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for source, arcname in CONTENTS.items():
            info = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{arcname}", date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zipf.writestr(info, source.read_bytes())

    model = ROOT / "backend" / "app" / "models" / "Bacteria.pkl"
    print(f"Successfully built {TARGET.relative_to(ROOT)}")
    print(f"  model     Bacteria.pkl  sha256 {hashlib.sha256(model.read_bytes()).hexdigest()}")
    print(f"  threshold {threshold}")
    print(f"  run       {meta.get('run', 'not recorded')}")
    return 0


if __name__ == "__main__":
    sys.exit(build())
