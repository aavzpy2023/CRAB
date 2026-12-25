import importlib.util
import zipfile
from pathlib import Path

# Anchored to this file, not to the working directory: the script was looked up through a
# relative path, so the test only ran when pytest happened to start at the repository root.
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "_scripts" / "dev" / "build_samples_zip.py"


def load_script():
    """Dynamically loads the script to bypass __init__ and PYTHONPATH issues."""
    spec = importlib.util.spec_from_file_location("build_samples_zip", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_sample_it_packs_exists():
    """The script names its contents instead of listing the folder, so a renamed or deleted
    sample must fail here and not end as a missing file in a public download."""
    mod = load_script()
    for name in mod.CONTENTS:
        assert (mod.SOURCE_DIR / name).is_file(), name


def test_the_published_zip_holds_exactly_those_samples():
    """samples.zip shipped five August files of 41 bytes for months because nothing compared
    it with the folder it is built from. Rebuild it with _scripts/dev/build_samples_zip.py."""
    mod = load_script()
    with zipfile.ZipFile(ROOT / "frontend" / "public" / "samples.zip") as zipf:
        assert zipf.namelist() == mod.CONTENTS
        for name in mod.CONTENTS:
            assert zipf.read(name) == (mod.SOURCE_DIR / name).read_bytes()


def test_the_download_carries_the_held_out_set_and_its_labels():
    """What makes the download worth anything: 120 sequences of species the model never saw,
    and the truth to check the predictions against."""
    mod = load_script()
    fasta = (mod.SOURCE_DIR / "bacteria_heldout.fasta").read_text(encoding="utf-8")
    truth = (mod.SOURCE_DIR / "bacteria_heldout_truth.csv").read_text(encoding="utf-8").splitlines()

    assert fasta.count(">") == 120
    assert truth[0] == "id,species,true_class"
    assert len(truth) == 121  # the header and one row per sequence
