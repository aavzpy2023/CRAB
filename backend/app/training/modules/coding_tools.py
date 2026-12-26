"""CPAT, CPC2 and Popcorn as external programs: finding them, running them, reading their output.

Shared by the steps that compare CRAB against the published tools — step 12 on the bacterial
external set, step 13 on the human set, step 31 on Popcorn. It lives here, and not in either step,
because the paper's comparison is only honest if every step obtains each tool's score the same way:
the identifiers, the no-ORF convention and the cutoff rule are part of what is being compared, so
they cannot be spelled twice. None of the tools is a dependency of this project; each is looked for
and reported as missing.
"""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

#: Folders that may hold the two programs, the documented one first.
TOOL_FOLDERS = (Path.home() / "crab-tools", Path.home() / ".local/share/crab-tools")

CPC2_RECIPE = """\
         mkdir -p ~/crab-tools && cd ~/crab-tools
         curl -L https://github.com/gao-lab/CPC2_standalone/archive/refs/tags/v1.0.1.tar.gz | tar xz
         cd CPC2_standalone-1.0.1/libs/libsvm && tar xzf libsvm-3.18.tar.gz
         cd libsvm-3.18 && make clean && make"""


POPCORN_RECIPE = """\
         mkdir -p ~/crab-tools && cd ~/crab-tools
         git clone https://github.com/btjaden/Popcorn.git
         # its model ships with the repository, under Popcorn/DataFiles/"""


def find_popcorn(folders: Sequence[Path] = TOOL_FOLDERS) -> Path:
    """Popcorn's checkout, in one of ``folders`` or one level below; else where it should go."""
    for folder in folders:
        for script in (*sorted(folder.glob("Popcorn.py")), *sorted(folder.glob("*/Popcorn.py")),
                       *sorted(folder.glob("*/*/Popcorn.py"))):
            return script.parent
    return folders[0] / "Popcorn"


def find_cpat(folders: Sequence[Path] = TOOL_FOLDERS) -> Path:
    """The folder of CPAT's programs: the environment running this, PATH, then ``folders``.

    The environment comes first because the README's recipe installs CPAT and R in it, and calling
    its Python by path, without activating it, leaves its programs out of PATH.
    """
    here = Path(sys.executable).parent
    on_path = shutil.which("cpat")
    candidates = [here, *([Path(on_path).parent] if on_path else []),
                  *(found for folder in folders for found in sorted(folder.glob("*/bin")))]
    return next((folder for folder in candidates if shutil.which("cpat", path=str(folder))), here)


def find_cpc2(folders: Sequence[Path] = TOOL_FOLDERS) -> Path:
    """CPC2's release, unpacked in one of ``folders`` or one level below; else where it should go."""
    for folder in folders:
        for script in (*sorted(folder.glob("*/bin/CPC2.py")), *sorted(folder.glob("*/*/bin/CPC2.py"))):
            return script.parents[1]
    return folders[0] / "CPC2_standalone-1.0.1"


#: What the steps use when no flag names another place. Neither tool is installed by this project:
#: CPAT is a Python package of its own that also needs R, and CPC2 a release whose libsvm is compiled.
CPAT_HOME = find_cpat()
CPC2_HOME = find_cpc2()
POPCORN_HOME = find_popcorn()


def generated_id(index: int, is_ncrna: bool) -> str:
    """An identifier that survives both tools: upper case, no space, unique, and never truncated."""
    return f"X{index:06d}{'N' if is_ncrna else 'C'}"


def tool_binary(name: str, home: Path, hint: str) -> Path:
    """A program these steps run but do not install; say how to get it rather than crash later."""
    found = shutil.which(name) or (home / name if (home / name).is_file() else None)
    if found is None:
        raise SystemExit(f"coding tools: {name} not found (looked on PATH and in {home}).\n    {hint}")
    return Path(found)


def missing_tools(cpat_home: Path, cpc2_home: Path, cpc2_python: str) -> List[str]:
    """What this machine lacks to run CPAT and CPC2, so a long chain can say so before it starts."""
    on_path = cpat_environment(cpat_home)["PATH"]
    missing = [f"{name}: {cure}" for name, cure in (
        ("make_hexamer_tab", 'pip install "CPAT==3.0.5"'), ("make_logitModel", 'pip install "CPAT==3.0.5"'),
        ("cpat", 'pip install "CPAT==3.0.5"'),
        ("Rscript", "conda install -c conda-forge r-base (CPAT fits its model in R)"),
    ) if not shutil.which(name, path=on_path)]
    svm = cpc2_home / "libs" / "libsvm" / "libsvm-3.18"
    if not (cpc2_home / "bin" / "CPC2.py").is_file():
        missing.append(f"CPC2, looked for in {cpc2_home}. To install it:\n{CPC2_RECIPE}")
    elif not all(shutil.which(name, path=str(svm)) for name in ("svm-scale", "svm-predict")):
        missing.append(f"CPC2's libsvm, which is not compiled: run make in {svm}")
    try:
        ready = subprocess.run([cpc2_python, "-c", "import Bio, numpy, six"],
                               capture_output=True).returncode == 0
    except OSError:
        ready = False
    if not ready:
        missing.append(f"a Python for CPC2 with biopython, numpy and six; {cpc2_python} is not one")
    return missing


def run(command: List[str], cwd: Optional[Path] = None, env: Optional[Dict] = None,
        quiet: bool = False) -> None:
    """Run one of the tools, and let its own message through when it fails.

    quiet: do not echo the command. For the parts of a split input, where one line per part would
    bury the rest of the log; the failure still carries the command that produced it.
    """
    if not quiet:
        print(f"   $ {' '.join(str(part) for part in command)}")
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        where = ' '.join(str(part) for part in command) if quiet else command[0]
        raise SystemExit(f"coding tools: {where} failed ({result.returncode})\n{result.stderr[-2000:]}")


def cpat_environment(cpat_home: Path) -> Dict:
    """CPAT's own folder first on PATH, because it shells out to Rscript through ``/bin/sh``.

    Calling the programs by absolute path is not enough: ``make_logitModel`` writes an R script and
    runs it with ``Rscript``, looked up on PATH. An R installed beside CPAT in the same environment
    is therefore invisible unless that environment's bin is on PATH.
    """
    return {**os.environ, "PATH": f"{cpat_home}{os.pathsep}{os.environ.get('PATH', '')}"}


def build_cpat_model(coding: Path, noncoding: Path, prefix: Path, cpat_home: Path) -> Tuple[Path, Path]:
    """CPAT's hexamer table and logistic model, built from our own collections.

    Both are CPAT's own programs; nothing here reimplements them. The logit model is fitted by R,
    through the script ``make_logitModel`` writes beside it.
    """
    hexamer = prefix.with_suffix(".hexamer.tsv")
    make_hexamer = tool_binary("make_hexamer_tab", cpat_home, "pip install CPAT")
    make_logit = tool_binary("make_logitModel", cpat_home, "pip install CPAT")
    env = cpat_environment(cpat_home)
    with hexamer.open("w", encoding="utf-8") as handle:
        result = subprocess.run([str(make_hexamer), "-c", str(coding), "-n", str(noncoding)],
                                stdout=handle, stderr=subprocess.PIPE, text=True, env=env)
    if result.returncode != 0:
        raise SystemExit(f"coding tools: make_hexamer_tab failed\n{result.stderr[-2000:]}")
    run([str(make_logit), "-x", str(hexamer), "-c", str(coding), "-n", str(noncoding),
         "-o", str(prefix)], env=env)
    logit = prefix.with_suffix(".logit.RData")
    if not logit.is_file():
        # Measured on a second machine, 2026-12-23: with no Rscript on PATH, make_logitModel prints
        # "The logistic regression model is saved as <prefix>.logit.RData", writes nothing and exits
        # 0. The failure then surfaces several minutes later, inside cpat, as a missing ORF table.
        raise SystemExit(
            f"coding tools: make_logitModel exited 0 but wrote no model at {logit}.\n"
            "    CPAT fits that model in R and does not fail when Rscript is missing: it reports\n"
            "    success either way. Install R where CPAT can see it on PATH, for example\n"
            "    conda install -c conda-forge r-base, and check with: Rscript --version")
    return hexamer, logit


def cpat_scores(fasta: Path, hexamer: Path, logit: Path, prefix: Path, cpat_home: Path) -> pd.Series:
    """Coding probability per identifier, including the sequences CPAT finds no ORF in.

    CPAT writes those to ``*.no_ORF.txt`` and leaves them out of the probability table. Dropping
    them would mean CPAT scoring fewer sequences than the other two tools, which is the asymmetry
    these steps exist to avoid; they are given a coding probability of 0 instead. That is CPAT's own
    logic — no open reading frame is its strongest evidence of a non-coding sequence — and it is
    what the co-author's own tables did, since her counts add up to every sequence.
    """
    cpat = tool_binary("cpat", cpat_home, "pip install CPAT (and install R)")
    run([str(cpat), "-x", str(hexamer), "-d", str(logit), "-g", str(fasta), "-o", str(prefix)],
        env=cpat_environment(cpat_home))
    return parse_cpat(prefix)


def parse_cpat(prefix: Path) -> pd.Series:
    """Read what a CPAT run left behind, the sequences it found no ORF in included."""
    best = pd.read_csv(f"{prefix}.ORF_prob.best.tsv", sep="\t")
    scores = pd.Series(best["Coding_prob"].to_numpy(), index=best["seq_ID"].astype(str), dtype=float)
    no_orf = Path(f"{prefix}.no_ORF.txt")
    if no_orf.is_file():
        missing = [line.strip() for line in no_orf.read_text().splitlines() if line.strip()]
        scores = pd.concat([scores, pd.Series(0.0, index=missing, dtype=float)])
    return scores[~scores.index.duplicated()]


def cpc2_scores(fasta: Path, out_prefix: Path, cpc2_home: Path, python: str) -> pd.DataFrame:
    """CPC2's coding probability and its own label, per identifier.

    CPC2 is applied exactly as distributed: its pre-built classifier, and the label it decides
    itself. It documents no adjustable cutoff, which is why the comparison leans on AUC.
    """
    script = cpc2_home / "bin" / "CPC2.py"
    if not script.is_file():
        raise SystemExit(f"coding tools: CPC2 not found at {script}. To install it:\n{CPC2_RECIPE}")
    env = {**os.environ, "CPC_HOME": str(cpc2_home)}
    # Absolute, because this runs from CPC2's own folder: its libsvm is found by a path relative to
    # the script, so the command cannot keep the caller's working directory. A relative --run, which
    # is how every step is invoked from backend/, otherwise reaches CPC2 as a path under its own
    # folder and it stops with "is not a file" (measured 2026-12-24, end-to-end run 20261223_2012).
    fasta, out_prefix = fasta.resolve(), out_prefix.resolve()
    run([python, str(script), "-i", str(fasta), "-o", str(out_prefix)], cwd=cpc2_home, env=env)
    table = pd.read_csv(f"{out_prefix}.txt", sep="\t")
    table = table.rename(columns={table.columns[0]: "id"})
    return table.set_index(table["id"].astype(str))[["coding_probability", "label"]]


def split_fasta(fasta: Path, parts: int, out_dir: Path) -> List[Path]:
    """``fasta`` as at most ``parts`` files of whole records, for a tool that scores serially.

    Records are dealt out in order, so every part holds complete sequences and the union is the
    input. Empty parts are not written, which is what makes a file of three records with ``parts``
    of 48 produce three commands rather than 45 empty ones.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    text = fasta.read_text(encoding="utf-8")
    records = [block for block in text.split(">") if block.strip()]
    parts = max(1, min(parts, len(records))) if records else 1
    chunks: List[List[str]] = [[] for _ in range(parts)]
    for position, record in enumerate(records):
        chunks[position % parts].append(record)
    written = []
    for number, chunk in enumerate(chunks):
        if not chunk:
            continue
        piece = out_dir / f"{fasta.stem}.part{number:03d}.fa"
        piece.write_text("".join(f">{record}" for record in chunk), encoding="utf-8")
        written.append(piece)
    return written


def parse_popcorn(path: Path) -> pd.DataFrame:
    """One Popcorn output file: coding probability and its own label, per identifier.

    Popcorn pads the identifier to a fixed width and writes ``Sequence ID``, ``Coding Probability``
    and ``Prediction`` separated by tabs. Lines it emits about sequences it considers malformed go
    to its standard output, not here, so anything without three fields is not a result.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) != 3 or fields[0] in ("", "Sequence ID"):
            continue
        try:
            probability = float(fields[1])
        except ValueError:  # the header of a part, or a line of prose
            continue
        rows.append({"id": fields[0], "coding_probability": probability, "label": fields[2]})
    table = pd.DataFrame(rows, columns=["id", "coding_probability", "label"])
    return table.set_index(table["id"].astype(str))[["coding_probability", "label"]]


def popcorn_model(popcorn_home: Path) -> tuple:
    """Popcorn's model and genome statistics, preferring the copy its README calls ``.v2``.

    Popcorn ships each pickle twice, identical in content: one written under scikit-learn 1.0.2 and
    numpy 1.21, one under 1.5.2 and numpy 2.0. Neither matches the version this project pins, but a
    pickle written by 1.0.2 can be unpickled by a modern scikit-learn without raising and still
    rebuild an estimator whose defaults have since changed, which would show up as plausible wrong
    numbers rather than as an error. The nearer file is therefore the one to use.
    """
    chosen = []
    for name in ("model.all.pickle", "genome.all.pickle"):
        first = popcorn_home / "DataFiles" / name
        if not first.is_file():
            raise SystemExit(f"coding tools: Popcorn's {name} is missing from {first.parent}")
        newer = first.with_suffix(first.suffix + ".v2")
        chosen.append(newer if newer.is_file() else first)
    return tuple(chosen)


def popcorn_scores(fasta: Path, work: Path, popcorn_home: Path, python: str,
                   jobs: int = 1) -> pd.DataFrame:
    """Popcorn's coding probability and its own label, per identifier.

    Applied as distributed and **without** ``-g``. With a genome directory Popcorn derives codon
    usage and hexamer frequencies from that genome's own annotation, which is information CRAB is
    never given, so scoring on the sequence alone is what makes the two comparable; it is also the
    case Popcorn's own page describes for a sequence of unknown origin.

    Popcorn scores in a serial loop, so the file is split and the parts are run side by side. Each
    sequence is classified independently of the others, so the number of jobs changes how long the
    run takes and nothing else.
    """
    script = popcorn_home / "Popcorn.py"
    if not script.is_file():
        raise SystemExit(f"coding tools: Popcorn not found at {script}. To install it:\n{POPCORN_RECIPE}")
    model, stats = popcorn_model(popcorn_home)
    # Every path handed to Popcorn is absolute: it is run from its own directory, so a path relative
    # to this project's working directory would be resolved against the checkout instead, and the
    # output file in particular would fail to open rather than land somewhere wrong.
    pieces = split_fasta(fasta.resolve(), jobs, Path(work).resolve() / "popcorn_parts")
    print(f"   Popcorn: {len(pieces)} part(s) of {fasta.name}, run side by side")
    outputs = [piece.with_suffix(".out.tsv") for piece in pieces]
    # -m and -z are passed although they are the defaults: Popcorn resolves them against the working
    # directory, so naming them keeps the record of which model answered.
    commands = [[python, str(script), "-f", str(piece), "-o", str(output),
                 "-m", str(model), "-z", str(stats)]
                for piece, output in zip(pieces, outputs)]
    if len(commands) == 1:
        run(commands[0], cwd=popcorn_home)
    else:
        with ThreadPoolExecutor(max_workers=len(commands)) as pool:
            # Exceptions are raised here, when each result is read, not swallowed by the pool.
            for _ in pool.map(lambda command: run(command, cwd=popcorn_home, quiet=True), commands):
                pass
    scored = pd.concat([parse_popcorn(output) for output in outputs])
    return scored[~scored.index.duplicated()]


def equal_sensitivity_cutoff(y: np.ndarray, coding_prob: np.ndarray) -> float:
    """CPAT's own recipe for a cutoff: where sensitivity and specificity meet.

    Its authors read the cutoff off a two-graph ROC, at the crossing point of the two curves rather
    than at the maximum of any single metric; their published table gives one figure for both
    sensitivity and specificity per species, which is only possible at that crossing. ``y`` is 1 for
    ncRNA, so sensitivity here is recall of the coding class: a sequence is called coding when its
    probability is above the cutoff.
    """
    coding, ncrna = (y == 0), (y == 1)
    if not coding.any() or not ncrna.any():
        return 0.5
    grid = np.unique(np.round(coding_prob, 4))
    gaps = [(abs((coding_prob[coding] > t).mean() - (coding_prob[ncrna] <= t).mean()), t)
            for t in grid]
    return float(min(gaps)[1])


def read_generated(path: Path) -> Dict[str, str]:
    """The two-line records the calling step wrote itself, by identifier."""
    lines = path.read_text(encoding="utf-8").splitlines()
    headers, sequences = lines[0::2], lines[1::2]
    if len(headers) != len(sequences) or not all(h.startswith(">") for h in headers):
        raise SystemExit(f"coding tools: {path} is not the one-line-per-sequence FASTA these steps write")
    return dict(zip((h[1:] for h in headers), sequences))


def cross_validated_cutoff(records: pd.DataFrame, coding: Path, noncoding: Path, work: Path,
                           cpat_home: Path, folds: int, seed: int,
                           keep: Optional[Path] = None) -> Tuple[float, Dict]:
    """CPAT's cutoff from out-of-fold probabilities, the way its authors derive theirs.

    The cutoff decides CPAT's F1 and MCC, so taking it from the collections the model was just
    fitted to would read it off predictions the model has already seen. CPAT's authors derive
    theirs from a ten-fold cross-validation; the folds are grouped by species here, as CRAB's own
    threshold is, which is the harder split and keeps the one number that is tuned per tool from
    being tuned under two different rules.

    ``keep`` is where the out-of-fold table goes. It is the only record of how the cutoff was
    reached, so it belongs with the step's results and not in ``work``, which is scratch the
    repository does not keep.
    """
    sequences = {**read_generated(coding), **read_generated(noncoding)}
    y = (records["kind"] == "noncoding").to_numpy().astype(int)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    out_of_fold, membership = {}, {}
    for number, (train, held) in enumerate(
            splitter.split(records, y, groups=records["species"]), start=1):
        fold = work / f"cpat_fold{number:02d}"
        fold.mkdir(parents=True, exist_ok=True)
        written = {}
        for kind in ("coding", "noncoding"):
            rows = records.iloc[train]
            written[kind] = fold / f"train_{kind}.fa"
            written[kind].write_text(
                "".join(f">{name}\n{sequences[name]}\n" for name in rows[rows["kind"] == kind]["id"]),
                encoding="utf-8")
        held_fa = fold / "held_out.fa"
        held_fa.write_text(
            "".join(f">{name}\n{sequences[name]}\n" for name in records.iloc[held]["id"]),
            encoding="utf-8")
        hexamer, logit = build_cpat_model(written["coding"], written["noncoding"],
                                          fold / "bacterial", cpat_home)
        scored = cpat_scores(held_fa, hexamer, logit, fold / "held_out", cpat_home)
        out_of_fold.update(scored.to_dict())
        membership.update(dict.fromkeys(scored.index, number))
        print(f"      fold {number}/{folds}: {len(train):,} trained on, {len(scored):,} held out, "
              f"{records.iloc[held]['species'].nunique()} species")
        # The sequences are reproducible from the seed; the probabilities are what the cutoff needs.
        shutil.rmtree(fold, ignore_errors=True)

    probabilities = pd.Series(out_of_fold).reindex(records["id"])
    if probabilities.isna().any():
        raise SystemExit(f"coding tools: {int(probabilities.isna().sum())} training sequences came back "
                         "from no fold, so the cutoff would rest on part of the collection")
    frame = records.assign(fold=records["id"].map(membership).to_numpy(),
                           coding_prob=probabilities.to_numpy())
    destination = (keep or work)
    destination.mkdir(parents=True, exist_ok=True)
    out_of_fold = destination / "cpat_out_of_fold.csv"
    frame.to_csv(out_of_fold, index=False)
    cutoff = equal_sensitivity_cutoff(y, probabilities.to_numpy())
    return cutoff, {"folds": folds, "seed": seed, "grouped_by": "species",
                    "out_of_fold": str(out_of_fold)}


def merged(coding: Path, noncoding: Path, target: Path) -> Path:
    """The two training files as one, to score CPAT's own training collections in a single pass."""
    target.write_bytes(coding.read_bytes().rstrip() + b"\n" + noncoding.read_bytes())
    return target


def check_covered(scored, table: pd.DataFrame, tool: str) -> None:
    """Refuse a result that does not cover every sequence; a silent gap would bias the comparison."""
    missing = set(table["id"]) - set(scored)
    if missing:
        raise SystemExit(f"coding tools: {tool} returned no score for {len(missing):,} of "
                         f"{len(table):,} sequences, so it did not read the same set as the others "
                         f"(first: {sorted(missing)[:3]})")
