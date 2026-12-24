"""Canonical training table and FASTA -> table conversion.

Table contract (CSV or DataFrame): ``seq_id``, the 64 codon-frequency columns
``AAA..TTT`` (order of ``KMER_KEYS``), ``label`` (0 = coding_protein, 1 = ncRNA)
and an optional ``group`` (e.g. species) used to avoid leakage between splits.
Features are computed by the same ``extract_3mers`` the inference API uses.
"""
import hashlib
import io
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterator, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit, ShuffleSplit, StratifiedGroupKFold, StratifiedKFold,
)

from app.training import DEFAULT_SEED
from app.utils.feature_extraction import KMER_KEYS, extract_3mers
from app.utils.validators import clean_sequence

FEATURE_COLUMNS = list(KMER_KEYS)
ID_COLUMN = "seq_id"
LABEL_COLUMN = "label"
GROUP_COLUMN = "group"
CLASS_TO_LABEL = {"coding_protein": 0, "ncRNA": 1}
MIN_SEQUENCE_LENGTH = 3
_ALLOWED_CHARS = set("ACGTUN \t\r\n")

logger = logging.getLogger(__name__)

_ENSEMBL_SPECIES = re.compile(r"\|(.+?)_gca")


def iter_clean_records(content: bytes, stats: Dict) -> Iterator[Tuple[str, str]]:
    """Yields ``(header, cleaned sequence)`` from a FASTA payload, skipping rejects.

    The API refuses a bad upload outright, which is right for a user's file. A
    reference FASTA of millions of records must not die on one bad sequence, so
    here a reject is counted instead, and ``stats`` carries the tally into the
    run's metadata so the exclusion can be declared rather than hidden.

    Streams the payload: no decoded copy of the whole file and no list of records.
    """
    from Bio import SeqIO

    handle = io.TextIOWrapper(io.BytesIO(content), encoding="utf-8")
    for record in SeqIO.parse(handle, "fasta"):
        raw = str(record.seq)
        try:
            sequence = clean_sequence(raw)
        except ValueError:
            stats["skipped_invalid"] += 1
            stats["offending_chars"].update(set(raw.upper()) - _ALLOWED_CHARS)
            continue
        if len(sequence) < MIN_SEQUENCE_LENGTH:
            stats["skipped_short"] += 1
            continue
        stats["kept"] += 1
        yield str(record.id), sequence


def new_parse_stats() -> Dict:
    return {"kept": 0, "skipped_invalid": 0, "skipped_short": 0, "skipped_excluded": 0, "offending_chars": Counter()}


def binomial(label: str) -> Optional[str]:
    """``Genus_species`` of an Ensembl assembly label, the unit the split must group by.

    The label names an assembly, not a species (``Escherichia_coli_str_k_12_substr_mg1655``,
    ``Bacillus_subtilis_subsp_natto_best195``), so grouping by it puts strains of one species on
    both sides of the split: near-identical genomes, and leakage. Only the first two tokens are
    kept, which is deliberately conservative:

    - ``Genus_sp_<isolate>`` collapses into one ``Genus_sp`` group. Two unidentified isolates of
      a genus cannot be shown to be different species, so they are not allowed to be split.
    - A reclassified genus reaches us bracketed and lowercased (``[Bacillus] caldolyticus`` ->
      ``_bacillus_caldolyticus``); the case is normalised so it joins the plain name's group.
    - ``Candidatus`` is a status prefix, so for it the genus is the second token.
    """
    tokens = [t for t in label.split("_") if t]
    if not tokens:
        return None
    lead = 1 if tokens[0].lower() == "candidatus" else 0
    parts = [t.lower() for t in tokens[: lead + 2]]
    parts[lead] = parts[lead].capitalize()
    if lead:
        parts[0] = "Candidatus"
    return "_".join(parts)


def assembly_from_header(header: str) -> Optional[str]:
    """Ensembl assembly label of a header (``ENSB:id|Genus_species_strain_gca_123.ASM1v1.ncrna.fa``).

    One step finer than the species: the unit an exclusion names, because a single engineered strain
    can carry another organism's genome while its species is kept in the data.
    """
    if "|" not in header:
        return None
    return header.split("|", 1)[1].split(".", 1)[0].strip() or None


def is_excluded(assembly: Optional[str], exclude: frozenset) -> bool:
    """True when a declared exclusion names this assembly.

    An exclusion may be written as the full label (``Genus_strain_gca_000328745``) or as the strain
    alone (``Genus_strain``), which is how a person writes it after reading the paper. Both match,
    and nothing longer does: ``..._best7613`` never catches a ``..._best76130``.
    """
    if not assembly or not exclude:
        return False
    return assembly in exclude or any(assembly.startswith(f"{label}_gca") for label in exclude)


def species_from_header(header: str) -> Optional[str]:
    """Species of an Ensembl Bacteria header (``ENSB:id|Genus_species_strain_gca_...``), or None."""
    match = _ENSEMBL_SPECIES.search(header)
    return binomial(match.group(1)) if match else None


def build_table(
    fasta_by_class: Mapping[str, bytes],
    group_fn: Optional[Callable[[str], Optional[str]]] = species_from_header,
    exclude: frozenset = frozenset(),
) -> pd.DataFrame:
    """Builds the training table from one FASTA payload per class name.

    Sequences shorter than 3 nt are dropped (they would be an all-zero vector).

    ``exclude`` holds Ensembl assembly labels that must not enter training at all; their records are
    counted as ``skipped_excluded`` and dropped. It is how an assembly that overlaps the external
    validation set is kept out without rewriting the source FASTA.
    """
    unknown = set(fasta_by_class) - set(CLASS_TO_LABEL)
    if unknown:
        raise ValueError(f"Unknown classes {sorted(unknown)}; expected {sorted(CLASS_TO_LABEL)}")
    rows = []
    stats = {cls: new_parse_stats() for cls in fasta_by_class}
    for class_name, content in fasta_by_class.items():
        for header, sequence in iter_clean_records(content, stats[class_name]):
            if is_excluded(assembly_from_header(header), exclude):
                stats[class_name]["skipped_excluded"] += 1
                continue
            row = {ID_COLUMN: header}
            row.update(zip(FEATURE_COLUMNS, extract_3mers(sequence, FEATURE_COLUMNS)))
            row[LABEL_COLUMN] = CLASS_TO_LABEL[class_name]
            if group_fn is not None:
                row[GROUP_COLUMN] = group_fn(header)
            rows.append(row)
    for class_name, st in stats.items():
        if st["skipped_excluded"]:
            logger.warning("%s: %d records dropped by the declared exclusions %s",
                           class_name, st["skipped_excluded"], sorted(exclude))
        if st["skipped_invalid"] or st["skipped_short"]:
            logger.warning(
                "%s: kept %d, skipped %d with characters outside ACGTUN %s and %d shorter than %d nt",
                class_name, st["kept"], st["skipped_invalid"],
                dict(st["offending_chars"].most_common(10)), st["skipped_short"], MIN_SEQUENCE_LENGTH,
            )
    table = pd.DataFrame(rows)
    validate_table(table)
    table.attrs["parse_stats"] = {
        c: {**st, "offending_chars": dict(st["offending_chars"])} for c, st in stats.items()
    }
    return table


def validate_table(table: pd.DataFrame, min_per_class: int = 10) -> None:
    """Raises ValueError if the table does not satisfy the contract."""
    missing = [c for c in FEATURE_COLUMNS + [LABEL_COLUMN] if c not in table.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    features = table[FEATURE_COLUMNS]
    if features.isna().any().any() or table[LABEL_COLUMN].isna().any():
        raise ValueError("Table contains missing values")
    if (features.values < 0).any() or (features.values > 1).any():
        raise ValueError("Frequencies must lie in [0, 1]")
    if (features.sum(axis=1) > 1 + 1e-6).any():
        raise ValueError("Codon frequencies of a row sum to more than 1")
    if not set(table[LABEL_COLUMN].unique()) <= {0, 1}:
        raise ValueError("Labels must be 0 (coding_protein) or 1 (ncRNA)")
    counts = table[LABEL_COLUMN].value_counts()
    for label in (0, 1):
        if counts.get(label, 0) < min_per_class:
            raise ValueError(f"Class {label} has fewer than {min_per_class} samples")


def save_table(table: pd.DataFrame, path: str | Path) -> None:
    table.to_csv(path, index=False)


def load_table(path: str | Path) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
    """Reads and validates a table; returns (X, y, groups or None)."""
    return split_xy(pd.read_csv(path))


def split_xy(table: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
    validate_table(table)
    X = table[FEATURE_COLUMNS].reset_index(drop=True)
    y = table[LABEL_COLUMN].to_numpy(dtype=int)
    groups = None
    if GROUP_COLUMN in table.columns and table[GROUP_COLUMN].notna().all():
        groups = table[GROUP_COLUMN].to_numpy()
    return X, y, groups


def train_test_indices(
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    test_size: float = 0.2,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hold-out split; with ``groups`` no group appears on both sides.

    ``stratify`` keeps the class proportions equal in both parts (matters when the
    classes are imbalanced; harmless when they are balanced).
    """
    placeholder = np.zeros(len(y))
    if stratify:
        n_splits = max(2, round(1 / test_size))
        cls = StratifiedGroupKFold if groups is not None else StratifiedKFold
        splitter = cls(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(placeholder, y, groups))
    else:
        cls = GroupShuffleSplit if groups is not None else ShuffleSplit
        splitter = cls(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(placeholder, y, groups))
    for part, name in ((train_idx, "train"), (test_idx, "test")):
        if len(np.unique(y[part])) < 2:
            raise ValueError(f"The {name} split has a single class; use stratify=True or more data")
    return train_idx, test_idx


def group_summary(table: pd.DataFrame) -> Dict[str, int]:
    """Rows with a group, distinct groups and groups present in both classes."""
    if GROUP_COLUMN not in table.columns:
        return {"rows": len(table), "rows_with_group": 0, "groups": 0, "groups_in_both_classes": 0}
    known = table.dropna(subset=[GROUP_COLUMN])
    per_class = known.groupby(GROUP_COLUMN)[LABEL_COLUMN].nunique()
    return {
        "rows": len(table), "rows_with_group": len(known),
        "groups": int(known[GROUP_COLUMN].nunique()), "groups_in_both_classes": int((per_class == 2).sum()),
    }


# Bumped whenever the group column's meaning changes, so a table cached under the old meaning is
# rebuilt instead of silently reused: its groups would no longer match what the split assumes.
GROUPING = "binomial-v1"


def _fingerprint(fasta_by_class: Mapping[str, bytes], exclude: frozenset = frozenset()) -> Dict[str, str]:
    return {"grouping": GROUPING, "excluded": ",".join(sorted(exclude)),
            **{name: hashlib.sha256(content).hexdigest() for name, content in sorted(fasta_by_class.items())}}


def read_exclusions(path: str | Path) -> list:
    """Assembly labels listed in an exclusions file, ignoring ``#`` comments and blank lines.

    Lives here, with the data, because ``cli`` must read the list without depending on the step that
    writes it: the steps use the modules, never the other way round.
    """
    if not Path(path).is_file():
        return []
    labels = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            labels.append(line)
    return labels


def sha256_file(path: str | Path) -> str:
    """Digest of a file read in blocks, so a multi-GB FASTA does not land in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_META_ONLY_KEYS = ("parse_stats", "provenance")


def _load_cached(path: Path, meta: Optional[Dict]) -> pd.DataFrame:
    """Reads a cached table and puts the metadata back on ``attrs``.

    ``read_csv`` cannot carry ``attrs``, so without this a run that reuses its table
    reports no parse_stats and no provenance: the record of which data it used.
    """
    table = pd.read_csv(path)
    for key in _META_ONLY_KEYS:
        if meta and meta.get(key):
            table.attrs[key] = meta[key]
    return table


def prepare_table(
    table_path: Optional[str | Path] = None,
    fasta_by_class: Optional[Mapping[str, bytes]] = None,
    provenance: Optional[Dict] = None,
    exclude: frozenset = frozenset(),
) -> Tuple[pd.DataFrame, str]:
    """Returns ``(table, status)``; status is ``loaded``, ``built`` or ``rebuilt``.

    - only ``table_path``: the table is loaded as is.
    - only ``fasta_by_class``: the table is built in memory (the web upload case).
    - both: a cached table is reused when the FASTA hashes stored next to it match;
      otherwise it is rebuilt from the FASTA and saved at ``table_path``.

    ``provenance`` describes where the FASTA came from (and how a subsample was drawn).
    It is stored beside the table and restored on reuse, so it reaches every run's config.

    ``exclude`` is part of the table's identity: a table cached without the same exclusions is
    rebuilt, never reused, since it would hold rows this run has declared it must not train on.
    """
    if table_path is None and fasta_by_class is None:
        raise ValueError("Provide a table or the FASTA files (one per class)")
    if fasta_by_class is None:
        # An exclusion is applied while the table is built from the FASTA headers, and a cached table
        # keeps no header to apply it to. Honouring it silently is impossible, so refuse: the caller
        # has already told the user the assembly is out of training.
        if exclude:
            raise ValueError(
                f"Cannot honour the declared exclusions {sorted(exclude)} from a table alone: they "
                "are applied to FASTA headers while the table is built. Pass the FASTA files, or "
                "drop the exclusions and use a table that was built with them.")
        path = Path(table_path)
        meta_path = path.with_name(path.name + ".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        return _load_cached(path, meta), "loaded"
    if fasta_by_class.keys() != CLASS_TO_LABEL.keys():
        raise ValueError(f"Both classes are required: {sorted(CLASS_TO_LABEL)}")
    if table_path is None:
        table = build_table(fasta_by_class, exclude=exclude)
        if provenance:
            table.attrs["provenance"] = provenance
        return table, "built"
    path = Path(table_path)
    meta_path = path.with_name(path.name + ".meta.json")
    fingerprint = _fingerprint(fasta_by_class, exclude)
    status = "built"
    if path.exists():
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        cached = {k: v for k, v in meta.items() if k not in _META_ONLY_KEYS} if meta else None
        if cached == fingerprint:
            return _load_cached(path, meta), "loaded"
        status = "rebuilt"
        logger.warning("%s does not match the given FASTA files; rebuilding it", path)
    table = build_table(fasta_by_class, exclude=exclude)
    if provenance:
        table.attrs["provenance"] = provenance
    path.parent.mkdir(parents=True, exist_ok=True)
    save_table(table, path)
    meta_path.write_text(json.dumps({
        **fingerprint,
        "parse_stats": table.attrs.get("parse_stats", {}),
        "provenance": provenance or {},
    }, indent=2))
    return table, status


def species_report(y: np.ndarray, groups: Optional[np.ndarray], min_n: int = 10) -> Tuple[Dict, pd.DataFrame]:
    """Sequences per group and class. Nothing is filtered: this only describes the data.

    Returns ``(summary, table)``; ``table`` has one row per group with ``n_coding``,
    ``n_ncRNA`` and ``eligible`` (both classes have at least ``min_n`` sequences).
    """
    if groups is None:
        return {"groups": 0}, pd.DataFrame(columns=["group", "n_coding", "n_ncRNA", "eligible"])
    counts = pd.crosstab(pd.Series(groups, name="group"), pd.Series(y, name="label"))
    counts = counts.reindex(columns=[0, 1], fill_value=0).rename(columns={0: "n_coding", 1: "n_ncRNA"})
    counts["eligible"] = (counts["n_coding"] >= min_n) & (counts["n_ncRNA"] >= min_n)
    total = counts[["n_coding", "n_ncRNA"]].sum(axis=1)
    summary = {
        "groups": int(len(counts)), "min_n": min_n, "eligible_groups": int(counts["eligible"].sum()),
        "single_class_groups": int(((counts["n_coding"] == 0) | (counts["n_ncRNA"] == 0)).sum()),
        "sequences_per_group": {"min": int(total.min()), "median": float(total.median()), "max": int(total.max())},
        "largest_group_share": float(total.max() / total.sum()),
    }
    return summary, counts.reset_index()


def fold_class_counts(y, groups, cv, seed, stratify):
    """Class counts of each CV validation fold; warns when a fold lacks a class."""
    from app.training.modules.tuning import make_folds

    placeholder = np.zeros(len(y))
    rows = []
    for i, (_, val) in enumerate(make_folds(groups, cv, seed, stratify).split(placeholder, y, groups)):
        n1 = int(y[val].sum())
        rows.append({"fold": i, "n_coding": int(len(val) - n1), "n_ncRNA": n1})
        if n1 == 0 or n1 == len(val):
            logger.warning("CV fold %d contains a single class", i)
    return rows


def count_records(path: str | Path, exclude: frozenset = frozenset()) -> int:
    """Records of a FASTA, read line by line because the file can be gigabytes.

    With ``exclude`` the declared assemblies are not counted, which is what makes a 1:1 draw come
    out 1:1: the count that sets ``k`` has to be the count that survives ``build_table``.
    """
    total = 0
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if not line.startswith(">"):
                continue
            if exclude and is_excluded(assembly_from_header(line[1:].strip()), exclude):
                continue
            total += 1
    return total


def sample_fasta_records(path: str | Path, k: int, seed: int = DEFAULT_SEED,
                         exclude: frozenset = frozenset()) -> bytes:
    """Uniform random sample of ``k`` records of a FASTA, read in one streaming pass.

    Reservoir sampling: memory is proportional to ``k``, not to the file, so a multi-GB
    FASTA is fine. The same ``seed`` gives the same sample. ``k`` >= records returns all.

    A record of an ``exclude``d assembly can never be drawn: it is skipped here rather than dropped
    later by ``build_table``, so the sample holds exactly ``k`` usable records. Dropping it later
    instead would shrink one class of a balanced draw by a seed-dependent amount, since the other
    class loses its own excluded records independently.
    """
    rng = random.Random(seed)
    reservoir: list = []
    current: list = []
    seen = 0

    def flush():
        nonlocal seen, current
        if not current:
            return
        header = current[0][1:].decode("utf-8", "replace").strip()
        record = b"".join(current)
        current = []
        if exclude and is_excluded(assembly_from_header(header), exclude):
            return
        if len(reservoir) < k:
            reservoir.append(record)
        else:
            j = rng.randint(0, seen)
            if j < k:
                reservoir[j] = record
        seen += 1

    with open(path, "rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                flush()
                current = [line]
            elif current:
                current.append(line if line.endswith(b"\n") else line + b"\n")
        flush()
    return b"".join(reservoir)
