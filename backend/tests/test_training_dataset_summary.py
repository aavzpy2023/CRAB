"""Step 9: the four units it counts must stay four different numbers.

The step exists because a strain count was once published as an assembly count, so the tests pin the
distinction on data built to break it: one strain sequenced twice, and two strains of one species.
They also pin that an exclusion is counted and not applied, and that an accession check answers with
a real presence rather than an assumption.
"""
import re

from app.training.s09_dataset_summary import clstr_lines, main, strain_from_label, tally_fasta

#: Two assemblies of one strain, a second strain of the same species, and a different species.
LABELS = (
    "Escherichia_coli_str_k_12_gca_000001",
    "Escherichia_coli_str_k_12_gca_000002",
    "Escherichia_coli_str_b_gca_000003",
    "Vibrio_cholerae_gca_000004",
)


def fasta(path, labels=LABELS, suffix="cds.all.fa", per_label=2):
    records = []
    for index, label in enumerate(labels):
        for i in range(per_label):
            records.append(f">ENSB:id{index}{i}|{label}.ASM1v1.{suffix}\nACGTACGTACGT\n")
    path.write_text("".join(records))
    return path


def rows_in(text):
    """The report's ``label  number`` lines, read without depending on how wide its columns are."""
    found = {}
    for line in text.splitlines():
        match = re.match(r"\s{2,}(\S.*?)\s{2,}([\d,]+)$", line)
        if match:
            found.setdefault(match.group(1), int(match.group(2).replace(",", "")))
    return found


def rows(path):
    return rows_in(path.read_text())


def ordered_rows(lines):
    """Every ``label  number`` row in order, since a report nests blocks that repeat a label."""
    found = []
    for line in lines:
        match = re.match(r"\s{2,}(\S.*?)\s{2,}([\d,]+)$", line)
        if match:
            found.append((match.group(1), int(match.group(2).replace(",", ""))))
    return found


def clstr(path, clusters):
    """A CD-HIT report of ``clusters``, each given as its number of member sequences."""
    out = []
    identifier = 0
    for number, members in enumerate(clusters):
        out.append(f">Cluster {number}")
        for member in range(members):
            tail = "*" if member == 0 else "at +/95.00%"
            out.append(f"{member}\t120nt, >id{identifier}... {tail}")
            identifier += 1
    path.write_text("\n".join(out) + "\n")
    return path


def test_strains_assemblies_and_species_are_three_different_counts(tmp_path):
    tally = tally_fasta(fasta(tmp_path / "nc.fa"))
    assert tally.records == 8
    assert len(tally.assemblies) == 4
    assert len(tally.strains) == 3  # the k_12 strain was sequenced twice
    assert len(tally.species) == 2


def test_a_declared_exclusion_is_counted_and_not_applied(tmp_path):
    exclude = frozenset({"Escherichia_coli_str_b"})
    tally = tally_fasta(fasta(tmp_path / "nc.fa"), exclude)
    assert tally.excluded == 2
    assert tally.records == 8  # still every record: the report says what would go, nothing is dropped
    assert len(tally.assemblies) == 4


def test_every_unit_is_counted_on_both_sides_of_the_exclusion(tmp_path):
    """Audit r3 N1: the sequence rows were net of the exclusion and the unit rows were not.

    An exclusion names an assembly, so the three units do not all move together: E. coli keeps two
    assemblies of its other strain, so the species survives while one assembly and one strain go.
    """
    exclude = frozenset({"Escherichia_coli_str_b"})
    tally = tally_fasta(fasta(tmp_path / "nc.fa"), exclude)
    assert (len(tally.assemblies), len(tally.kept_assemblies)) == (4, 3)
    assert (len(tally.strains), len(tally.kept_strains)) == (3, 2)
    assert (len(tally.species), len(tally.kept_species)) == (2, 2)


def test_the_report_prints_both_sides_of_the_exclusion(tmp_path):
    listed = tmp_path / "excluded.txt"
    listed.write_text("# the engineered strain\nEscherichia_coli_str_b\n")
    out = tmp_path / "summary.txt"
    assert main(["--ncrna", str(fasta(tmp_path / "nc.fa", suffix="ncrna.fa_strain1.fa")),
                 "--coding", str(fasta(tmp_path / "cds.fa")), "--out", str(out),
                 "--exclude-file", str(listed)]) == 0
    counted = rows(out)
    assert counted["dropped by the exclusions"] == 2
    assert counted["remaining"] == 6
    assert counted["genome assemblies"] == 4
    assert counted["genome assemblies remaining"] == 3
    assert counted["strain designations remaining"] == 2
    assert counted["binomial species remaining"] == 2


def test_the_strain_of_a_label_without_an_accession_is_the_label(tmp_path):
    assert strain_from_label("Escherichia_coli_str_k_12_gca_000001") == "Escherichia_coli_str_k_12"
    assert strain_from_label("Escherichia_coli") == "Escherichia_coli"
    assert strain_from_label("") is None


def test_the_report_counts_a_folder_from_its_file_names(tmp_path):
    folder = tmp_path / "downloads"
    folder.mkdir()
    for label in LABELS:
        (folder / f"{label}.ASM1v1.cds.all.fa").write_text(">x\nACGT\n")
    (folder / "notes.txt").write_text("ignored")
    out = tmp_path / "summary.txt"
    assert main(["--no-fasta", "--dir", str(folder), "--out", str(out),
                 "--exclude-file", str(tmp_path / "absent.txt")]) == 0
    counted = rows(out)
    assert counted["files"] == 4  # notes.txt is not a FASTA
    assert counted["genome assemblies"] == 4
    assert counted["strain designations"] == 3
    assert counted["binomial species"] == 2


def test_an_accession_check_reports_presence_and_absence(tmp_path):
    listed = tmp_path / "wanted.txt"
    listed.write_text("GCA_000004.1\n# a comment\ngca_999999\n")
    out = tmp_path / "summary.txt"
    assert main(["--ncrna", str(fasta(tmp_path / "nc.fa", suffix="ncrna.fa_strain1.fa")),
                 "--coding", str(fasta(tmp_path / "cds.fa", labels=LABELS[:1])),
                 "--check-gca", str(listed), "--out", str(out),
                 "--exclude-file", str(tmp_path / "absent.txt")]) == 0
    counted = rows(out)
    assert counted["accessions listed"] == 2
    assert counted["present in nc"] == 1  # Vibrio is there, under its versioned accession
    assert counted["present in cds"] == 0  # that file holds only k_12


def test_a_folder_and_the_fasta_built_from_it_are_never_united(tmp_path):
    """The two describe one collection at two stages; their union would read as the data used."""
    folder = tmp_path / "downloads"
    folder.mkdir()
    for label in LABELS:
        (folder / f"{label}.ASM1v1.cds.all.fa").write_text(">x\nACGT\n")
    out = tmp_path / "summary.txt"
    assert main(["--ncrna", str(fasta(tmp_path / "nc.fa", labels=LABELS[:1])),
                 "--coding", str(fasta(tmp_path / "cds.fa", labels=LABELS[:2])),
                 "--dir", str(folder), "--out", str(out),
                 "--exclude-file", str(tmp_path / "absent.txt")]) == 0
    text = out.read_text()
    assert "ALL FASTA TOGETHER" in text
    assert "ALL FOLDERS TOGETHER" not in text  # only one folder: nothing to unite
    # The FASTA union is the two FASTA alone, so the folder's four assemblies do not reach it.
    section = text.split("ALL FASTA TOGETHER", 1)[1]
    assert rows_in(section)["genome assemblies"] == 2



def test_a_clstr_report_is_read_as_input_clusters_and_representatives(tmp_path):
    report = clstr(tmp_path / "escherichia_coli_cluster90.fasta.clstr", [3, 1, 2])
    found = dict(ordered_rows(clstr_lines([report], set())))
    assert found["input sequences"] == 6  # every member line, collapsed ones included
    assert found["clusters"] == 3
    assert found["representatives kept"] == 3  # one per cluster, the line ending in *


def test_the_genus_subtotal_and_the_remainder_add_up_to_the_whole(tmp_path):
    """The remainder is what entered the next clustering pass, so it must not be derived by hand."""
    clstr(tmp_path / "archaeoglobus_fulgidus_cluster90.fasta.clstr", [3, 2])
    clstr(tmp_path / "escherichia_coli_cluster90.fasta.clstr", [4, 1, 2])
    clstr(tmp_path / "vibrio_cholerae_cluster90.fasta.clstr", [2])
    found = ordered_rows(clstr_lines([tmp_path], {"archaeoglobus"}))
    whole, listed, rest = found[:4], found[4:8], found[8:12]
    assert dict(whole) == {"reports read": 3, "input sequences": 14, "clusters": 6,
                           "representatives kept": 6}
    assert dict(listed) == {"reports read": 1, "input sequences": 5, "clusters": 2,
                            "representatives kept": 2}
    assert dict(rest) == {"reports read": 2, "input sequences": 9, "clusters": 4,
                          "representatives kept": 4}
    for key in ("reports read", "input sequences", "clusters", "representatives kept"):
        assert dict(whole)[key] == dict(listed)[key] + dict(rest)[key]


def test_a_genus_that_is_not_there_leaves_the_report_without_a_subtotal(tmp_path):
    clstr(tmp_path / "escherichia_coli_cluster90.fasta.clstr", [2, 1])
    text = "\n".join(clstr_lines([tmp_path], {"methanosarcina"}))
    assert "of methanosarcina" not in text  # no empty subtotal to mistake for a measured zero
    assert "leaving" not in text
