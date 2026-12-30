"""Step 17: every count of the workflow diagram comes from a file, and the stages must subtract.

The reports are written here by step 9's own functions, so a change in their format breaks these
tests instead of silently drawing the wrong number.
"""
import json

import pandas as pd
import pytest

from app.training.s09_dataset_summary import clstr_lines, tally_fasta
from app.training.s17_workflow_figure import draw, load_workflow, main, read_chain


def clstr(path, clusters):
    """A CD-HIT report with one cluster per size given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        f">Cluster {i}\n" + "".join(f"{j}\t90nt, >s{j}... {'*' if j == 0 else 'at +/95%'}\n" for j in range(size))
        for i, size in enumerate(clusters)))
    return path


@pytest.fixture
def project(tmp_path):
    """Both chains, small: 7 ncRNA -> 4 -> 3 -> 2 and 10 CDS -> 6 -> 5 -> 3, archaea aside."""
    clustering, launch = tmp_path / "clustering", tmp_path / "launch"
    clustering.mkdir()
    for name, species, pooled in (("ncrna", [3, 2, 1, 1], [2, 1, 1]), ("coding", [4, 2, 1, 1, 1, 1], [2, 1, 1, 1, 1])):
        folder = tmp_path / name
        clstr(folder / "per_species" / "archaeoglobus_fulgidus.clstr", [5, 5])
        clstr(folder / "per_species" / "escherichia_coli.clstr", species)
        final = clstr(folder / "final.clstr", pooled)
        (clustering / f"clustering_chain_{name}.txt").write_text(
            "\n".join(clstr_lines([folder / "per_species", final], {"archaeoglobus"})))
    fasta = tmp_path / "retrieved.fasta"
    fasta.write_text("".join(f">ENSB:{i}|Escherichia_coli_gca_00000000{i % 2}.A.ncrna.fa\nACGT\n" for i in range(7)))
    (clustering / "assemblies_retrieved.txt").write_text("\n".join(tally_fasta(fasta).lines()))
    (tmp_path / "species.txt").write_text("#name\tspecies\na\ta\nb\tb\nc\tc\n")

    stats = {"ncRNA": {"skipped_excluded": 1, "skipped_invalid": 0, "skipped_short": 0},
             "coding_protein": {"skipped_excluded": 1, "skipped_invalid": 1, "skipped_short": 0}}
    for phase, n_coding in (("full", 3), ("balanced_fit", 2)):
        (launch / phase).mkdir(parents=True)
        (launch / phase / "run_config.json").write_text(json.dumps({
            "cv": 5, "parse_stats": stats,
            "provenance": {"excluded_assemblies": {"labels": ["Bacillus_subtilis_best7613"]}}}))
        pd.DataFrame({"group": ["Escherichia_coli"], "n_coding": [n_coding], "n_ncRNA": [2]}).to_csv(
            launch / phase / "species_counts.csv", index=False)
    pd.DataFrame({"model": ["svm", "xgboost"], "cv_f1": [0.8, 0.9]}).to_csv(
        launch / "balanced_fit" / "results.csv", index=False)
    return tmp_path


def load(project):
    return load_workflow(project / "launch", project / "clustering", project / "species.txt")


def test_the_archaea_are_left_out_of_both_passes(project):
    assert read_chain(project / "clustering" / "clustering_chain_ncrna.txt") == (7, 4, 4, 3)


def test_every_count_comes_from_its_file(project):
    flow = load(project)
    assert (flow.release_assemblies, flow.assemblies) == (3, 2)
    assert tuple(flow.chains["coding_protein"]) == (10, 6, 5, 1, 1, 3)
    assert (flow.complete, flow.balanced) == ((2, 3, 1), (2, 2, 1))
    assert (flow.exclusion, flow.winner, flow.models) == (
        r"$\mathit{B.\ subtilis}$" + "\nBEST7613", "XGBoost", ["SVM", "XGBoost"])


def test_a_chain_that_does_not_close_is_refused(project):
    counts = project / "launch" / "full" / "species_counts.csv"
    pd.read_csv(counts).assign(n_coding=4).to_csv(counts, index=False)
    with pytest.raises(SystemExit, match="are not the 4"):
        load(project)


def test_passes_that_do_not_follow_each_other_are_refused(project):
    report = project / "clustering" / "clustering_chain_ncrna.txt"
    head, tail = report.read_text().rsplit("input sequences", 1)
    report.write_text(head + "input sequences" + tail.replace("4", "9", 1))
    with pytest.raises(SystemExit, match="pooled pass read 9"):
        load(project)


def test_the_model_boxes_cite_the_steps_of_the_methodology_figure(project):
    """A reader who wants the search, the threshold rule or why XGBoost goes to the other figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    draw(ax, load(project), 180.0, 76.0, " of Fig. 2")
    drawn = {text.get_text() for text in ax.texts}
    plt.close(fig)
    assert {"step 4 of Fig. 2", "step 5 of Fig. 2"} <= drawn


def test_without_that_number_the_boxes_carry_no_step_at_all(project):
    """A bare "step 4" names a numbering the manuscript may not use, so it is not drawn unasked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    draw(ax, load(project), 180.0, 76.0, "")
    drawn = {text.get_text() for text in ax.texts}
    plt.close(fig)
    assert not [text for text in drawn if text.startswith("step ")]


def test_the_figure_and_its_record_are_written_in_the_run(project):
    assert main(["--run", str(project / "launch"), "--clustering", str(project / "clustering"),
                 "--species-table", str(project / "species.txt")]) == 0
    record = json.loads((project / "launch" / "full" / "s17_workflow_figure" / "fig_workflow.prov.json").read_text())
    assert len(record["inputs"]) == 9
