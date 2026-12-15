"""Behaviour tests for run manifests (ONTraC.manifest) and the directory checks built on them."""

from optparse import Values
from pathlib import Path

import pytest
import yaml

from ONTraC.manifest import (
    MANIFEST_FILES,
    StepDirError,
    check_lineage,
    check_step_dir,
    read_manifest,
    records_run,
    run_manifest,
)
from ONTraC.optparser._IO import validate_step_dirs
from ONTraC.version import __version__

SAMPLE_FILES = ("EdgeIndex", "Features", "NicheWeightMatrix")


def _nn_files(samples=("S1", "S2")):
    """Files a minimal NN step writes, as {relative path: content}."""
    data, files = [], {"meta_data.csv": "Cell_ID,Sample\nc1,S1\n"}
    for s in samples:
        entry = {
            "Name": s,
            "EdgeIndex": f"{s}_EdgeIndex.csv.gz",
            "Features": f"{s}_CellTypeComposition.csv.gz",
            "NicheWeightMatrix": f"{s}_NicheWeightMatrix.npz",
        }
        data.append(entry)
        for key in SAMPLE_FILES:
            files[entry[key]] = f"{s}-{key}"
    files["samples.yaml"] = yaml.dump({"Data": data})
    return files


def _write(directory: Path, files):
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_text(content, newline="")  # keep on-disk sizes equal to len(content) on Windows


def _run_nn(nn_dir: Path, files=None, options=None):
    """Run a fake NN step under a manifest and return its run id."""
    with run_manifest("NN", nn_dir, options=options) as run_id:
        _write(nn_dir, files if files is not None else _nn_files())
    return run_id


def _run_gnn(gnn_dir: Path, nn_dir: Path):
    with run_manifest("GNN", gnn_dir, inputs={"NN_dir": nn_dir}) as run_id:
        _write(gnn_dir, {"consolidate_out_adj.csv.gz": "adj", "niche_level_niche_cluster.csv.gz": "nc"})
    return run_id


# ------------------------------------
# Writing
# ------------------------------------
def test_completed_manifest_records_version_parameters_and_outputs(tmp_path):
    options = Values({"n_neighbors": 50, "NN_dir": tmp_path / "NN", "dims": (1, 2)})
    run_id = _run_nn(tmp_path / "NN", options=options)

    manifest = read_manifest(tmp_path / "NN", "NN")
    assert manifest["status"] == "completed"
    assert manifest["step"] == "NN"
    assert manifest["run_id"] == run_id
    assert manifest["ontrac_version"] == __version__
    assert manifest["parameters"] == {"n_neighbors": 50, "NN_dir": str(tmp_path / "NN"), "dims": [1, 2]}
    recorded = {o["path"]: o["size"] for o in manifest["outputs"]}
    assert recorded == {name: len(content) for name, content in _nn_files().items()}
    assert not set(MANIFEST_FILES.values()) & set(recorded)


def test_outputs_exclude_files_left_from_an_earlier_run(tmp_path):
    _write(tmp_path / "NN", {"stale.csv": "old"})
    _run_nn(tmp_path / "NN")
    paths = [o["path"] for o in read_manifest(tmp_path / "NN", "NN")["outputs"]]
    assert "stale.csv" not in paths
    assert "samples.yaml" in paths


def test_outputs_include_files_in_subdirectories(tmp_path):
    with run_manifest("GNN", tmp_path / "GNN"):
        (tmp_path / "GNN" / "ckpt").mkdir()
        (tmp_path / "GNN" / "ckpt" / "epoch_1.pt").write_text("x")
    assert [o["path"] for o in read_manifest(tmp_path / "GNN", "GNN")["outputs"]] == ["ckpt/epoch_1.pt"]


def test_failed_run_is_recorded_and_error_propagates(tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        with run_manifest("GNN", tmp_path / "GNN"):
            raise RuntimeError("boom")
    manifest = read_manifest(tmp_path / "GNN", "GNN")
    assert manifest["status"] == "failed"
    assert manifest["error"] == "RuntimeError: boom"


def test_rerun_replaces_completed_manifest_with_running(tmp_path):
    """A rerun that is killed mid-way must not leave the earlier 'completed' manifest in place."""
    _run_nn(tmp_path / "NN")
    with run_manifest("NN", tmp_path / "NN"):
        assert read_manifest(tmp_path / "NN", "NN")["status"] == "running"


def test_inputs_record_upstream_run_id(tmp_path):
    nn_run = _run_nn(tmp_path / "NN")
    _run_gnn(tmp_path / "GNN", tmp_path / "NN")
    recorded = read_manifest(tmp_path / "GNN", "GNN")["inputs"]["NN_dir"]
    assert recorded["run_id"] == nn_run
    assert recorded["step"] == "NN"


def test_records_run_decorator_uses_option_dirs(tmp_path):

    @records_run("GNN", "GNN_dir", input_options=("NN_dir",))
    def fake_gnn(options):
        _write(Path(options.GNN_dir), {"consolidate_out_adj.csv.gz": "adj"})
        return "done"

    _run_nn(tmp_path / "NN")
    options = Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "GNN")})
    assert fake_gnn(options=options) == "done"
    manifest = read_manifest(tmp_path / "GNN", "GNN")
    assert manifest["status"] == "completed"
    assert manifest["inputs"]["NN_dir"]["path"] == str(tmp_path / "NN")


# ------------------------------------
# Checking
# ------------------------------------
def test_check_accepts_completed_nn_dir(tmp_path):
    _run_nn(tmp_path / "NN")
    result = check_step_dir(tmp_path / "NN", "NN")
    assert result.problems == []
    assert result.warnings == []


def test_check_missing_and_empty_dir(tmp_path):
    assert check_step_dir(tmp_path / "nope", "NN").problems == [
        f'The niche network directory ({tmp_path / "nope"}) does not exist.'
    ]
    (tmp_path / "empty").mkdir()
    assert check_step_dir(tmp_path / "empty", "NN").problems == [
        f'The niche network directory ({tmp_path / "empty"}) is empty.'
    ]


def test_check_reports_unfinished_run(tmp_path):
    with run_manifest("NN", tmp_path / "NN"):
        _write(tmp_path / "NN", _nn_files())
        problems = check_step_dir(tmp_path / "NN", "NN").problems
    assert len(problems) == 1 and "has not finished" in problems[0]


def test_check_reports_failed_run(tmp_path):
    with pytest.raises(ValueError):
        with run_manifest("NN", tmp_path / "NN"):
            _write(tmp_path / "NN", {"meta_data.csv": "x"})
            raise ValueError("bad input")
    problems = check_step_dir(tmp_path / "NN", "NN").problems
    assert problems == ["The ONTraC_NN run that wrote this directory failed: ValueError: bad input"]


def test_check_reports_wrong_step(tmp_path):
    _run_nn(tmp_path / "NN")
    _run_gnn(tmp_path / "GNN", tmp_path / "NN")
    assert check_step_dir(tmp_path / "GNN", "NN").problems == [
        f'The directory ({tmp_path / "GNN"}) holds a GNN output, not a niche network output.'
    ]


def test_check_reports_deleted_and_changed_outputs(tmp_path):
    _run_nn(tmp_path / "NN")
    (tmp_path / "NN" / "S1_NicheWeightMatrix.npz").unlink()
    (tmp_path / "NN" / "S2_EdgeIndex.csv.gz").write_text("truncated!!!!!!!!!!!!")
    problems = check_step_dir(tmp_path / "NN", "NN").problems
    assert "S1_NicheWeightMatrix.npz is listed in the run manifest but missing." in problems
    assert any(p.startswith("S2_EdgeIndex.csv.gz has changed since the run") for p in problems)


def test_check_reports_needed_file_the_run_did_not_write(tmp_path):
    files = _nn_files()
    del files["S2_CellTypeComposition.csv.gz"]
    _run_nn(tmp_path / "NN", files=files)
    assert check_step_dir(tmp_path / "NN", "NN").problems == ["S2_CellTypeComposition.csv.gz is missing."]


def test_check_flags_needed_file_left_over_from_earlier_run(tmp_path):
    _write(tmp_path / "NN", {"S2_CellTypeComposition.csv.gz": "old"})
    files = _nn_files()
    del files["S2_CellTypeComposition.csv.gz"]
    _run_nn(tmp_path / "NN", files=files)
    problems = check_step_dir(tmp_path / "NN", "NN").problems
    assert len(problems) == 1 and "not written by the recorded run" in problems[0]


def test_check_warns_on_version_mismatch(tmp_path):
    _run_nn(tmp_path / "NN")
    path = tmp_path / "NN" / MANIFEST_FILES["NN"]
    manifest = yaml.safe_load(path.read_text())
    manifest["ontrac_version"] = "0.0.1"
    path.write_text(yaml.safe_dump(manifest))
    result = check_step_dir(tmp_path / "NN", "NN")
    assert result.problems == []
    assert any("written by ONTraC 0.0.1" in w for w in result.warnings)


def test_check_gnn_dir_requires_cluster_and_adjacency_files(tmp_path):
    _run_nn(tmp_path / "NN")
    _run_gnn(tmp_path / "GNN", tmp_path / "NN")
    assert check_step_dir(tmp_path / "GNN", "GNN").problems == []
    with run_manifest("GNN", tmp_path / "GNN2"):
        _write(tmp_path / "GNN2", {"consolidate_out_adj.csv.gz": "adj"})
    assert check_step_dir(tmp_path / "GNN2", "GNN").problems == ["niche_level_niche_cluster.csv.gz is missing."]


@pytest.mark.parametrize(
    "missing, expected",
    [
        ("meta_data.csv", "meta_data.csv.gz or meta_data.csv is missing."),
        ("S1_NicheWeightMatrix.npz", "S1_NicheWeightMatrix.npz is missing."),
    ],
)
def test_legacy_dir_without_manifest_checks_files_and_warns(tmp_path, missing, expected):
    files = _nn_files()
    _write(tmp_path / "NN", files)
    result = check_step_dir(tmp_path / "NN", "NN")
    assert result.problems == []
    assert any(f"has no {MANIFEST_FILES['NN']}" in w for w in result.warnings)

    (tmp_path / "NN" / missing).unlink()
    assert check_step_dir(tmp_path / "NN", "NN").problems == [expected]


def test_lineage_warns_when_gnn_was_trained_on_another_nn_run(tmp_path):
    _run_nn(tmp_path / "NN")
    _run_gnn(tmp_path / "GNN", tmp_path / "NN")
    nn_check, gnn_check = check_step_dir(tmp_path / "NN", "NN"), check_step_dir(tmp_path / "GNN", "GNN")
    assert check_lineage(gnn_check, nn_check, "NN_dir") == []

    _run_nn(tmp_path / "NN")  # NN rebuilt after GNN was trained
    warnings = check_lineage(gnn_check, check_step_dir(tmp_path / "NN", "NN"), "NN_dir")
    assert len(warnings) == 1 and "may not match" in warnings[0]


# ------------------------------------
# Command-line validator
# ------------------------------------
def test_validate_step_dirs_exits_on_bad_dir_and_passes_good(tmp_path):
    _run_nn(tmp_path / "NN")
    _run_gnn(tmp_path / "GNN", tmp_path / "NN")
    validate_step_dirs(Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "GNN")}), steps=("NN", "GNN"))

    with pytest.raises(SystemExit):
        validate_step_dirs(
            Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "NN")}), steps=("NN", "GNN")
        )


# ------------------------------------
# Step functions called directly (API without options_validate)
# ------------------------------------
def _fake_gnn():

    @records_run("GNN", "GNN_dir", input_options=("NN_dir",))
    def fake_gnn(options):
        _write(Path(options.GNN_dir), {"consolidate_out_adj.csv.gz": "adj"})

    return fake_gnn


def test_step_function_raises_catchable_error_for_bad_input_dir(tmp_path):
    options = Values({"NN_dir": str(tmp_path / "NN_r1"), "GNN_dir": str(tmp_path / "GNN")})
    with pytest.raises(StepDirError, match=r"NN_r1\) does not exist") as info:
        _fake_gnn()(options=options)
    assert isinstance(info.value, ValueError)
    # the step never started: no output directory, no manifest
    assert not (tmp_path / "GNN").exists()


def test_step_function_rejects_failed_upstream_run(tmp_path):
    with pytest.raises(RuntimeError):
        with run_manifest("NN", tmp_path / "NN"):
            _write(tmp_path / "NN", _nn_files())
            raise RuntimeError("killed")
    options = Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "GNN")})
    with pytest.raises(StepDirError, match="failed: RuntimeError: killed"):
        _fake_gnn()(options=options)


def test_step_function_runs_on_valid_input_dir(tmp_path):
    _run_nn(tmp_path / "NN")
    _fake_gnn()(options=Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "GNN")}))
    assert read_manifest(tmp_path / "GNN", "GNN")["status"] == "completed"


def test_warning_is_logged_once_across_validator_and_step(tmp_path, capsys):
    _write(tmp_path / "NN", _nn_files())  # no manifest -> "older ONTraC" warning
    options = Values({"NN_dir": str(tmp_path / "NN"), "GNN_dir": str(tmp_path / "GNN")})
    validate_step_dirs(options, steps=("NN",))
    _fake_gnn()(options=options)
    assert capsys.readouterr().err.count(f"has no {MANIFEST_FILES['NN']}") == 1


# ------------------------------------
# One directory shared by all steps
# ------------------------------------
def test_steps_sharing_one_directory_keep_separate_manifests(tmp_path):
    """ONTraC allows --NN-dir, --GNN-dir and --NT-dir to be the same directory."""
    out = tmp_path / "out"
    nn_run = _run_nn(out)
    _run_gnn(out, out)
    assert check_step_dir(out, "NN").problems == []
    assert check_step_dir(out, "GNN").problems == []
    assert read_manifest(out, "GNN")["inputs"]["NN_dir"]["run_id"] == nn_run
    gnn_outputs = {o["path"] for o in read_manifest(out, "GNN")["outputs"]}
    assert gnn_outputs == {"consolidate_out_adj.csv.gz", "niche_level_niche_cluster.csv.gz"}
