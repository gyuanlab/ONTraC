from ONTraC.constants import IO_OPTIONS
from ONTraC.optparser._IO import IOOptionsCollection, io_dicts_to_io_options_collection


def test_ontrac_ioc() -> None:
    """
    Test the IO options collection for ONTraC.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("input")
    assert ioc.get_io_option_attr("input") == "required"
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "overwrite"
    assert ioc.has_io_option("GNN_dir")
    assert ioc.get_io_option_attr("GNN_dir") == "overwrite"
    assert ioc.has_io_option("NT_dir")
    assert ioc.get_io_option_attr("NT_dir") == "overwrite"
    # wrong options
    assert not ioc.has_io_option("output")
    assert not ioc.has_io_option("log")


def test_ontrac_nn_ioc() -> None:
    """
    Test the IO options collection for ONTraC_NN.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC_NN"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("input")
    assert ioc.get_io_option_attr("input") == "required"
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "overwrite"
    # wrong options
    assert not ioc.has_io_option("GNN_dir")
    assert not ioc.has_io_option("NT_dir")
    assert not ioc.has_io_option("output")
    assert not ioc.has_io_option("log")


def test_ontrac_gnn_ioc() -> None:
    """
    Test the IO options collection for ONTraC_GNN.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC_GNN"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "required"
    assert ioc.has_io_option("GNN_dir")
    assert ioc.get_io_option_attr("GNN_dir") == "overwrite"
    # wrong options
    assert not ioc.has_io_option("input")
    assert not ioc.has_io_option("NT_dir")
    assert not ioc.has_io_option("output")
    assert not ioc.has_io_option("log")


def test_ontrac_nt_ioc() -> None:
    """
    Test the IO options collection for ONTraC_NT.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC_NT"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "required"
    assert ioc.has_io_option("GNN_dir")
    assert ioc.get_io_option_attr("GNN_dir") == "required"
    assert ioc.has_io_option("NT_dir")
    assert ioc.get_io_option_attr("NT_dir") == "overwrite"
    # wrong options
    assert not ioc.has_io_option("input")
    assert not ioc.has_io_option("output")
    assert not ioc.has_io_option("log")


def test_ontrac_gt_ioc() -> None:
    """
    Test the IO options collection for ONTraC_GT.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC_GT"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "required"
    assert ioc.has_io_option("GNN_dir")
    assert ioc.get_io_option_attr("GNN_dir") == "overwrite"
    assert ioc.has_io_option("NT_dir")
    assert ioc.get_io_option_attr("NT_dir") == "overwrite"
    # wrong options
    assert not ioc.has_io_option("input")
    assert not ioc.has_io_option("output")
    assert not ioc.has_io_option("log")


def test_ontrac_analysis_ioc() -> None:
    """
    Test the IO options collection for ONTraC_analysis.
    """

    ioc = io_dicts_to_io_options_collection(IO_OPTIONS["ONTraC_analysis"])
    assert isinstance(ioc, IOOptionsCollection)
    assert ioc.has_io_option("NN_dir")
    assert ioc.get_io_option_attr("NN_dir") == "required"
    assert ioc.has_io_option("GNN_dir")
    assert ioc.get_io_option_attr("GNN_dir") == "optional"
    assert ioc.has_io_option("NT_dir")
    assert ioc.get_io_option_attr("NT_dir") == "optional"
    assert ioc.has_io_option("output")
    assert ioc.get_io_option_attr("output") == "optional-overwrite"
    assert ioc.has_io_option("log")
    assert ioc.get_io_option_attr("log") == "optional"
    assert ioc.has_io_option("input")
    assert ioc.get_io_option_attr("input") == "removed"


def test_io_options():
    """Run all IO option collection tests in one convenience entrypoint."""

    test_ontrac_ioc()
    test_ontrac_nn_ioc()
    test_ontrac_gnn_ioc()
    test_ontrac_nt_ioc()
    test_ontrac_gt_ioc()
    test_ontrac_analysis_ioc()


# ------------------------------------
# Upstream directories must exist and are never created
# ------------------------------------
def _write_nn_dir(nn_dir, samples=("S1", "S2")):
    """Build a minimal ONTraC_NN output directory (without a run manifest)."""
    import yaml

    nn_dir.mkdir(parents=True, exist_ok=True)
    (nn_dir / "meta_data.csv").write_text("Cell_ID,Sample\nc1,S1\n")
    data = []
    for s in samples:
        entry = {
            "Name": s,
            "EdgeIndex": f"{s}_EdgeIndex.csv.gz",
            "Features": f"{s}_CellTypeComposition.csv.gz",
            "NicheWeightMatrix": f"{s}_NicheWeightMatrix.npz",
        }
        data.append(entry)
        for f in (entry["EdgeIndex"], entry["Features"], entry["NicheWeightMatrix"]):
            (nn_dir / f).write_bytes(b"")
    (nn_dir / "samples.yaml").write_text(yaml.dump({"Data": data}))
    return nn_dir


def _dir_options(nn_dir, gnn_dir):
    from optparse import Values

    options = Values()
    options.NN_dir = str(nn_dir)
    options.GNN_dir = str(gnn_dir)
    return options


def test_gnn_rejects_missing_nn_dir_without_creating_it(tmp_path):
    import pytest

    from ONTraC.optparser._IO import validate_io_options

    nn_dir = tmp_path / "run_NN_r1"
    with pytest.raises(SystemExit):
        validate_io_options(options=_dir_options(nn_dir, tmp_path / "GNN"), io_options=IO_OPTIONS["ONTraC_GNN"])
    # the old behaviour silently created this directory, which hid the wrong path
    assert not nn_dir.exists()


def test_nt_rejects_missing_gnn_dir_without_creating_it(tmp_path):
    import pytest

    from ONTraC.optparser._IO import validate_io_options

    gnn_dir = tmp_path / "GNN_typo"
    options = _dir_options(_write_nn_dir(tmp_path / "NN"), gnn_dir)
    options.NT_dir = str(tmp_path / "NT")
    with pytest.raises(SystemExit):
        validate_io_options(options=options, io_options=IO_OPTIONS["ONTraC_NT"])
    assert not gnn_dir.exists()


def test_gnn_accepts_existing_nn_dir(tmp_path):
    from ONTraC.optparser._IO import validate_io_options

    gnn_dir = tmp_path / "GNN"
    validate_io_options(
        options=_dir_options(_write_nn_dir(tmp_path / "NN"), gnn_dir), io_options=IO_OPTIONS["ONTraC_GNN"]
    )
    assert gnn_dir.is_dir()


def test_get_meta_data_file_names_the_wrong_dir(tmp_path):
    import pytest

    from ONTraC.utils import get_meta_data_file

    with pytest.raises(ValueError, match="does not exist.*--NN-dir"):
        get_meta_data_file(tmp_path / "run_NN_r1")
