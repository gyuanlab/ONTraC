"""Regression coverage for the optional STdeconvolve expression output."""

import shlex
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from ONTraC.external import deconvolution
from ONTraC.preprocessing.pp_control import preprocessing_nn


@pytest.fixture
def expression():
    """Raw input is gene by spot; include IDs that R changes to dots."""
    return pd.DataFrame(
        [[60, 80], [90, 70], [40, 50]],
        index=["gene-a", "gene-b", "gene-c"],
        columns=["spot-1", "spot-2"],
    )


@pytest.fixture
def fake_rscript(monkeypatch):
    """Emit R write.table output, with a profile only when requested."""

    def run(cmd, **kwargs):
        args = shlex.split(cmd) if isinstance(cmd, str) else cmd
        output = Path(args[4])
        (output / args[5]).write_text('"1","2"\n"spot.1",0.75,0.25\n"spot.2",0.1,0.9\n')
        if len(args) == 7:
            (output / args[6]).write_text('"gene-a","gene-b"\n"1",800,200\n"2",100,900\n')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(deconvolution.subprocess, "run", run)


@pytest.mark.parametrize("gen_ct_embedding", [False, True])
def test_deconvolution_optional_expression_output(tmp_path, expression, fake_rscript, gen_ct_embedding):
    result = deconvolution.apply_STdeconvolve(tmp_path, expression, 2, gen_ct_embedding)

    expected = pd.DataFrame(
        [[0.75, 0.25], [0.1, 0.9]],
        index=pd.Index(expression.columns, name="Spot_ID"),
        columns=["1", "2"],
    )
    pd.testing.assert_frame_equal(result, expected)
    profile = tmp_path / "celltype_x_gene_deconvolution.csv"
    assert profile.exists() == gen_ct_embedding
    if gen_ct_embedding:
        pd.testing.assert_frame_equal(
            pd.read_csv(profile, index_col=0),
            pd.DataFrame(
                [[800, 200], [100, 900]],
                index=pd.Index([1, 2], name="Cell_Type"),
                columns=["gene-a", "gene-b"],
            ),
        )


def test_unadjusted_deconvolution_does_not_read_stale_profile(tmp_path, expression, fake_rscript):
    profile = tmp_path / "celltype_x_gene_deconvolution.csv"
    profile.write_text("stale profile: must not be read or rewritten\n")
    before = profile.read_bytes()

    result = deconvolution.apply_STdeconvolve(tmp_path, expression, 2)

    assert result.shape == (2, 2)
    assert profile.read_bytes() == before


def test_deconvolution_stops_on_r_failure(tmp_path, expression, monkeypatch):
    def fail(cmd, **kwargs):
        if kwargs.get("check"):
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(deconvolution.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        deconvolution.apply_STdeconvolve(tmp_path, expression, 2)


def test_raw_spot_preprocessing_without_adjustment(tmp_path, expression, fake_rscript):
    metadata = pd.DataFrame({"Spot_ID": expression.columns, "Sample": ["S1", "S1"], "x": [0, 1], "y": [1, 0]})
    meta_path = tmp_path / "metadata.csv"
    counts_path = tmp_path / "counts.csv"
    metadata.to_csv(meta_path, index=False)
    expression.to_csv(counts_path)

    loaded_meta, embedding, composition = preprocessing_nn(
        meta_input=meta_path,
        NN_dir=tmp_path,
        low_res_exp_input=counts_path,
        dc_method="STdeconvolve",
        dc_ct_num=2,
        gen_ct_embedding=False,
    )

    assert loaded_meta["Spot_ID"].tolist() == expression.columns.tolist()
    assert embedding is None
    assert composition.index.tolist() == expression.columns.tolist()
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "ct_coding.csv", index_col=0), composition)
    assert not (tmp_path / "celltype_x_gene_deconvolution.csv").exists()


@pytest.mark.parametrize("gen_ct_embedding", [False, True])
def test_r_script_optional_output(tmp_path, expression, gen_ct_embedding):
    """Execute real R argument/output handling with fixed statistical results."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript is not installed")
    counts_path = tmp_path / "counts.csv"
    expression.to_csv(counts_path)
    script_path = Path(deconvolution.__file__).with_name("STdeconvolve.R")
    harness = r"""
argv <- commandArgs(trailingOnly = TRUE)
script_path <- argv[1]
script_args <- argv[-1]
commandArgs <- function(...) script_args
library <- function(...) invisible(NULL)
as <- function(object, ...) object
cleanCounts <- function(counts, ...) counts
restrictCorpus <- function(counts, ...) counts
fitLDA <- function(corpus, ...) corpus
optimalModel <- function(models, ...) models
getBetaTheta <- function(...) list(
    theta = matrix(c(0.75, 0.1, 0.25, 0.9), nrow = 2,
                   dimnames = list(c("spot.1", "spot.2"), c("1", "2"))),
    beta = matrix(c(800, 100, 200, 900), nrow = 2,
                  dimnames = list(c("1", "2"), c("gene-a", "gene-b")))
)
source(script_path)
"""
    cmd = [
        rscript,
        "--vanilla",
        "-e",
        harness,
        str(script_path),
        str(counts_path),
        "2",
        str(tmp_path),
        "composition.csv",
    ]
    if gen_ct_embedding:
        cmd.append("expression.csv")
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    assert pd.read_csv(tmp_path / "composition.csv", index_col=0).shape == (2, 2)
    assert (tmp_path / "expression.csv").exists() == gen_ct_embedding
    assert not (tmp_path / "NA").exists()
