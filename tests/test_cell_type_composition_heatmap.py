"""Composition heatmap values, controls, panel alignment and AnaData preparation."""

from copy import deepcopy
from types import SimpleNamespace
import inspect

import numpy as np
import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")

from ONTraC.analysis import cell_type


BASE = cell_type.plot_heatmap_cell_type_composition_along_NT_score
ANADATA = cell_type.plot_heatmap_cell_type_composition_along_NT_score_from_anadata
SCRATCH = cell_type.plot_heatmap_cell_type_composition_along_NT_score_from_scratch


@pytest.fixture(autouse=True)
def close_figures():
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        yield
    plt.close("all")


@pytest.fixture
def ana():
    index = pd.Index([f"cell_{i}" for i in range(6)], name="Cell_ID")
    return SimpleNamespace(
        raw_cell_type_composition=pd.DataFrame(
            [[.8, .1, .1], [.7, .2, .1], [.4, .5, .1],
             [.2, .5, .3], [.1, .3, .6], [.1, .2, .7]], index=index, columns=["A", "B", "C"],
        ),
        NT_score=pd.DataFrame({"Niche_NTScore": [.1, .2, .4, .6, .8, .9]}, index=index),
        meta_data_df=pd.DataFrame({"Cell_Type": ["A", "B", "B", "C", "C", "C"]}, index=index),
        cell_type_codes=pd.DataFrame({"Cell_Type": ["A", "B", "C"]}),
        options=SimpleNamespace(output=None, reverse=False),
    )


def _base(ana, **kwargs):
    return BASE(
        ana.raw_cell_type_composition, ana.NT_score,
        pd.DataFrame({"count": [1, 2, 3]}, index=["A", "B", "C"]), grid_size=40, **kwargs,
    )


def _values(result):
    return result[1][1].collections[0].get_array().reshape(len(_labels(result)), -1)


def _labels(result):
    return [tick.get_text() for tick in result[1][1].get_yticklabels()]


@pytest.mark.parametrize("mode", ["raw", "zscore", "zcore"])
def test_values_reuse_violin_density_and_have_four_aligned_axes(ana, mode):
    result = _base(ana, heatmap_values=mode)
    fig, axes = result
    top, heatmap, bar, colorbar = axes
    assert fig.axes == axes
    assert _labels(result) == ["A", "B", "C"]
    data = ana.raw_cell_type_composition.join(ana.NT_score)
    grid, density, composition = cell_type._calculate_cell_type_composition_density(
        data, "Niche_NTScore", ["A", "B", "C"], ["A", "B", "C"], None, 40,
        renormalize_shown=False, eps=1e-12,
    )
    expected_mode, expected = cell_type._cell_type_composition_heatmap_values(composition, density, mode, 1e-12)
    np.testing.assert_allclose(_values(result), expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(_values(result)), np.ma.getmaskarray(expected))
    assert bar.get_ylim() == heatmap.get_ylim() == (2.5, -0.5)
    assert top.get_xlim() == heatmap.get_xlim()
    np.testing.assert_allclose(top.lines[0].get_xdata(), grid)
    np.testing.assert_allclose(top.lines[0].get_ydata(), density)
    np.testing.assert_allclose([patch.get_width() for patch in bar.patches], [1, 2, 3])
    np.testing.assert_allclose([patch.get_y() + patch.get_height() / 2 for patch in bar.patches], [0, 1, 2])
    coordinates = heatmap.collections[0].get_coordinates()
    np.testing.assert_allclose(coordinates[0, :-1, 0] + np.diff(grid)[0] / 2, grid)
    mesh = heatmap.collections[0]
    if expected_mode == "raw":
        assert mesh.get_clim() == (0, 1)
        assert mesh.cmap.name == "viridis"
        assert colorbar.get_ylabel() == "Cell type composition"
    else:
        np.testing.assert_allclose(_values(result).mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(_values(result).std(axis=1, ddof=0), 1)
        assert mesh.norm.vmin == -mesh.norm.vmax
        assert mesh.cmap.name == "RdBu_r"
        assert colorbar.get_ylabel() == "Row-wise z-score"


def test_zscore_masks_unsupported_columns_and_keeps_constant_rows_zero():
    matrix = np.array([[.1, .2, .3, 99, np.nan], [.5, .5, .5, 99, np.inf]])
    density = np.array([1, 1, 1, 0, np.nan])
    before = matrix.copy()
    mode, values = cell_type._cell_type_composition_heatmap_values(matrix, density, "zcore", 1e-12)
    assert mode == "zscore"
    np.testing.assert_allclose(values[0, :3], [-np.sqrt(1.5), 0, np.sqrt(1.5)], atol=1e-12)
    np.testing.assert_array_equal(values[1, :3], 0)
    np.testing.assert_array_equal(values.mask, [[False, False, False, True, True]] * 2)
    np.testing.assert_array_equal(matrix, before)


@pytest.mark.parametrize("mode", ["raw", "zscore"])
def test_completely_unsupported_values_remain_masked(mode):
    _, values = cell_type._cell_type_composition_heatmap_values(np.ones((2, 3)), np.zeros(3), mode, 1e-12)
    assert np.ma.getmaskarray(values).all()


def test_constant_composition_has_zero_zscores_and_valid_color_limits(ana):
    ana.raw_cell_type_composition.loc[:, :] = [.2, .3, .5]
    result = _base(ana, heatmap_values="zscore")
    np.testing.assert_allclose(_values(result), 0)
    assert result[1][1].collections[0].get_clim() == (-1, 1)


@pytest.mark.parametrize("n_rows", [1, 5])
def test_identical_scores_have_no_artificial_zscore_dynamics(ana, n_rows):
    composition = ana.raw_cell_type_composition.iloc[:n_rows]
    scores = pd.DataFrame({"Niche_NTScore": [.5] * n_rows}, index=composition.index)
    counts = pd.DataFrame({"count": [1, 2, 3]}, index=composition.columns)
    result = BASE(composition, scores, counts, heatmap_values="zscore", grid_size=80)
    values = _values(result)
    assert np.ma.getmaskarray(values).any()
    assert values.count() > 0
    np.testing.assert_array_equal(values.compressed(), 0)
    assert result[1][1].collections[0].get_clim() == (-1, 1)


@pytest.mark.parametrize("renormalize", [False, True])
def test_subset_denominators_and_no_others_row(ana, renormalize):
    all_values = _values(_base(ana))
    result = _base(ana, cell_type_order=["C", "A"], renormalize_shown=renormalize)
    assert _labels(result) == ["C", "A"]
    expected = all_values[[2, 0]]
    if renormalize:
        expected = expected / expected.sum(axis=0)
        np.testing.assert_allclose(_values(result).sum(axis=0), 1)
    else:
        assert np.all(_values(result).sum(axis=0) < 1)
    np.testing.assert_allclose(_values(result), expected)


def test_palette_controls_only_counts_and_plot_controls_are_forwarded(ana):
    result = ANADATA(
        ana, ["C", "A"], heatmap_values="zscore", renormalize_shown=True,
        palette=["red", "green"], cmap=mpl.colormaps["magma"], vmin=-2, vmax=2,
        cbar_name="Custom color scale", category_name="Types", value_name="Score",
        count_name="Anchors", top_density_name="All anchors", grid_size=27,
        bw_method=.4, top_color="blue", figsize=(12, 6), show_grid=True, eps=1e-10,
    )
    fig, (top, heatmap, bar, colorbar) = result
    assert _values(result).shape == (2, 27)
    assert _labels(result) == ["C", "A"]
    assert heatmap.collections[0].cmap.name == "magma"
    assert heatmap.collections[0].get_clim() == (-2, 2)
    assert colorbar.get_ylabel() == "Custom color scale"
    assert (heatmap.get_xlabel(), heatmap.get_ylabel()) == ("Score", "Types")
    assert (top.get_ylabel(), bar.get_xlabel()) == ("All anchors", "Anchors")
    assert top.lines[0].get_color() == "blue"
    np.testing.assert_allclose(fig.get_size_inches(), [12, 6])
    assert any(line.get_visible() for line in heatmap.get_xgridlines())
    np.testing.assert_allclose([patch.get_facecolor() for patch in bar.patches],
                               [mpl.colors.to_rgba("red"), mpl.colors.to_rgba("green")])


@pytest.mark.parametrize("spot", [False, True])
def test_anadata_alignment_reverse_filtering_and_anchor_counts(ana, spot):
    if spot:
        for frame in [ana.meta_data_df, ana.raw_cell_type_composition, ana.NT_score]:
            frame.index = frame.index.rename("Spot_ID")
        ana.cell_type_coding_df = pd.DataFrame(
            [[1, 2, 0], [0, 1, 3], [2, 0, 1], [1, 0, 1], [0, 3, 2], [4, 1, 0]],
            index=ana.meta_data_df.index, columns=["A", "B", "C"],
        ).iloc[::-1]
        ana.meta_data_df = ana.meta_data_df.drop(columns="Cell_Type")
    ana.NT_score["Niche_NTScore"] = [.1, np.nan, .4, np.inf, .8, .9]
    ana.NT_score = ana.NT_score.iloc[::-1]
    ana.options.reverse = True
    original_composition = ana.raw_cell_type_composition.copy(deep=True)
    result = ANADATA(ana, grid_size=25)
    valid = ana.meta_data_df.index[[0, 2, 4, 5]]
    expected_counts = (ana.cell_type_coding_df.loc[valid].sum() if spot else
                       ana.meta_data_df.loc[valid, "Cell_Type"].value_counts())
    labels = _labels(result)
    top, heatmap, bar, _ = result[1]
    np.testing.assert_allclose([patch.get_width() for patch in bar.patches], expected_counts.reindex(labels))
    assert top.get_ylabel() == ("All spots" if spot else "All cells")
    assert bar.get_xlabel() == ("Number of spots" if spot else "Number of cells")
    assert heatmap.get_xlim()[0] < .1 < heatmap.get_xlim()[1]
    assert labels == ["C", "B", "A"]
    expected = BASE(
        ana.raw_cell_type_composition.loc[valid], 1 - ana.NT_score.loc[valid],
        expected_counts.reindex(["A", "B", "C"]).to_frame("count"), grid_size=25,
    )
    np.testing.assert_allclose(_values(result), _values(expected))
    pd.testing.assert_frame_equal(ana.raw_cell_type_composition, original_composition)


@pytest.mark.parametrize("mode", ["raw", "zscore"])
def test_anadata_merges_composition_and_counts_without_losing_hidden_denominator(ana, mode):
    original = deepcopy(ana)
    result = ANADATA(ana, cell_type_merge_dict={"AB": ["A", "B", "A"]}, heatmap_values=mode, grid_size=40)
    composition = ana.raw_cell_type_composition
    expected = BASE(
        composition.assign(AB=composition["A"] + composition["B"])[["AB", "C"]],
        ana.NT_score, pd.DataFrame({"count": [3, 3]}, index=["AB", "C"]),
        cell_type_order=["AB"], heatmap_values=mode, grid_size=40,
    )
    assert _labels(result) == ["AB"]
    assert result[1][2].patches[0].get_width() == 3
    np.testing.assert_allclose(_values(result), _values(expected))
    pd.testing.assert_frame_equal(ana.raw_cell_type_composition, original.raw_cell_type_composition)


@pytest.mark.parametrize("missing", ["NT_score", "raw_cell_type_composition", "cell_type_codes"])
def test_missing_anadata_inputs_warn_and_skip(ana, missing, capsys):
    setattr(ana, missing, None)
    assert ANADATA(ana) is None
    assert "WARNING" in capsys.readouterr().err.upper()


def test_missing_anchor_counts_skip_instead_of_using_composition_sums(ana, capsys):
    ana.meta_data_df = ana.meta_data_df.drop(columns="Cell_Type")
    assert ANADATA(ana) is None
    assert "WARNING" in capsys.readouterr().err.upper()


def test_empty_nonfinite_and_too_many_types_skip(ana, capsys):
    assert _base(ana, cell_type_order=[]) is None
    ana.NT_score.loc[:, "Niche_NTScore"] = np.nan
    assert ANADATA(ana) is None
    assert "WARNING" in capsys.readouterr().err.upper()
    composition = pd.DataFrame(np.ones((2, 101)) / 101, columns=[f"T{i}" for i in range(101)])
    assert BASE(composition, pd.DataFrame({"Niche_NTScore": [0, 1]}),
                pd.DataFrame({"count": np.ones(101)}, index=composition.columns)) is None


@pytest.mark.parametrize("mode,filename_mode", [("raw", "raw"), ("zscore", "zscore"), ("zcore", "zscore")])
def test_saved_pdfs_are_transparent_tight_and_closed(ana, mode, filename_mode, tmp_path, monkeypatch):
    original = mpl.figure.Figure.savefig
    calls = []

    def savefig(fig, *args, **kwargs):
        calls.append((fig.number, kwargs))
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", savefig)
    ana.options.output = tmp_path
    assert ANADATA(ana, heatmap_values=mode, grid_size=25) is None
    pdf = tmp_path / f"cell_type_composition_along_NT_score_heatmap_{filename_mode}.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert calls[0][1] == {"transparent": True, "bbox_inches": "tight"}
    assert not plt.fignum_exists(calls[0][0])


@pytest.mark.parametrize("controls", [
    {"heatmap_values": "invalid"}, {"heatmap_values": None}, {"heatmap_values": []},
    {"grid_size": 1}, {"grid_size": 4.5}, {"grid_size": True},
    {"eps": 0}, {"eps": np.nan}, {"eps": "bad"}, {"eps": -1},
    {"vmin": np.nan}, {"vmax": np.inf}, {"vmin": 2, "vmax": 1}, {"vmin": "bad"},
])
def test_invalid_plot_controls_raise_valueerror(ana, controls):
    with pytest.raises(ValueError):
        ANADATA(ana, **controls)


def test_signatures_expose_explicit_controls_and_keep_data_inputs_fixed():
    base = inspect.signature(BASE).parameters
    ana = inspect.signature(ANADATA).parameters
    scratch = inspect.signature(SCRATCH).parameters
    for name in base.keys() - {"ct_composition_df", "NT_score_df", "cell_types_counts_df",
                               "value_col", "cell_type_order", "output_file_path"}:
        assert ana[name].kind == scratch[name].kind == base[name].kind == inspect.Parameter.KEYWORD_ONLY
    assert list(ana)[:3] == ["ana_data", "cell_type_order", "cell_type_merge_dict"]
    assert "value_col" not in ana and "output_file_path" not in ana
    assert "cell_type_merge_dict" not in scratch
    assert list(scratch).index("annotation_col") < list(scratch).index("heatmap_values")
    for parameters in (base, ana, scratch):
        assert not {"order", "show_categories", "kwargs"}.intersection(parameters)


def test_base_plot_does_not_clean_or_load_anadata(ana, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Base plotting must not prepare or clean input tables.")

    monkeypatch.setattr(cell_type, "_clean_cell_type_composition_nt_score_data", unexpected)
    monkeypatch.setattr(cell_type, "_prepare_cell_type_composition_nt_score_data_from_anadata", unexpected)
    monkeypatch.setattr(cell_type, "_prepare_cell_type_composition_nt_score_data_from_scratch", unexpected)
    assert _base(ana) is not None
