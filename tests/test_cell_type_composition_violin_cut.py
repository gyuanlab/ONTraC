"""Per-cell-type violin support, weighted bandwidths and unmodified denominators."""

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


BASE = cell_type.plot_violin_cell_type_composition_along_NT_score
ANADATA = cell_type.plot_violin_cell_type_composition_along_NT_score_from_anadata
SCRATCH = cell_type.plot_violin_cell_type_composition_along_NT_score_from_scratch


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
            [[1, 0, 0], [.6, .4, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]],
            index=index, columns=["A", "B", "C"],
        ),
        NT_score=pd.DataFrame({"Niche_NTScore": [.1, .2, .35, .6, .8, .9]}, index=index),
        meta_data_df=pd.DataFrame({"Cell_Type": ["A", "A", "B", "B", "C", "C"]}, index=index),
        cell_type_codes=pd.DataFrame({"Cell_Type": ["A", "B", "C"]}),
        options=SimpleNamespace(output=None, reverse=False),
    )


def _base(ana, **kwargs):
    return BASE(ana.raw_cell_type_composition, ana.NT_score,
                pd.DataFrame({"count": [2, 2, 2]}, index=["A", "B", "C"]),
                grid_size=23, **kwargs)


def _assert_bounds(result, bounds):
    _, axes = result
    ax = axes[1]
    for i, (lower, upper) in enumerate(bounds):
        for line in ax.lines[2 * i:2 * i + 2]:
            x = line.get_xdata()
            assert x.min() == pytest.approx(lower)
            assert x.max() == pytest.approx(upper)
            assert ((x >= lower - 1e-14) & (x <= upper + 1e-14)).all()
        baseline = ax.collections[2 * i].get_segments()[0]
        np.testing.assert_allclose(baseline[:, 0], [lower, upper])
        fill = ax.collections[2 * i + 1]
        vertices = fill.get_paths()[0].vertices
        assert vertices[:, 0].min() == pytest.approx(lower)
        assert vertices[:, 0].max() == pytest.approx(upper)


@pytest.mark.parametrize("api", ["base", "anadata", "scratch"])
def test_default_cut_zero_trims_each_type_including_fill_and_baseline(ana, api, capsys):
    original = deepcopy(ana)
    controls = {"cell_type_order": ["A", "B", "C"], "show_fill": True}
    if api == "base":
        result = _base(ana, **controls)
    elif api == "anadata":
        result = ANADATA(ana, grid_size=23, **controls)
    else:
        result = SCRATCH(ana, grid_size=23, **controls)
        assert "Using cell type composition from AnaData" in capsys.readouterr().err
    _assert_bounds(result, [(.1, .2), (.2, .6), (.8, .9)])
    assert result[1][0].lines[0].get_xdata().min() < .1  # Top density is not truncated.
    assert result[1][0].lines[0].get_xdata().max() > .9
    assert [patch.get_width() for patch in result[1][-1].patches] == [2, 2, 2]
    pd.testing.assert_frame_equal(ana.raw_cell_type_composition, original.raw_cell_type_composition)
    pd.testing.assert_frame_equal(ana.NT_score, original.NT_score)


@pytest.mark.parametrize("cut", [.5, 2])
@pytest.mark.parametrize("bw_method", [None, .3])
def test_positive_cut_extends_by_each_weighted_kde_bandwidth(ana, cut, bw_method):
    result = _base(ana, cut=cut, bw_method=bw_method, cell_type_order=["A", "B", "C"], show_fill=True)
    bounds = []
    values = ana.NT_score["Niche_NTScore"]
    for name in ["A", "B", "C"]:
        weights = ana.raw_cell_type_composition[name]
        observed = values[weights > 0]
        kde = cell_type.gaussian_kde(observed, weights=weights[weights > 0], bw_method=bw_method)
        bandwidth = np.sqrt(kde.covariance[0, 0])
        bounds.append((observed.min() - cut * bandwidth, observed.max() + cut * bandwidth))
    _assert_bounds(result, bounds)
    top_x = result[1][0].lines[0].get_xdata()
    assert top_x.min() <= min(lower for lower, _ in bounds)
    assert top_x.max() >= max(upper for _, upper in bounds)


@pytest.mark.parametrize("cut", [0, 2])
@pytest.mark.parametrize("renormalize", [False, True])
def test_cut_changes_support_without_truncating_kde_denominators(ana, cut, renormalize):
    result = _base(ana, cell_type_order=["A", "C"], cut=cut, renormalize_shown=renormalize)
    scores = ana.NT_score["Niche_NTScore"].to_numpy()
    for row, name in enumerate(["A", "C"]):
        curve = result[1][1].lines[2 * row]
        x = curve.get_xdata()
        densities = {
            cell: cell_type._count_weighted_kde(scores, x, weights=ana.raw_cell_type_composition[cell].to_numpy())
            for cell in ["A", "B", "C"]
        }
        denominator_types = ["A", "C"] if renormalize else ["A", "B", "C"]
        expected = .35 * densities[name] / (sum(densities[cell] for cell in denominator_types) + 1e-12)
        np.testing.assert_allclose(curve.get_ydata() - row, expected, atol=1e-14)


@pytest.mark.parametrize("cut", [0, 2])
def test_singleton_and_identical_scores_remain_visible_with_consistent_fallback_bandwidth(ana, cut):
    ana.raw_cell_type_composition.loc[:, :] = 0
    ana.raw_cell_type_composition.loc["cell_0", "A"] = 1
    ana.raw_cell_type_composition.loc[["cell_1", "cell_2"], "B"] = 1
    ana.raw_cell_type_composition.loc[["cell_3", "cell_4", "cell_5"], "C"] = 1
    ana.NT_score.loc[["cell_1", "cell_2"], "Niche_NTScore"] = .2
    result = _base(ana, cut=cut, cell_type_order=["A", "B", "C"])
    sigma = (.9 - .1) * 1.06 / 100
    for row, center in enumerate([.1, .2]):
        curve = result[1][1].lines[2 * row]
        assert curve.get_xdata().min() == pytest.approx(center - cut * sigma)
        assert curve.get_xdata().max() == pytest.approx(center + cut * sigma)
        if cut == 0:
            assert curve.get_xdata().size == 1
            segments = [segment for collection in result[1][1].collections for segment in collection.get_segments()]
            assert any(np.allclose(segment[:, 0], center) and np.ptp(segment[:, 1]) > 0 for segment in segments)


@pytest.mark.parametrize("cut", [0, 2])
def test_all_identical_scores_use_fallback_and_keep_fixed_rows(ana, cut):
    ana.NT_score["Niche_NTScore"] = .5
    result = _base(ana, cut=cut)
    for line in result[1][1].lines:
        assert line.get_xdata().min() == pytest.approx(.5 - cut * .02)
        assert line.get_xdata().max() == pytest.approx(.5 + cut * .02)
        assert np.isfinite(line.get_ydata()).all()
    assert result[1][1].get_ylim() == result[1][-1].get_ylim() == (2.5, -.5)


def test_merged_groups_reverse_and_score_filtering_define_observed_ranges(ana):
    ana.NT_score.loc["cell_0", "Niche_NTScore"] = np.nan
    ana.NT_score.loc["cell_3", "Niche_NTScore"] = np.inf
    ana.NT_score = ana.NT_score.iloc[::-1]
    ana.options.reverse = True
    result = ANADATA(
        ana, ["AB", "Late"], cell_type_merge_dict={"AB": ["A", "B"], "Late": ["C"]},
        show_fill=True, grid_size=13,
    )
    _assert_bounds(result, [(.65, .8), (.1, .2)])
    assert [patch.get_width() for patch in result[1][-1].patches] == [2, 2]


@pytest.mark.parametrize("cut", [-1, np.nan, np.inf, -np.inf, "0", None, [], True, 1j])
@pytest.mark.parametrize("api", ["base", "anadata", "scratch"])
def test_invalid_cut_raises_valueerror(ana, cut, api):
    with pytest.raises(ValueError, match="`cut`"):
        if api == "base":
            _base(ana, cut=cut)
        elif api == "anadata":
            ANADATA(ana, cut=cut)
        else:
            SCRATCH(ana, cut=cut)


def test_cut_signatures_are_keyword_only_and_default_to_zero():
    for plot in [BASE, ANADATA, SCRATCH]:
        parameters = inspect.signature(plot).parameters
        names = list(parameters)
        assert names[names.index("grid_size") + 1] == "cut"
        assert parameters["cut"].default == 0
        assert parameters["cut"].kind == inspect.Parameter.KEYWORD_ONLY
        docstring = inspect.getdoc(plot)
        assert docstring.index("\ngrid_size :") < docstring.index("\ncut :") < docstring.index("\nmax_violin_width :")
    base_parameters = inspect.signature(BASE).parameters
    assert base_parameters["grid_size"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    tail = list(base_parameters.values())[list(base_parameters).index("cut"):]
    assert all(parameter.kind == inspect.Parameter.KEYWORD_ONLY for parameter in tail)
    assert "All parameters after ``grid_size`` are keyword-only." in inspect.getdoc(BASE)
    for family in ["kde", "hist"]:
        for suffix in ["", "_from_anadata", "_from_scratch"]:
            parameters = inspect.signature(getattr(cell_type, f"plot_{family}_cell_type_composition_along_NT_score{suffix}")).parameters
            assert "cut" not in parameters


def test_density_grid_parameter_follows_grid_size_and_tail_is_keyword_only():
    parameters = inspect.signature(cell_type._calculate_cell_type_composition_density).parameters
    names = list(parameters)
    assert names[names.index("grid_size"):] == ["grid_size", "x_grid", "renormalize_shown", "eps"]
    assert parameters["x_grid"].default is None
    for name in ["x_grid", "renormalize_shown", "eps"]:
        assert parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
    docstring = inspect.getdoc(cell_type._calculate_cell_type_composition_density)
    assert docstring.index("\ngrid_size :") < docstring.index("\nx_grid :") < docstring.index("\nrenormalize_shown :")


def test_custom_density_grid_overrides_grid_size_without_changing_values(ana):
    grid = np.array([.1, .2, .35, .6, .8, .9])
    data = ana.raw_cell_type_composition.join(ana.NT_score)
    actual_grid, density, composition = cell_type._calculate_cell_type_composition_density(
        data, "Niche_NTScore", ["A", "B", "C"], ["A", "C"], None, 400,
        x_grid=grid, renormalize_shown=False, eps=1e-12,
    )
    np.testing.assert_array_equal(actual_grid, grid)
    assert density.shape == grid.shape
    assert composition.shape == (2, len(grid))
    scores = ana.NT_score["Niche_NTScore"].to_numpy()
    densities = np.array([
        cell_type._count_weighted_kde(scores, grid, weights=ana.raw_cell_type_composition[name].to_numpy())
        for name in ["A", "B", "C"]
    ])
    np.testing.assert_allclose(composition, densities[[0, 2]] / (densities.sum(axis=0) + 1e-12))


@pytest.mark.parametrize("cut", [0, 1.25])
@pytest.mark.parametrize("wrapper", [ANADATA, SCRATCH])
def test_wrappers_forward_cut_to_plotting_only_base(ana, cut, wrapper, monkeypatch):
    captured = {}

    def record_base(**kwargs):
        captured.update(kwargs)
        return "plot result"

    monkeypatch.setattr(cell_type, "plot_violin_cell_type_composition_along_NT_score", record_base)
    assert wrapper(ana, cut=cut) == "plot result"
    assert captured["cut"] == cut


def test_saved_output_retains_transparency_and_existing_filename(ana, tmp_path, monkeypatch):
    original = mpl.figure.Figure.savefig
    settings = []

    def savefig(fig, *args, **kwargs):
        settings.append(kwargs)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", savefig)
    ana.options.output = tmp_path
    assert ANADATA(ana, cut=0, show_fill=True, grid_size=23) is None
    assert (tmp_path / "cell_type_composition_along_NT_score_violin.pdf").read_bytes().startswith(b"%PDF-")
    assert settings[0]["transparent"] is True
