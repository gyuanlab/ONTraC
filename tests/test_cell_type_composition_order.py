"""Regression checks for composition plot selection, ordering and aliases."""

from copy import deepcopy
from types import SimpleNamespace
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")

from ONTraC.analysis import cell_type
from ONTraC.analysis.data import AnaData


@pytest.fixture
def composition_data():
    return pd.DataFrame(
        {
            "Niche_NTScore": [0.1, 0.2, 0.4, 0.6, 0.8, 0.9],
            "A": [0.8, 0.7, 0.4, 0.2, 0.1, 0.1],
            "B": [0.1, 0.2, 0.5, 0.5, 0.3, 0.2],
            "C": [0.1, 0.1, 0.1, 0.3, 0.6, 0.7],
        },
        index=pd.Index(range(6), name="Cell_ID"),
    )


@pytest.fixture
def ana_data(composition_data):
    return SimpleNamespace(
        raw_cell_type_composition=composition_data[["A", "B", "C"]].copy(),
        cell_type_codes=pd.DataFrame({"Cell_Type": ["A", "B", "C"]}),
        NT_score=composition_data[["Niche_NTScore"]].assign(
            Cell_NTScore=1 - composition_data["Niche_NTScore"]
        ),
        meta_data_df=pd.DataFrame(
            {"Cell_Type": ["A", "A", "B", "B", "C", "C"]},
            index=composition_data.index,
        ),
        options=SimpleNamespace(output=None, reverse=False, spatial_res="cell"),
    )


def _as_spot_data(ana_data):
    ana_data.options.spatial_res = "spot"
    for data in (ana_data.meta_data_df, ana_data.raw_cell_type_composition, ana_data.NT_score):
        data.index = data.index.rename("Spot_ID")
    ana_data.meta_data_df = ana_data.meta_data_df.drop(columns="Cell_Type")
    ana_data.cell_type_coding_df = pd.DataFrame(
        [[1, 2, 0], [0, 1, 3], [2, 0, 1], [1, 0, 1], [0, 3, 2], [4, 1, 0]],
        index=ana_data.meta_data_df.index,
        columns=["A", "B", "C"],
    )
    return ana_data


@pytest.fixture(autouse=True)
def close_figures():
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        yield
    plt.close("all")


@pytest.fixture(params=["violin", "kde", "hist"])
def plot_family(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["dataframe", "anadata"])
def plot_api(request, plot_family, composition_data, ana_data):
    use_anadata = request.param
    name = f"plot_{plot_family}_cell_type_composition_along_NT_score"
    kwargs = {"bins": 3} if plot_family == "hist" else {"grid_size": 40}
    if use_anadata:
        name += "_from_anadata"
        input_data = ana_data
    else:
        input_data = composition_data

    def call_plot(*selection_args, output=None, **controls):
        if use_anadata:
            input_data.options.output = output
        else:
            controls["output_file_path"] = output
            if plot_family == "violin":
                return getattr(cell_type, name)(
                    input_data[["A", "B", "C"]],
                    input_data[["Niche_NTScore"]],
                    pd.DataFrame({"count": [2, 2, 2]}, index=["A", "B", "C"]),
                    "Niche_NTScore",
                    *selection_args,
                    **kwargs,
                    **controls,
                )
            return getattr(cell_type, name)(
                input_data[["A", "B", "C"]],
                input_data[["Niche_NTScore"]],
                "Niche_NTScore",
                *selection_args,
                **kwargs,
                **controls,
            )
        return getattr(cell_type, name)(input_data, *selection_args, **kwargs, **controls)

    return call_plot


@pytest.fixture
def anadata_plot_api(plot_family, ana_data):
    name = f"plot_{plot_family}_cell_type_composition_along_NT_score_from_anadata"
    kwargs = {"bins": 3} if plot_family == "hist" else {"grid_size": 40}

    def call_plot(**controls):
        return getattr(cell_type, name)(ana_data, **kwargs, **controls)

    return call_plot


def _display_labels(result, plot_family):
    _, axes = result
    if plot_family == "violin":
        return [label.get_text() for label in axes[1].get_yticklabels()]
    return [label.get_text() for label in axes.get_legend().get_texts()]


@pytest.mark.parametrize(
    "controls,expected_labels,deprecated_names",
    [
        ({"order": ["C", "A"]}, ["C", "A"], ["order"]),
        ({"show_categories": ["C", "A"]}, ["C", "A"], ["show_categories"]),
        (
            {"order": ["C", "A"], "show_categories": ["B"]},
            ["C", "A"],
            ["order", "show_categories"],
        ),
        (
            {"cell_type_order": ["C", "A"], "order": ["B"], "show_categories": []},
            ["C", "A"],
            ["order", "show_categories"],
        ),
        (
            {"cell_type_order": None, "order": None, "show_categories": ["C", "A"]},
            ["C", "A"],
            ["show_categories"],
        ),
    ],
)
def test_anadata_selection_order_and_deprecation(anadata_plot_api, plot_family, controls, expected_labels, deprecated_names):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = anadata_plot_api(**controls)

    deprecated = [entry for entry in caught if issubclass(entry.category, DeprecationWarning)]
    assert len(deprecated) == len(deprecated_names)
    for entry, name in zip(deprecated, deprecated_names):
        assert f"`{name}` is deprecated" in str(entry.message)
        assert entry.filename == __file__

    if plot_family != "violin" and len(expected_labels) < 3:
        expected_labels = expected_labels + ["others"]
    assert _display_labels(result, plot_family) == expected_labels


@pytest.mark.parametrize("controls,expected_labels", [({}, ["A", "B", "C"]), ({"cell_type_order": ["C", "A"]}, ["C", "A"])])
def test_selection_order_without_aliases(plot_api, plot_family, controls, expected_labels):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = plot_api(**controls)
    if plot_family != "violin" and len(expected_labels) < 3:
        expected_labels = expected_labels + ["others"]
    assert _display_labels(result, plot_family) == expected_labels
    assert not any(issubclass(entry.category, DeprecationWarning) for entry in caught)


def test_explicit_empty_selection_overrides_aliases(anadata_plot_api):
    with pytest.warns(DeprecationWarning, match="`order` is deprecated"):
        assert anadata_plot_api(cell_type_order=[], order=["A"]) is None
    with pytest.warns(DeprecationWarning) as caught:
        assert anadata_plot_api(order=[], show_categories=["A"]) is None
    assert len(caught) == 2


def test_empty_cell_type_order_skips_plot(plot_api):
    assert plot_api(cell_type_order=[]) is None


@pytest.mark.parametrize("renormalize_shown", [False, True])
def test_subset_composition_and_others(plot_api, plot_family, renormalize_shown):
    result = plot_api(cell_type_order=["C", "A"], renormalize_shown=renormalize_shown)
    expected = ["C", "A"]
    if plot_family != "violin" and not renormalize_shown:
        expected.append("others")
    assert _display_labels(result, plot_family) == expected

    if plot_family == "hist":
        _, ax = result
        fractions = np.array([[patch.get_height() for patch in group] for group in ax.containers])
        np.testing.assert_allclose(fractions.sum(axis=0), 1)
        if not renormalize_shown:
            for patch in ax.containers[-1]:
                assert mpl.colors.to_hex(patch.get_facecolor()) == "#808080"
    elif plot_family == "kde":
        _, ax = result
        top_stack = ax.collections[-1].get_paths()[0].vertices[:, 1]
        assert top_stack.max() == pytest.approx(1)
        if not renormalize_shown:
            assert mpl.colors.to_hex(ax.collections[-1].get_facecolor()[0]) == "#808080"
    else:
        _, axes = result
        violin = axes[1]
        x_grid = violin.lines[0].get_xdata()
        composition = pd.DataFrame(
            {
                "A": [0.8, 0.7, 0.4, 0.2, 0.1, 0.1],
                "B": [0.1, 0.2, 0.5, 0.5, 0.3, 0.2],
                "C": [0.1, 0.1, 0.1, 0.3, 0.6, 0.7],
            }
        )
        scores = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        densities = {
            name: cell_type._count_weighted_kde(scores, x_grid, weights=composition[name].to_numpy())
            for name in composition
        }
        denominator_types = ["C", "A"] if renormalize_shown else ["A", "B", "C"]
        denominator = sum(densities[name] for name in denominator_types)
        for i, name in enumerate(["C", "A"]):
            expected_width = 0.35 * densities[name] / (denominator + 1e-12)
            np.testing.assert_allclose(violin.lines[2 * i].get_ydata() - i, expected_width)


def test_ordered_subset_saves_pdf(plot_api, plot_family, tmp_path):
    assert plot_api(output=tmp_path, cell_type_order=["C", "A"]) is None
    output = tmp_path / f"cell_type_composition_along_NT_score_{plot_family}.pdf"
    assert output.read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("n_rows", [1, 6])
def test_base_violin_trusts_separate_prevalidated_tables(composition_data, monkeypatch, n_rows):
    composition = composition_data[["A", "B", "C"]].iloc[:n_rows].copy()
    scores = composition_data[["Niche_NTScore"]].iloc[:n_rows].copy()
    counts = pd.DataFrame({"count": [1, 7, 9]}, index=["A", "B", "C"])
    originals = [table.copy(deep=True) for table in (composition, scores, counts)]

    def unexpected_cleaning(*args, **kwargs):
        pytest.fail("Base violin must not invoke raw-data cleaning")

    monkeypatch.setattr(cell_type, "_clean_cell_type_composition_nt_score_data", unexpected_cleaning)
    _, axes = cell_type.plot_violin_cell_type_composition_along_NT_score(
        composition, scores, counts, cell_type_order=["C", "A"], grid_size=40,
    )
    assert len(axes) == 3
    assert [patch.get_width() for patch in axes[-1].patches] == [9, 1]
    for table, original in zip((composition, scores, counts), originals):
        pd.testing.assert_frame_equal(table, original)


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_wrapper_filters_scores_aligns_ids_and_uses_anchor_counts(ana_data, spatial_res):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
        ana_data.cell_type_coding_df = ana_data.cell_type_coding_df.iloc[::-1][["C", "A", "B"]]
    ana_data.NT_score["Niche_NTScore"] = [0.2, np.nan, np.inf, -np.inf, "0.8", "invalid"]
    ana_data.NT_score = ana_data.NT_score.iloc[::-1]
    ana_data.options.reverse = True
    original_scores = ana_data.NT_score.copy(deep=True)
    original_composition = ana_data.raw_cell_type_composition.copy(deep=True)

    composition, scores = cell_type._prepare_cell_type_composition_nt_score_data_from_anadata(ana_data)
    assert composition.index.tolist() == [0, 4]
    assert composition.index.equals(scores.index)
    np.testing.assert_allclose(scores["Niche_NTScore"], [0.8, 0.2])

    _, axes = cell_type.plot_violin_cell_type_composition_along_NT_score_from_anadata(ana_data, grid_size=40)
    shown = [label.get_text() for label in axes[1].get_yticklabels()]
    assert shown == ["C", "B", "A"]
    count_values = dict(zip(shown, [patch.get_width() for patch in axes[-1].patches]))
    assert count_values == ({"A": 1, "B": 5, "C": 2} if spatial_res == "spot" else {"A": 1, "B": 0, "C": 1})
    assert axes[0].get_ylabel() == f"All {'spots' if spatial_res == 'spot' else 'cells'}"
    assert axes[-1].get_xlabel() == f"Number of {'spots' if spatial_res == 'spot' else 'cells'}"
    assert np.isfinite(axes[1].lines[0].get_xdata()).all()
    pd.testing.assert_frame_equal(ana_data.NT_score, original_scores)
    pd.testing.assert_frame_equal(ana_data.raw_cell_type_composition, original_composition)


def test_anadata_preparation_cleans_composition_and_reorders_columns(ana_data):
    ana_data.raw_cell_type_composition["A"] = ["0.1", "invalid", -0.3, np.inf, 0.2, np.nan]
    ana_data.raw_cell_type_composition["B"] = [0.5, 0.1, 0.2, 0.3, 0.1, 0.1]
    ana_data.raw_cell_type_composition["C"] = 0.2
    ana_data.raw_cell_type_composition["Sample"] = "sample_1"
    ana_data.raw_cell_type_composition = ana_data.raw_cell_type_composition[["Sample", "C", "B", "A"]]
    original = ana_data.raw_cell_type_composition.copy(deep=True)
    composition, scores = cell_type._prepare_cell_type_composition_nt_score_data_from_anadata(ana_data)
    assert composition.columns.tolist() == ["A", "B", "C"]
    np.testing.assert_allclose(composition["A"], [0.1, 0, 0, 0, 0.2, 0])
    assert composition.index.equals(scores.index)
    pd.testing.assert_frame_equal(ana_data.raw_cell_type_composition, original)


@pytest.mark.parametrize(
    "invalid_input",
    ["missing_scores", "missing_score_column", "missing_composition", "missing_codes", "empty_columns",
     "mismatched_types", "duplicate_scores", "duplicate_composition", "nonfinite_scores", "zero_composition",
     "excess_composition"],
)
def test_anadata_invalid_data_warns_and_skips(ana_data, plot_family, invalid_input, capsys):
    if invalid_input == "missing_scores":
        ana_data.NT_score = None
    elif invalid_input == "missing_score_column":
        ana_data.NT_score = ana_data.NT_score.drop(columns="Niche_NTScore")
    elif invalid_input == "missing_composition":
        ana_data.raw_cell_type_composition = None
    elif invalid_input == "missing_codes":
        ana_data.cell_type_codes = None
    elif invalid_input == "empty_columns":
        ana_data.raw_cell_type_composition = ana_data.raw_cell_type_composition.iloc[:, :0]
    elif invalid_input == "mismatched_types":
        ana_data.raw_cell_type_composition = ana_data.raw_cell_type_composition.rename(columns={"A": "unknown"})
    elif invalid_input == "duplicate_scores":
        ana_data.NT_score.index = [0, 0, 2, 3, 4, 5]
    elif invalid_input == "duplicate_composition":
        ana_data.raw_cell_type_composition.index = [0, 0, 2, 3, 4, 5]
    elif invalid_input == "nonfinite_scores":
        ana_data.NT_score["Niche_NTScore"] = np.inf
    elif invalid_input == "zero_composition":
        ana_data.raw_cell_type_composition.loc[:, :] = 0
    elif invalid_input == "excess_composition":
        ana_data.raw_cell_type_composition.loc[:, :] = 1
    assert getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_anadata")(ana_data) is None
    assert "WARNING:" in capsys.readouterr().err


def test_spot_coding_ids_are_validated(ana_data, capsys):
    _as_spot_data(ana_data)
    ana_data.cell_type_coding_df.index = range(10, 16)
    assert cell_type.plot_violin_cell_type_composition_along_NT_score_from_anadata(ana_data) is None
    assert "coding does not match" in capsys.readouterr().err


@pytest.mark.parametrize("family", ["kde", "hist"])
@pytest.mark.parametrize("value_col", ["Niche_NTScore", "Cell_NTScore"])
@pytest.mark.parametrize("n_rows", [1, 6])
def test_base_stack_plots_trust_separate_tables_and_preserve_artist_kwargs(
    composition_data, monkeypatch, family, value_col, n_rows,
):
    composition = composition_data[["A", "B", "C"]].iloc[:n_rows].copy()
    scores = composition_data[["Niche_NTScore"]].iloc[:n_rows].rename(columns={"Niche_NTScore": value_col}).copy()
    original_composition = composition.copy(deep=True)
    original_scores = scores.copy(deep=True)

    def unexpected_cleaning(*args, **kwargs):
        pytest.fail("Base stack plots must not invoke raw-data cleaning")

    monkeypatch.setattr(cell_type, "_clean_cell_type_composition_nt_score_data", unexpected_cleaning)
    kwargs = {"bins": 3} if family == "hist" else {"grid_size": 40}
    _, ax = getattr(cell_type, f"plot_{family}_cell_type_composition_along_NT_score")(
        ct_composition_df=composition,
        NT_score_df=scores,
        value_col=value_col,
        cell_type_order=["A"],
        alpha=0.4,
        **kwargs,
    )
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["A", "others"]
    artists = ax.patches if family == "hist" else ax.collections
    assert all(artist.get_alpha() == 0.4 for artist in artists)
    assert np.isfinite(ax.get_xlim()).all()
    assert ax.get_xlabel() == ("Niche-level NT score" if value_col == "Niche_NTScore" else "Cell-level NT score")
    pd.testing.assert_frame_equal(composition, original_composition)
    pd.testing.assert_frame_equal(scores, original_scores)


@pytest.mark.parametrize("family", ["kde", "hist"])
@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_stack_wrappers_clean_align_and_reverse_before_plotting(ana_data, monkeypatch, family, spatial_res):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
    ana_data.NT_score["Niche_NTScore"] = [0.2, np.nan, np.inf, -np.inf, "0.8", "invalid"]
    ana_data.NT_score = ana_data.NT_score.iloc[::-1]
    ana_data.raw_cell_type_composition["A"] = [-0.1, np.nan, np.inf, "invalid", "0.1", 0.1]
    ana_data.raw_cell_type_composition["B"] = 0.3
    ana_data.raw_cell_type_composition["C"] = 0.6
    ana_data.raw_cell_type_composition["Sample"] = "sample_1"
    ana_data.options.reverse = True
    original_composition = ana_data.raw_cell_type_composition.copy(deep=True)
    original_scores = ana_data.NT_score.copy(deep=True)

    name = f"plot_{family}_cell_type_composition_along_NT_score"
    base_plot = getattr(cell_type, name)
    captured = {}

    def record_inputs(ct_composition_df, NT_score_df, **kwargs):
        captured["composition"] = ct_composition_df.copy(deep=True)
        captured["scores"] = NT_score_df.copy(deep=True)
        return base_plot(ct_composition_df, NT_score_df, **kwargs)

    monkeypatch.setattr(cell_type, name, record_inputs)
    kwargs = {"bins": 3} if family == "hist" else {"grid_size": 40}
    _, ax = getattr(cell_type, name + "_from_anadata")(
        ana_data, cell_type_order=["C", "A"], alpha=0.4, **kwargs,
    )
    expected_index = original_composition.index[[0, 4]]
    expected_composition = pd.DataFrame(
        {"A": [0, 0.1], "B": [0.3, 0.3], "C": [0.6, 0.6]}, index=expected_index,
    )
    expected_scores = pd.DataFrame({"Niche_NTScore": [0.8, 0.2]}, index=expected_index)
    pd.testing.assert_frame_equal(captured["composition"], expected_composition)
    pd.testing.assert_frame_equal(captured["scores"], expected_scores)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["C", "A", "others"]
    assert np.isfinite(ax.get_xlim()).all()
    pd.testing.assert_frame_equal(ana_data.raw_cell_type_composition, original_composition)
    pd.testing.assert_frame_equal(ana_data.NT_score, original_scores)


@pytest.mark.parametrize("family", ["violin", "kde", "hist"])
def test_anadata_display_limit_warns_and_skips(ana_data, family, capsys):
    names = [f"type_{i}" for i in range(101)]
    ana_data.raw_cell_type_composition = pd.DataFrame(
        1 / len(names), index=ana_data.meta_data_df.index, columns=names,
    )
    ana_data.cell_type_codes = pd.DataFrame({"Cell_Type": names})
    ana_data.meta_data_df["Cell_Type"] = names[0]
    assert getattr(cell_type, f"plot_{family}_cell_type_composition_along_NT_score_from_anadata")(ana_data) is None
    assert "More than 100 cell types" in capsys.readouterr().err


def test_cell_type_order_uses_main_positional_selection_slot(plot_api, plot_family):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = plot_api(["C", "A"], renormalize_shown=True)
    assert _display_labels(result, plot_family) == ["C", "A"]
    assert not any(issubclass(entry.category, DeprecationWarning) for entry in caught)


@pytest.mark.parametrize("from_anadata", [False, True])
def test_composition_parameter_layout(plot_family, from_anadata):
    name = f"plot_{plot_family}_cell_type_composition_along_NT_score"
    if from_anadata:
        name += "_from_anadata"
    parameters = inspect.signature(getattr(cell_type, name)).parameters
    names = list(parameters)
    expected_index = 1 if from_anadata else (4 if plot_family == "violin" else 3)
    assert names[expected_index] == "cell_type_order"
    assert parameters["cell_type_order"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert "cell_types" not in parameters
    if from_anadata:
        assert names[:4] == ["ana_data", "cell_type_order", "cell_type_merge_dict", "renormalize_shown"]
        assert parameters["cell_type_merge_dict"].kind == inspect.Parameter.KEYWORD_ONLY
        assert parameters["cell_type_merge_dict"].default is None
        for parameter in list(parameters.values())[2:]:
            assert parameter.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD)
        explicit_names = [name for name, param in parameters.items() if param.kind != inspect.Parameter.VAR_KEYWORD]
        assert explicit_names[-2:] == ["order", "show_categories"]
        docstring = inspect.getdoc(getattr(cell_type, name))
        assert "All parameters after ``cell_type_order`` are keyword-only." in docstring
        assert docstring.index("\ncell_type_order :") < docstring.index("\ncell_type_merge_dict :")
        assert docstring.index("\ncell_type_merge_dict :") < docstring.index("\nrenormalize_shown :")
    else:
        assert "cell_type_merge_dict" not in parameters
        assert names[:2] == ["ct_composition_df", "NT_score_df"]
        assert "data_df" not in parameters
        assert "order" not in parameters
        assert "show_categories" not in parameters
        docstring = inspect.getdoc(getattr(cell_type, name))
        assert "show_categories" not in docstring
        assert "``order``" not in docstring


def test_anadata_rejects_positional_plot_controls(ana_data, plot_family):
    plot = getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_anadata")
    with pytest.raises(TypeError, match="positional"):
        plot(ana_data, ["A"], True)


def test_anadata_positional_order_with_keyword_merge_and_plot_controls(ana_data, plot_family):
    plot = getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_anadata")
    controls = {"bins": 3, "alpha": 0.4} if plot_family == "hist" else {"grid_size": 40}
    if plot_family == "kde":
        controls["alpha"] = 0.4
    result = plot(
        ana_data, ["AB"], cell_type_merge_dict={"AB": ["A", "B"]},
        renormalize_shown=True, palette={"AB": "#268286"}, figsize=(7, 4), **controls,
    )
    assert _display_labels(result, plot_family) == ["AB"]
    _, axes = result
    if plot_family == "violin":
        assert mpl.colors.to_hex(axes[1].lines[0].get_color()) == "#268286"
        assert axes[-1].patches[0].get_width() == 4
        np.testing.assert_allclose(axes[1].lines[0].get_ydata(), 0.35)
    elif plot_family == "kde":
        assert mpl.colors.to_hex(axes.collections[0].get_facecolor()[0]) == "#268286"
        assert axes.collections[0].get_alpha() == 0.4
    else:
        assert mpl.colors.to_hex(axes.containers[0][0].get_facecolor()) == "#268286"
        assert axes.containers[0][0].get_alpha() == 0.4
        np.testing.assert_allclose([patch.get_height() for patch in axes.containers[0]], 1)


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_pipeline_saves_all_composition_plots(ana_data, spatial_res, tmp_path, monkeypatch):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
    ana_data.NT_score.loc[0, "Niche_NTScore"] = np.inf
    ana_data.options.output = tmp_path
    saved_settings = []
    savefig = mpl.figure.Figure.savefig

    def record_savefig(fig, *args, **kwargs):
        saved_settings.append(kwargs)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", record_savefig)
    assert cell_type.plot_cell_type_along_NT_score(ana_data) is None
    for family in ("violin", "kde", "hist"):
        assert (tmp_path / f"cell_type_composition_along_NT_score_{family}.pdf").read_bytes().startswith(b"%PDF-")
    assert len(saved_settings) == 3
    assert all(settings["transparent"] for settings in saved_settings)


def test_pipeline_preserves_kde_and_hist_when_counts_are_unavailable(ana_data, tmp_path):
    ana_data.meta_data_df = ana_data.meta_data_df.drop(columns="Cell_Type")
    ana_data.options.output = tmp_path
    cell_type.plot_cell_type_along_NT_score(ana_data)
    assert not (tmp_path / "cell_type_composition_along_NT_score_violin.pdf").exists()
    assert (tmp_path / "cell_type_composition_along_NT_score_kde.pdf").exists()
    assert (tmp_path / "cell_type_composition_along_NT_score_hist.pdf").exists()


def test_cell_type_coding_array_loads_and_shares_dataframe_cache(tmp_path):
    expected = pd.DataFrame({"A": [1, 0], "B": [0, 1]}, index=["c1", "c2"])
    expected.to_csv(tmp_path / "ct_coding.csv")
    ana_data = AnaData.__new__(AnaData)
    ana_data.options = SimpleNamespace(NN_dir=tmp_path)
    np.testing.assert_array_equal(ana_data.cell_type_coding, expected.to_numpy())
    pd.testing.assert_frame_equal(ana_data.cell_type_coding_df, expected)
    (tmp_path / "ct_coding.csv").unlink()
    np.testing.assert_array_equal(ana_data.cell_type_coding, expected.to_numpy())


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_merge_none_preserves_rendered_output(ana_data, anadata_plot_api, spatial_res):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
    fig_default, _ = anadata_plot_api()
    fig_none, _ = anadata_plot_api(cell_type_merge_dict=None)
    fig_default.canvas.draw()
    fig_none.canvas.draw()
    np.testing.assert_array_equal(
        np.asarray(fig_default.canvas.buffer_rgba()), np.asarray(fig_none.canvas.buffer_rgba()),
    )


def test_merge_conserves_composition_and_counts_and_filters_unknown_members(ana_data, capsys):
    composition = ana_data.raw_cell_type_composition
    scores = ana_data.NT_score[["Niche_NTScore"]]
    counts = cell_type._calculate_cell_type_count_bar_values_from_anadata(ana_data, ["A", "B", "C"])
    originals = [frame.copy(deep=True) for frame in (composition, scores, counts)]
    mapping = {"AB": ["A", "A", "B", "absent"], "empty": ["unknown"], "empty_list": []}
    original_mapping = deepcopy(mapping)
    merged, merged_counts, shown = cell_type._merge_cell_type_composition_plot_data(
        composition, scores, mapping, cell_types_counts_df=counts,
    )
    assert merged.columns.tolist() == ["AB", "C"]
    assert shown == ["AB"]
    pd.testing.assert_series_equal(merged["AB"], composition["A"] + composition["B"], check_names=False)
    pd.testing.assert_series_equal(merged["C"], composition["C"])
    np.testing.assert_allclose(merged.sum(axis=1), composition.sum(axis=1))
    assert merged_counts.index.tolist() == ["AB", "C"]
    assert merged_counts["count"].tolist() == [4, 2]
    assert merged_counts["count"].sum() == counts["count"].sum()
    messages = capsys.readouterr().err
    assert "absent" in messages and "unknown" in messages and "empty_list" in messages
    assert mapping == original_mapping
    for frame, original in zip((composition, scores, counts), originals):
        pd.testing.assert_frame_equal(frame, original)


def test_merge_plot_data_requires_counts(ana_data):
    counts_parameter = inspect.signature(cell_type._merge_cell_type_composition_plot_data).parameters[
        "cell_types_counts_df"
    ]
    assert counts_parameter.default is inspect.Parameter.empty
    assert counts_parameter.annotation is pd.DataFrame
    with pytest.raises(TypeError, match="cell_types_counts_df"):
        cell_type._merge_cell_type_composition_plot_data(
            ana_data.raw_cell_type_composition, ana_data.NT_score, {"AB": ["A", "B"]},
        )


def test_merge_columns_returns_validated_members_without_counts(ana_data, capsys):
    composition = ana_data.raw_cell_type_composition
    original_composition = composition.copy(deep=True)
    mapping = {"AB": ["A", "A", "B", "absent"], "Empty": []}
    original_mapping = deepcopy(mapping)
    merged, groups, shown = cell_type._merge_cell_type_composition_columns(
        composition, ana_data.NT_score, mapping,
    )
    assert groups == {"AB": ["A", "B"]}
    assert shown == ["AB"]
    assert merged.columns.tolist() == ["AB", "C"]
    np.testing.assert_allclose(merged["AB"], composition["A"] + composition["B"])
    np.testing.assert_allclose(merged.sum(axis=1), composition.sum(axis=1))
    assert "absent" in capsys.readouterr().err
    assert mapping == original_mapping
    pd.testing.assert_frame_equal(composition, original_composition)


@pytest.mark.parametrize("plot_family", ["kde", "hist"])
@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_merge_kde_hist_does_not_require_count_data(ana_data, anadata_plot_api, plot_family, spatial_res, monkeypatch):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
        ana_data.cell_type_coding_df = None
    else:
        ana_data.meta_data_df = ana_data.meta_data_df.drop(columns="Cell_Type")

    def unexpected_count_loading(*args, **kwargs):
        pytest.fail("KDE/hist merging must not load cell-type counts.")

    monkeypatch.setattr(cell_type, "_calculate_cell_type_count_bar_values_from_anadata", unexpected_count_loading)
    result = anadata_plot_api(cell_type_merge_dict={"AB": ["A", "B"]})
    assert _display_labels(result, plot_family) == ["AB", "others"]


def test_merge_group_name_collision_is_reachable(anadata_plot_api, ana_data):
    original_composition = ana_data.raw_cell_type_composition.copy(deep=True)
    with pytest.raises(ValueError, match=r"Merge group names collide with unmapped cell types: \['C'\]"):
        anadata_plot_api(cell_type_merge_dict={"C": ["A", "B"]})
    pd.testing.assert_frame_equal(ana_data.raw_cell_type_composition, original_composition)


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_merge_happens_after_filtering_and_preserves_anchor_counts(ana_data, plot_family, spatial_res, monkeypatch):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
        ana_data.cell_type_coding_df = ana_data.cell_type_coding_df.iloc[::-1][["C", "A", "B"]]
    ana_data.NT_score["Niche_NTScore"] = [0.1, np.nan, 0.4, np.inf, 0.8, -np.inf]
    ana_data.NT_score = ana_data.NT_score.iloc[::-1]
    ana_data.options.reverse = True
    original_composition = ana_data.raw_cell_type_composition.copy(deep=True)
    original_scores = ana_data.NT_score.copy(deep=True)
    mapping = {"AB": ["A", "B"]}
    original_mapping = deepcopy(mapping)
    name = f"plot_{plot_family}_cell_type_composition_along_NT_score"
    base_plot = getattr(cell_type, name)
    captured = {}

    def record_inputs(ct_composition_df, NT_score_df, **kwargs):
        captured["composition"] = ct_composition_df.copy(deep=True)
        captured["scores"] = NT_score_df.copy(deep=True)
        captured["counts"] = kwargs.get("cell_types_counts_df")
        assert "cell_type_merge_dict" not in kwargs
        return base_plot(ct_composition_df, NT_score_df, **kwargs)

    monkeypatch.setattr(cell_type, name, record_inputs)
    kwargs = {"bins": 3} if plot_family == "hist" else {"grid_size": 40}
    result = getattr(cell_type, name + "_from_anadata")(ana_data, cell_type_merge_dict=mapping, **kwargs)
    assert captured["composition"].columns.tolist() == ["AB", "C"]
    assert captured["composition"].index.tolist() == [0, 2, 4]
    np.testing.assert_allclose(captured["composition"]["AB"], [0.9, 0.9, 0.4])
    np.testing.assert_allclose(captured["scores"]["Niche_NTScore"], [0.9, 0.6, 0.2])
    expected_labels = ["AB"] if plot_family == "violin" else ["AB", "others"]
    assert _display_labels(result, plot_family) == expected_labels
    if plot_family == "violin":
        assert captured["counts"]["count"].tolist() == ([8, 3] if spatial_res == "spot" else [2, 1])
        assert result[1][-1].patches[0].get_width() == (8 if spatial_res == "spot" else 2)
    else:
        assert captured["counts"] is None
    assert mapping == original_mapping
    pd.testing.assert_frame_equal(ana_data.raw_cell_type_composition, original_composition)
    pd.testing.assert_frame_equal(ana_data.NT_score, original_scores)


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
@pytest.mark.parametrize("renormalize_shown", [False, True])
def test_merge_preserves_hidden_composition_or_renormalizes(
    ana_data, anadata_plot_api, plot_family, spatial_res, renormalize_shown,
):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
    ana_data.raw_cell_type_composition.loc[:, "A"] = 0.1
    ana_data.raw_cell_type_composition.loc[:, "B"] = 0.2
    ana_data.raw_cell_type_composition.loc[:, "C"] = 0.7
    result = anadata_plot_api(cell_type_merge_dict={"AB": ["A", "B"]}, renormalize_shown=renormalize_shown)
    expected_fraction = 1 if renormalize_shown else 0.3
    labels = ["AB"]
    if plot_family != "violin" and not renormalize_shown:
        labels.append("others")
    assert _display_labels(result, plot_family) == labels
    _, axes = result
    if plot_family == "violin":
        np.testing.assert_allclose(axes[1].lines[0].get_ydata(), 0.35 * expected_fraction)
        assert axes[-1].patches[0].get_width() == (15 if spatial_res == "spot" else 4)
    elif plot_family == "hist":
        np.testing.assert_allclose([patch.get_height() for patch in axes.containers[0]], expected_fraction)
        if not renormalize_shown:
            np.testing.assert_allclose([patch.get_height() for patch in axes.containers[1]], 0.7)
            assert mpl.colors.to_hex(axes.containers[1][0].get_facecolor()) == "#808080"
    else:
        assert axes.collections[0].get_paths()[0].vertices[:, 1].max() == pytest.approx(expected_fraction)
        if not renormalize_shown:
            assert mpl.colors.to_hex(axes.collections[-1].get_facecolor()[0]) == "#808080"


def test_merged_groups_default_to_mean_score_order_and_use_group_palette(anadata_plot_api, plot_family):
    palette = {"Early": "#268286", "Late": "#9d5044"}
    result = anadata_plot_api(
        cell_type_merge_dict={"Late": ["C"], "Early": ["A", "B"]}, palette=palette,
    )
    assert _display_labels(result, plot_family) == ["Early", "Late"]
    _, axes = result
    if plot_family == "violin":
        colors = [axes[1].lines[0].get_color(), axes[1].lines[2].get_color()]
        assert [patch.get_width() for patch in axes[-1].patches] == [4, 2]
    elif plot_family == "hist":
        colors = [container[0].get_facecolor() for container in axes.containers]
    else:
        colors = [collection.get_facecolor()[0] for collection in axes.collections]
    assert [mpl.colors.to_hex(color) for color in colors] == [palette["Early"], palette["Late"]]


def test_merge_subset_uses_new_labels_and_gray_fallback(anadata_plot_api, plot_family):
    result = anadata_plot_api(
        cell_type_merge_dict={"Late": ["C"], "Early": ["A", "B"]},
        cell_type_order=["Early"], palette=["#808080"],
    )
    labels = ["Early"] if plot_family == "violin" else ["Early", "others"]
    assert _display_labels(result, plot_family) == labels
    _, axes = result
    if plot_family == "violin":
        assert mpl.colors.to_hex(axes[1].lines[0].get_color()) == "#808080"
    elif plot_family == "hist":
        assert mpl.colors.to_hex(axes.containers[0][0].get_facecolor()) == "#808080"
        assert mpl.colors.to_hex(axes.containers[-1][0].get_facecolor()) == "#a0a0a0"
    else:
        assert mpl.colors.to_hex(axes.collections[0].get_facecolor()[0]) == "#808080"
        assert mpl.colors.to_hex(axes.collections[-1].get_facecolor()[0]) == "#a0a0a0"


def test_merge_selection_aliases_refer_to_new_groups(anadata_plot_api, plot_family):
    with pytest.warns(DeprecationWarning) as caught:
        result = anadata_plot_api(
            cell_type_merge_dict={"Late": ["C"], "Early": ["A", "B"]},
            cell_type_order=["Late", "Early"], order=["Early"], show_categories=["Late"],
        )
    assert len(caught) == 2
    assert _display_labels(result, plot_family) == ["Late", "Early"]


def test_merge_cannot_display_unmapped_original_types(anadata_plot_api, capsys):
    assert anadata_plot_api(cell_type_merge_dict={"AB": ["A", "B"]}, cell_type_order=["C"]) is None
    assert "Unknown merged cell type(s)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "mapping",
    [[], {"Group": "A"}, {"Group": ("A", "B")}, {"Group": [1]}, {1: ["A"]}, {"": ["A"]},
     {" ": ["A"]}, {"Niche_NTScore": ["A"]}, {"others": ["A"]},
     {"X": ["A", "B"], "Y": ["B", "C"]}, {"C": ["A", "B"]}],
)
def test_invalid_merge_mapping_raises_value_error(anadata_plot_api, mapping):
    with pytest.raises(ValueError):
        anadata_plot_api(cell_type_merge_dict=mapping)


@pytest.mark.parametrize("mapping", [{}, {"Empty": []}, {"Empty": ["absent"]}])
def test_merge_without_valid_members_warns_and_skips(anadata_plot_api, capsys, mapping):
    assert anadata_plot_api(cell_type_merge_dict=mapping) is None
    assert "No usable cell type merge groups" in capsys.readouterr().err


def test_zero_composition_merge_group_warns_and_skips(ana_data, anadata_plot_api, capsys):
    ana_data.raw_cell_type_composition.loc[:, ["A", "B"]] = 0
    assert anadata_plot_api(cell_type_merge_dict={"AB": ["A", "B"]}) is None
    assert "No merged cell types to show" in capsys.readouterr().err


@pytest.mark.parametrize("mapping", [{"A": ["A", "B"]}, {"A": ["B"], "B": ["A"]}])
def test_merge_can_reuse_consumed_original_names(ana_data, mapping):
    composition = ana_data.raw_cell_type_composition
    counts = cell_type._calculate_cell_type_count_bar_values_from_anadata(ana_data, composition.columns.tolist())
    merged, merged_counts, shown = cell_type._merge_cell_type_composition_plot_data(
        composition, ana_data.NT_score, mapping, cell_types_counts_df=counts,
    )
    np.testing.assert_allclose(merged.sum(axis=1), composition.sum(axis=1))
    assert merged_counts["count"].sum() == counts["count"].sum()
    assert set(shown) == set(mapping)
    for group, members in mapping.items():
        np.testing.assert_allclose(merged[group], composition[members].sum(axis=1))
        assert merged_counts.loc[group, "count"] == counts.loc[members, "count"].sum()


def test_merged_violin_width_scale_uses_group_name(ana_data):
    ana_data.raw_cell_type_composition.loc[:, "A"] = 0.1
    ana_data.raw_cell_type_composition.loc[:, "B"] = 0.2
    ana_data.raw_cell_type_composition.loc[:, "C"] = 0.7
    _, axes = cell_type.plot_violin_cell_type_composition_along_NT_score_from_anadata(
        ana_data, cell_type_merge_dict={"AB": ["A", "B"]},
        violin_width_scale={"AB": 3}, max_violin_width=0.1, grid_size=40,
    )
    assert len(axes) == 4
    np.testing.assert_allclose(axes[1].lines[0].get_ydata(), 0.09)
    assert [text.get_text() for text in axes[2].texts] == ["33.33%"]


@pytest.mark.parametrize("spatial_res", ["cell", "spot"])
def test_merged_plots_save_transparent_pdfs(ana_data, anadata_plot_api, plot_family, spatial_res, tmp_path, monkeypatch):
    if spatial_res == "spot":
        _as_spot_data(ana_data)
    ana_data.options.output = tmp_path
    savefig = mpl.figure.Figure.savefig
    saved_settings = []

    def record_savefig(fig, *args, **kwargs):
        saved_settings.append(kwargs)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", record_savefig)
    assert anadata_plot_api(cell_type_merge_dict={"AB": ["A", "B"]}, palette={"AB": "#268286"}) is None
    output = tmp_path / f"cell_type_composition_along_NT_score_{plot_family}.pdf"
    assert output.read_bytes().startswith(b"%PDF-")
    assert len(saved_settings) == 1
    assert saved_settings[0]["transparent"] is True
