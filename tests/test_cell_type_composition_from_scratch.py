"""NN-only custom plotting, AnaData fallbacks and ID-alignment regressions."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import inspect

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.sparse import csr_matrix, save_npz

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")

from ONTraC.analysis import cell_type
from ONTraC.analysis.data import AnaData


class NNOnlyAnaData(AnaData):
    """Fail if plotting reads original annotation or downstream artifacts."""

    @property
    def NT_score(self):
        pytest.fail("Scratch plotting must not read stored NT scores.")

    @property
    def raw_cell_type_composition(self):
        pytest.fail("Scratch plotting must not read original composition.")

    @property
    def cell_type_codes(self):
        pytest.fail("Scratch plotting must not read original cell-type codes.")

    @property
    def cell_type_coding_df(self):
        pytest.fail("Scratch plotting must not read original cell-type coding.")


@pytest.fixture
def nn_input(tmp_path):
    ids = [f"S{sample}_{cell}" for sample in (1, 2) for cell in range(3)]
    metadata = pd.DataFrame(
        {"Cell_ID": ids, "Sample": ["S1"] * 3 + ["S2"] * 3,
         "Cell_Type": ["original"] * 6, "x": range(6), "y": range(6)},
    )
    metadata.to_csv(tmp_path / "meta_data.csv", index=False)
    weights = [np.array([[1, 3, 0], [0, 1, 1], [1, 0, 1]], dtype=float),
               np.array([[2, 0, 1], [1, 1, 0], [0, 2, 1]], dtype=float)]
    samples = []
    for i, sample_name in enumerate(("S1", "S2")):
        weight_file = f"{sample_name}_NicheWeightMatrix.npz"
        save_npz(tmp_path / weight_file, csr_matrix(weights[i]))
        samples.append({"Name": sample_name, "NicheWeightMatrix": weight_file, "Features": "not_needed.csv.gz"})
    (tmp_path / "samples.yaml").write_text(yaml.safe_dump({"Data": samples}))
    options = SimpleNamespace(NN_dir=str(tmp_path), NT_dir=None, GNN_dir=None, reverse=False, output=None)
    ana_data = NNOnlyAnaData(options)
    index = ana_data.meta_data_df.index
    scores = pd.DataFrame({"Niche_NTScore": [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]}, index=index)
    annotations = pd.DataFrame({"Cell_Type": ["A", "B", "C", "A", "C", "B"]}, index=index)
    expected = pd.DataFrame(
        [[0.25, 0.75, 0], [0, 0.5, 0.5], [0.5, 0, 0.5],
         [2 / 3, 1 / 3, 0], [0.5, 0, 0.5], [0, 1 / 3, 2 / 3]],
        index=index, columns=["A", "B", "C"],
    )
    return SimpleNamespace(ana=ana_data, scores=scores, annotations=annotations, expected=expected, weights=weights)


@pytest.fixture(params=["violin", "kde", "hist"])
def plot_family(request):
    return request.param


@pytest.fixture(autouse=True)
def close_figures():
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        yield
    plt.close("all")


def _prepare(data, **kwargs):
    return cell_type._prepare_cell_type_composition_nt_score_data_from_scratch(
        data.ana, data.scores, data.annotations, **kwargs,
    )


def _plot(data, family, *args, **kwargs):
    controls = {"bins": 3} if family == "hist" else {"grid_size": 40}
    controls.update(kwargs)
    return getattr(cell_type, f"plot_{family}_cell_type_composition_along_NT_score_from_scratch")(
        data.ana, data.scores, data.annotations, *args, **controls,
    )


def _labels(result, family):
    _, axes = result
    if family == "violin":
        return [tick.get_text() for tick in axes[1].get_yticklabels()]
    return [text.get_text() for text in axes.get_legend().get_texts()]


def test_nn_only_preparation_matches_saved_weights_and_custom_anchor_counts(nn_input):
    composition, scores, counts = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected)
    pd.testing.assert_frame_equal(scores, nn_input.scores)
    assert counts["count"].to_dict() == {"A": 2, "B": 2, "C": 2}
    assert not Path(nn_input.ana.options.NN_dir, "cell_type_code.csv").exists()
    assert not Path(nn_input.ana.options.NN_dir, "ct_coding.csv").exists()
    assert not Path(nn_input.ana.options.NN_dir, "not_needed.csv.gz").exists()
    assert not list(Path(nn_input.ana.options.NN_dir).glob("*Coordinates*"))
    assert all("Coordinates" not in sample for sample in nn_input.ana.rel_params["Data"])
    assert not any(name.startswith("_cell_type") or name == "_NT_score" for name in vars(nn_input.ana))


def test_shuffled_partial_scores_filter_centers_only_and_ignore_extra_ids_silently(nn_input, capsys):
    nn_input.scores = pd.DataFrame(
        {"Niche_NTScore": [0.4, np.nan, 0.1, np.inf, "bad", -np.inf, 99]},
        index=["S2_0", "S1_1", "S1_0", "S1_2", "S2_1", "S2_2", "extra"],
    )
    nn_input.annotations = pd.concat([
        nn_input.annotations.iloc[::-1], pd.DataFrame({"Cell_Type": [None]}, index=["extra"]),
    ])
    nn_input.ana.options.reverse = True
    original_scores = nn_input.scores.copy(deep=True)
    original_annotations = nn_input.annotations.copy(deep=True)
    original_metadata = nn_input.ana.meta_data_df.copy(deep=True)
    original_samples = deepcopy(nn_input.ana.rel_params)
    capsys.readouterr()
    composition, scores, counts = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected.loc[["S1_0", "S2_0"]])
    assert composition.loc["S1_0", "B"] == 0.75  # NaN-score B neighbor is retained.
    assert scores.index.tolist() == ["S1_0", "S2_0"]
    np.testing.assert_allclose(scores["Niche_NTScore"], [0.9, 0.6])
    assert counts["count"].to_dict() == {"B": 0, "C": 0, "A": 2}
    assert "WARNING" not in capsys.readouterr().err.upper()
    pd.testing.assert_frame_equal(nn_input.scores, original_scores)
    pd.testing.assert_frame_equal(nn_input.annotations, original_annotations)
    pd.testing.assert_frame_equal(nn_input.ana.meta_data_df, original_metadata)
    assert nn_input.ana.rel_params == original_samples


def test_missing_scores_and_nullable_scores_exclude_centers_only(nn_input):
    nn_input.scores = pd.DataFrame(
        {"Niche_NTScore": pd.array([0.1, pd.NA], dtype="Float64")}, index=["S1_0", "S1_1"],
    )
    composition, scores, counts = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected.loc[["S1_0"]])
    assert scores["Niche_NTScore"].tolist() == [0.1]
    assert counts["count"].to_dict() == {"A": 1, "B": 0, "C": 0}


def test_interleaved_metadata_preserves_each_samples_nn_order(nn_input):
    nn_input.ana.meta_data_df = nn_input.ana.meta_data_df.iloc[[3, 0, 4, 1, 5, 2]]
    nn_input.ana.rel_params["Data"].reverse()
    composition, scores, _ = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected.reindex(nn_input.ana.meta_data_df.index))
    pd.testing.assert_frame_equal(scores, nn_input.scores.reindex(nn_input.ana.meta_data_df.index))


def test_matrix_alignment_uses_sample_filtered_metadata_order(nn_input):
    permutation = [2, 0, 1]
    nn_input.ana.meta_data_df = nn_input.ana.meta_data_df.iloc[permutation + [3, 4, 5]]
    matrix = nn_input.weights[0][np.ix_(permutation, permutation)]
    save_npz(nn_input.ana.rel_params["Data"][0]["NicheWeightMatrix"], csr_matrix(matrix))
    composition, scores, _ = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected.reindex(nn_input.ana.meta_data_df.index))
    pd.testing.assert_frame_equal(scores, nn_input.scores.reindex(nn_input.ana.meta_data_df.index))


@pytest.mark.parametrize("coordinate_entry", [None, "nonexistent_coordinates.csv", {"invalid": "unused"}])
def test_coordinate_manifest_entries_are_ignored(nn_input, plot_family, coordinate_entry, monkeypatch):
    for sample in nn_input.ana.rel_params["Data"]:
        sample["Coordinates"] = coordinate_entry

    def unexpected_csv_read(*args, **kwargs):
        pytest.fail("Scratch recomputation must not read coordinate CSVs.")

    monkeypatch.setattr(cell_type.pd, "read_csv", unexpected_csv_read)
    result = _plot(nn_input, plot_family)
    assert set(_labels(result, plot_family)) == {"A", "B", "C"}


def test_sparse_composition_result_is_converted_to_dataframe(nn_input, monkeypatch):
    calculate = cell_type.calc_cell_type_composition
    monkeypatch.setattr(cell_type, "calc_cell_type_composition", lambda *args: csr_matrix(calculate(*args)))
    composition, _, _ = _prepare(nn_input)
    pd.testing.assert_frame_equal(composition, nn_input.expected)


def test_unused_categories_and_extra_labels_are_not_loaded(nn_input):
    nn_input.annotations["Cell_Type"] = pd.Categorical(
        nn_input.annotations["Cell_Type"], categories=["unused", "C", "B", "A"],
    )
    nn_input.annotations = pd.concat([
        nn_input.annotations, pd.DataFrame({"Cell_Type": ["extra_category"]}, index=["extra"]),
    ])
    composition, _, counts = _prepare(nn_input)
    assert composition.columns.tolist() == ["A", "B", "C"]
    assert counts.index.tolist() == ["A", "B", "C"]


@pytest.mark.parametrize("spot", [False, True])
def test_wide_coding_normalizes_composition_but_retains_raw_anchor_counts(nn_input, spot):
    nn_input.annotations = pd.DataFrame(
        [[2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 1, 0], [0, 2, 2], [0, 0, 5]],
        index=nn_input.ana.meta_data_df.index, columns=["A", "B", "C"],
    )
    if spot:
        _as_spot_data(nn_input)
    composition, _, counts = _prepare(nn_input, annotation_col=None)
    np.testing.assert_allclose(composition.sum(axis=1), 1)
    np.testing.assert_allclose(composition.loc["S2_0"], [1 / 3, 1 / 3, 1 / 3])
    assert counts["count"].to_dict() == {"A": 3, "B": 6, "C": 11}
    nn_input.scores = nn_input.scores.loc[["S1_0", "S2_1"]]
    _, _, counts = _prepare(nn_input, annotation_col=None)
    assert counts["count"].to_dict() == {"A": 2, "B": 2, "C": 2}


def _as_spot_data(data):
    for frame in (data.ana.meta_data_df, data.annotations, data.scores, data.expected):
        frame.index = frame.index.rename("Spot_ID")
    data.ana.options.spatial_res = "spot"


@pytest.mark.parametrize("spot", [False, True])
def test_all_scratch_plots_use_custom_types_and_support_nn_only_data(nn_input, plot_family, spot):
    if spot:
        _as_spot_data(nn_input)
    expected_order = sorted(
        nn_input.expected.columns,
        key=lambda name: np.average(nn_input.scores["Niche_NTScore"], weights=nn_input.expected[name]),
    )
    result = _plot(nn_input, plot_family)
    assert _labels(result, plot_family) == expected_order
    if plot_family == "violin":
        axes = result[1]
        assert len(axes) == 3
        assert axes[0].get_ylabel() == ("All spots" if spot else "All cells")
        assert axes[-1].get_xlabel() == ("Number of spots" if spot else "Number of cells")
        assert [bar.get_width() for bar in axes[-1].patches] == [2, 2, 2]


@pytest.mark.parametrize("renormalize", [False, True])
def test_display_subset_palette_and_normalization(nn_input, plot_family, renormalize):
    kwargs = {"alpha": 0.4} if plot_family != "violin" else {}
    result = _plot(
        nn_input, plot_family, ["C", "A"], renormalize_shown=renormalize,
        palette={"C": "#268286", "A": "#9d5044"}, figsize=(7, 4), **kwargs,
    )
    expected = ["C", "A"]
    if plot_family != "violin" and not renormalize:
        expected.append("others")
    assert _labels(result, plot_family) == expected
    if plot_family == "violin":
        assert mpl.colors.to_hex(result[1][1].lines[0].get_color()) == "#268286"
    elif plot_family == "kde":
        assert result[1].collections[0].get_alpha() == 0.4
        if not renormalize:
            assert mpl.colors.to_hex(result[1].collections[-1].get_facecolor()[0]) == "#808080"
    else:
        assert result[1].containers[0][0].get_alpha() == 0.4
        np.testing.assert_allclose(
            np.sum([[patch.get_height() for patch in container] for container in result[1].containers], axis=0), 1,
        )
        if not renormalize:
            assert mpl.colors.to_hex(result[1].containers[-1][0].get_facecolor()) == "#808080"


def test_custom_column_names_are_positional_and_forwarded(nn_input, plot_family):
    nn_input.scores = nn_input.scores.rename(columns={"Niche_NTScore": "External_score"})
    nn_input.annotations = nn_input.annotations.rename(columns={"Cell_Type": "custom_label"})
    result = _plot(nn_input, plot_family, ["B", "A"], "External_score", "custom_label", renormalize_shown=True)
    assert _labels(result, plot_family) == ["B", "A"]
    if plot_family != "violin":
        assert result[1].get_xlabel() == "External_score"


def test_scratch_api_signatures_and_docstrings(plot_family):
    plot = getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_scratch")
    parameters = inspect.signature(plot).parameters
    names = list(parameters)
    assert names[:6] == ["ana_data", "NTScore_df", "cell_type_annotation_df", "cell_type_order",
                         "value_col", "annotation_col"]
    for name in names[:6]:
        assert parameters[name].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    for name in names[6:]:
        assert parameters[name].kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD)
    assert "cell_type_merge_dict" not in parameters
    assert "order" not in parameters
    assert "show_categories" not in parameters
    assert parameters["value_col"].default == "Niche_NTScore"
    assert parameters["annotation_col"].default == "Cell_Type"
    assert parameters["NTScore_df"].default is None
    assert parameters["cell_type_annotation_df"].default is None
    docstring = inspect.getdoc(plot)
    assert "All parameters after ``annotation_col`` are keyword-only." in docstring
    assert "original within-sample NN metadata order" in docstring
    assert "does not require coordinate files" in docstring
    for name in names:
        assert f"\n{name} :" in docstring
    assert "Raises\n------" in docstring


def test_plot_controls_are_keyword_only(nn_input, plot_family):
    with pytest.raises(TypeError, match="positional"):
        _plot(nn_input, plot_family, None, "Niche_NTScore", "Cell_Type", True)


def test_violin_scale_and_custom_labels(nn_input):
    _, axes = _plot(
        nn_input, "violin", ["B"], max_violin_width=0.1, violin_width_scale={"B": 2},
        show_fill=True, linewidth=2, top_density_name="All observations", count_name="Anchors",
        category_name="Custom types", value_name="My score", show_grid=True,
    )
    assert len(axes) == 4
    assert axes[0].get_ylabel() == "All observations"
    assert axes[1].get_ylabel() == "Custom types"
    assert axes[1].get_xlabel() == "My score"
    assert axes[1].lines[0].get_linewidth() == 2
    assert axes[-1].get_xlabel() == "Anchors"
    assert [label.get_text() for label in axes[2].texts] == ["50%"]


@pytest.mark.parametrize("cut", [0, 1.5])
def test_scratch_violin_cut_uses_retained_niche_composition_support(nn_input, cut):
    nn_input.scores.loc["S1_1", "Niche_NTScore"] = np.nan
    nn_input.scores = nn_input.scores.iloc[::-1]
    nn_input.annotations = nn_input.annotations.iloc[::-1]
    nn_input.ana.options.reverse = True
    result = _plot(nn_input, "violin", cell_type_order=["A", "B", "C"], cut=cut)
    finite_ids = nn_input.ana.meta_data_df.index.difference(["S1_1"], sort=False)
    scores = 1 - nn_input.scores.loc[finite_ids, "Niche_NTScore"]
    for row, name in enumerate(["A", "B", "C"]):
        weights = nn_input.expected.loc[finite_ids, name]
        observed = scores[weights > 0]
        if cut:
            kde = cell_type.gaussian_kde(observed, weights=weights[weights > 0])
            extension = cut * np.sqrt(kde.covariance[0, 0])
        else:
            extension = 0
        x = result[1][1].lines[2 * row].get_xdata()
        assert x.min() == pytest.approx(observed.min() - extension)
        assert x.max() == pytest.approx(observed.max() + extension)
    assert all("Coordinates" not in sample for sample in nn_input.ana.rel_params["Data"])
    assert [patch.get_width() for patch in result[1][-1].patches] == [2, 1, 2]


@pytest.mark.parametrize("spot", [False, True])
def test_wide_annotations_plot_in_all_families(nn_input, plot_family, spot):
    nn_input.annotations = pd.get_dummies(nn_input.annotations["Cell_Type"], dtype=float)
    if spot:
        _as_spot_data(nn_input)
    result = _plot(nn_input, plot_family, annotation_col=None)
    assert set(_labels(result, plot_family)) == {"A", "B", "C"}


def test_rendered_extra_inputs_are_ignored_without_warnings(nn_input, plot_family, capsys):
    first = _plot(nn_input, plot_family)
    nn_input.annotations = pd.concat([
        nn_input.annotations, pd.DataFrame({"Cell_Type": [None]}, index=["outside"]),
    ])
    nn_input.scores = pd.concat([
        nn_input.scores, pd.DataFrame({"Niche_NTScore": ["bad"]}, index=["outside"]),
    ])
    capsys.readouterr()
    second = _plot(nn_input, plot_family)
    first[0].canvas.draw()
    second[0].canvas.draw()
    np.testing.assert_array_equal(np.asarray(first[0].canvas.buffer_rgba()), np.asarray(second[0].canvas.buffer_rgba()))
    assert "WARNING" not in capsys.readouterr().err.upper()


@pytest.mark.parametrize("invalid_score", [np.nan, np.inf, -np.inf, "bad"])
def test_no_finite_centers_warns_and_skips(nn_input, plot_family, invalid_score, capsys):
    nn_input.scores = pd.DataFrame({"Niche_NTScore": [invalid_score] * 6}, index=nn_input.scores.index)
    assert _plot(nn_input, plot_family) is None
    assert "No finite NT score" in capsys.readouterr().err


@pytest.mark.parametrize("invalid", ["missing_id", "missing_label", "duplicate_id", "null_id", "missing_column",
                                     "duplicate_column", "numeric_label", "blank_label", "score_name", "others_name",
                                     "unhashable_label"])
def test_invalid_categorical_annotations_are_rejected(nn_input, invalid):
    frame = nn_input.annotations.copy()
    if invalid == "missing_id":
        frame = frame.iloc[:-1]
    elif invalid == "missing_label":
        frame.loc[frame.index[0], "Cell_Type"] = None
    elif invalid == "duplicate_id":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif invalid == "null_id":
        frame.index = [None] + frame.index.tolist()[1:]
    elif invalid == "missing_column":
        frame = frame.rename(columns={"Cell_Type": "wrong"})
    elif invalid == "duplicate_column":
        frame = pd.concat([frame, frame], axis=1)
    elif invalid == "unhashable_label":
        frame.at[frame.index[0], "Cell_Type"] = ["A", "B"]
    else:
        frame.loc[frame.index[0], "Cell_Type"] = {
            "numeric_label": 1, "blank_label": " ", "score_name": "Niche_NTScore", "others_name": "others",
        }[invalid]
    nn_input.annotations = frame
    with pytest.raises(ValueError):
        _prepare(nn_input)


@pytest.mark.parametrize("invalid_value", [-1, np.nan, np.inf, -np.inf, "bad", pd.NA, 1 + 1j])
def test_invalid_wide_annotation_values_are_rejected(nn_input, invalid_value):
    nn_input.annotations = pd.get_dummies(nn_input.annotations["Cell_Type"], dtype=float).astype(object)
    nn_input.annotations.iloc[0, 0] = invalid_value
    with pytest.raises(ValueError, match="numeric, finite and non-negative"):
        _prepare(nn_input, annotation_col=None)


@pytest.mark.parametrize("invalid", ["zero_row", "empty", "blank_name", "score_name", "others_name"])
def test_invalid_wide_annotation_structure_is_rejected(nn_input, invalid):
    frame = pd.get_dummies(nn_input.annotations["Cell_Type"], dtype=float)
    if invalid == "zero_row":
        frame.iloc[0] = 0
    elif invalid == "empty":
        frame = frame.iloc[:, :0]
    else:
        frame = frame.rename(columns={"A": {"blank_name": "", "score_name": "Niche_NTScore", "others_name": "others"}[invalid]})
    nn_input.annotations = frame
    with pytest.raises(ValueError):
        _prepare(nn_input, annotation_col=None)


@pytest.mark.parametrize("overflow", ["row", "count"])
def test_overflowing_wide_annotation_totals_are_rejected(nn_input, overflow):
    nn_input.annotations = pd.DataFrame(1e308, index=nn_input.annotations.index, columns=["A"])
    if overflow == "row":
        nn_input.annotations["B"] = 1e308
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="finite"):
            _prepare(nn_input, annotation_col=None)


@pytest.mark.parametrize("invalid", ["missing_column", "duplicate_id", "null_id", "duplicate_column"])
def test_invalid_score_schema_is_rejected(nn_input, invalid):
    if invalid == "missing_column":
        nn_input.scores = nn_input.scores.rename(columns={"Niche_NTScore": "wrong"})
    elif invalid == "duplicate_id":
        nn_input.scores = pd.concat([nn_input.scores, nn_input.scores.iloc[:1]])
    elif invalid == "null_id":
        nn_input.scores.index = [None] + nn_input.scores.index.tolist()[1:]
    else:
        nn_input.scores = pd.concat([nn_input.scores, nn_input.scores], axis=1)
    with pytest.raises(ValueError):
        _prepare(nn_input)


@pytest.mark.parametrize("invalid", ["duplicate_id", "null_id", "missing_sample", "null_sample"])
def test_invalid_metadata_is_rejected(nn_input, invalid):
    frame = nn_input.ana.meta_data_df
    if invalid == "duplicate_id":
        nn_input.ana.meta_data_df = pd.concat([frame, frame.iloc[:1]])
    elif invalid == "null_id":
        frame.index = [None] + frame.index.tolist()[1:]
    elif invalid == "missing_sample":
        nn_input.ana.meta_data_df = frame.drop(columns="Sample")
    else:
        frame.loc[frame.index[0], "Sample"] = None
    with pytest.raises(ValueError, match="NN metadata"):
        _prepare(nn_input)


@pytest.mark.parametrize("invalid", ["duplicate_sample", "unknown_sample", "empty", "missing_key"])
def test_invalid_manifest_is_rejected(nn_input, invalid):
    samples = nn_input.ana.rel_params["Data"]
    if invalid == "duplicate_sample":
        samples[1]["Name"] = samples[0]["Name"]
    elif invalid == "unknown_sample":
        samples[1]["Name"] = "other"
    elif invalid == "empty":
        nn_input.ana.rel_params["Data"] = []
    else:
        del samples[0]["NicheWeightMatrix"]
    with pytest.raises(ValueError):
        _prepare(nn_input)


def test_invalid_manifest_path_is_rejected(nn_input):
    nn_input.ana.rel_params["Data"][0]["NicheWeightMatrix"] = None
    with pytest.raises(ValueError, match="paths must be strings or Path objects"):
        _prepare(nn_input)


@pytest.mark.parametrize("input_name", ["scores", "annotations"])
def test_non_dataframe_inputs_are_rejected(nn_input, input_name):
    setattr(nn_input, input_name, "not_a_dataframe")
    with pytest.raises(ValueError, match="DataFrame"):
        _prepare(nn_input)


@pytest.mark.parametrize("invalid", ["shape", "negative", "nan", "infinite", "zero_row", "complex"])
def test_invalid_niche_weights_are_rejected(nn_input, invalid):
    matrix = nn_input.weights[0].copy()
    if invalid == "shape":
        matrix = matrix[:2]
    elif invalid == "zero_row":
        matrix[0] = 0
    elif invalid == "complex":
        matrix = matrix.astype(complex)
        matrix[0, 0] = 1 + 1j
    else:
        matrix[0, 0] = {"negative": -1, "nan": np.nan, "infinite": np.inf}[invalid]
    save_npz(nn_input.ana.rel_params["Data"][0]["NicheWeightMatrix"], csr_matrix(matrix))
    with pytest.raises(ValueError):
        _prepare(nn_input)


def test_missing_nn_artifacts_report_file_error(nn_input):
    Path(nn_input.ana.rel_params["Data"][0]["NicheWeightMatrix"]).unlink()
    with pytest.raises(OSError):
        _prepare(nn_input)


def test_saved_pdf_is_transparent_and_uses_existing_filename(nn_input, plot_family, tmp_path, monkeypatch):
    output = tmp_path / "plots"
    output.mkdir()
    nn_input.ana.options.output = output
    savefig = mpl.figure.Figure.savefig
    settings = []

    def record_savefig(fig, *args, **kwargs):
        settings.append(kwargs)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", record_savefig)
    assert _plot(nn_input, plot_family) is None
    pdf = output / f"cell_type_composition_along_NT_score_{plot_family}.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert settings[0]["transparent"] is True
    if plot_family != "violin":
        assert settings[0]["bbox_inches"] == "tight"


def _with_stored_data(data):
    names = {name: f"Stored_{name}" for name in ("A", "B", "C")}
    metadata = data.ana.meta_data_df.copy(deep=True)
    if metadata.index.name == "Spot_ID":
        metadata = metadata.drop(columns="Cell_Type")
    else:
        metadata["Cell_Type"] = ["Stored_A", "Stored_B", "Stored_C", "Stored_A", "Stored_C", "Stored_B"]
    composition = data.expected.rename(columns=names).assign(Sample=metadata["Sample"])
    scores = data.scores.copy(deep=True)
    scores["Niche_NTScore"] = [0.95, 0.85, 0.75, 0.65, 0.35, 0.15]
    codes = pd.DataFrame({"Cell_Type": list(names.values())})
    coding = pd.DataFrame(
        [[1, 2, 0], [3, 0, 1], [0, 2, 2], [2, 1, 0], [0, 2, 3], [4, 0, 1]],
        index=metadata.index, columns=list(names.values()),
    )
    return SimpleNamespace(
        options=deepcopy(data.ana.options), meta_data_df=metadata,
        rel_params=deepcopy(data.ana.rel_params), NT_score=scores,
        raw_cell_type_composition=composition, cell_type_codes=codes, cell_type_coding_df=coding,
    )


@pytest.mark.parametrize("mode", ["raw", "zscore"])
def test_nn_only_heatmap_matches_explicit_composition_and_counts(nn_input, mode):
    result = cell_type.plot_heatmap_cell_type_composition_along_NT_score_from_scratch(
        nn_input.ana, nn_input.scores.iloc[::-1], nn_input.annotations.iloc[::-1],
        cell_type_order=["C", "A"], heatmap_values=mode, grid_size=40,
    )
    expected = cell_type.plot_heatmap_cell_type_composition_along_NT_score(
        nn_input.expected, nn_input.scores,
        pd.DataFrame({"count": [2, 2, 2]}, index=["A", "B", "C"]),
        cell_type_order=["C", "A"], heatmap_values=mode, grid_size=40,
    )
    assert len(result[1]) == 4
    np.testing.assert_allclose(result[1][1].collections[0].get_array(), expected[1][1].collections[0].get_array())
    np.testing.assert_allclose([patch.get_width() for patch in result[1][2].patches], [2, 2])
    assert all("Coordinates" not in sample for sample in nn_input.ana.rel_params["Data"])


def test_scratch_heatmap_custom_columns_and_wide_annotation_counts(nn_input, monkeypatch):
    coding = pd.DataFrame(
        [[1, 2], [3, 1], [0, 4], [1, 2], [2, 1], [4, 0]],
        index=nn_input.scores.index, columns=["X", "Y"],
    )
    scores = nn_input.scores.rename(columns={"Niche_NTScore": "custom_score"})
    captured = {}

    def record_base(**kwargs):
        captured.update(kwargs)
        return "plot result"

    monkeypatch.setattr(cell_type, "plot_heatmap_cell_type_composition_along_NT_score", record_base)
    assert cell_type.plot_heatmap_cell_type_composition_along_NT_score_from_scratch(
        nn_input.ana, scores, coding, ["Y", "X"], "custom_score", None,
        heatmap_values="zscore", cmap="magma", vmin=-2, vmax=2, cbar_name="Dynamics",
        renormalize_shown=True, palette=["red", "blue"], figsize=(12, 6), show_grid=True,
        grid_size=35, bw_method=.4, eps=1e-10, category_name="Types", value_name="NT",
        count_name="Custom counts", top_density_name="Custom total", top_color="blue",
    ) == "plot result"
    pd.testing.assert_frame_equal(captured["NT_score_df"], scores)
    assert captured["cell_types_counts_df"]["count"].to_dict() == coding.sum().to_dict()
    assert captured["cell_type_order"] == ["Y", "X"]
    assert captured["value_col"] == "custom_score"
    assert captured["heatmap_values"] == "zscore"
    assert captured["renormalize_shown"] is True
    assert captured["cmap"] == "magma"
    assert (captured["vmin"], captured["vmax"], captured["cbar_name"]) == (-2, 2, "Dynamics")
    assert (captured["category_name"], captured["value_name"]) == ("Types", "NT")
    assert (captured["count_name"], captured["top_density_name"]) == ("Custom counts", "Custom total")
    assert captured["palette"] == ["red", "blue"]
    assert captured["figsize"] == (12, 6) and captured["show_grid"] is True
    assert captured["grid_size"] == 35 and captured["bw_method"] == .4
    assert captured["eps"] == 1e-10 and captured["top_color"] == "blue"


@pytest.mark.parametrize("plot_family", ["violin", "kde", "hist", "heatmap"])
@pytest.mark.parametrize("supplied_scores", [False, True])
@pytest.mark.parametrize("supplied_annotations", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("spot", [False, True])
def test_independent_fallbacks_align_filter_reverse_and_count(
    nn_input, plot_family, supplied_scores, supplied_annotations, reverse, spot, monkeypatch, capsys,
):
    if spot:
        _as_spot_data(nn_input)
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.options.reverse = reverse
    nn_input.scores["Niche_NTScore"] = [0.1, np.nan, 0.3, np.inf, 0.8, 0.9]
    nn_input.ana.NT_score["Niche_NTScore"] = [0.95, 0.85, np.nan, 0.65, 0.35, np.inf]
    source_scores = (nn_input.scores if supplied_scores else nn_input.ana.NT_score).copy(deep=True)
    finite_ids = source_scores.index[np.isfinite(source_scores["Niche_NTScore"])]
    original_metadata = nn_input.ana.meta_data_df.copy(deep=True)
    original_composition = nn_input.ana.raw_cell_type_composition.copy(deep=True)
    original_annotations = nn_input.annotations.copy(deep=True)
    original_stored_scores = nn_input.ana.NT_score.copy(deep=True)
    if supplied_scores:
        nn_input.scores = nn_input.scores.iloc[::-1]
    else:
        nn_input.scores = None
    if supplied_annotations:
        nn_input.annotations = nn_input.annotations.iloc[::-1]
    else:
        nn_input.annotations = None
    name = f"plot_{plot_family}_cell_type_composition_along_NT_score"
    base_plot = getattr(cell_type, name)
    captured = {}

    def record_inputs(ct_composition_df, NT_score_df, **kwargs):
        captured["composition"] = ct_composition_df.copy(deep=True)
        captured["scores"] = NT_score_df.copy(deep=True)
        captured["counts"] = kwargs.get("cell_types_counts_df")
        return base_plot(ct_composition_df, NT_score_df, **kwargs)

    monkeypatch.setattr(cell_type, name, record_inputs)
    capsys.readouterr()
    result = _plot(nn_input, plot_family)
    assert result is not None
    expected_composition = nn_input.expected if supplied_annotations else original_composition.drop(columns="Sample")
    pd.testing.assert_frame_equal(captured["composition"], expected_composition.loc[finite_ids])
    expected_scores = source_scores.loc[finite_ids]
    if reverse:
        expected_scores = 1 - expected_scores
    pd.testing.assert_frame_equal(captured["scores"], expected_scores)
    messages = capsys.readouterr().err
    assert messages.count("Using cell type composition from AnaData") == int(not supplied_annotations)
    if plot_family in {"violin", "heatmap"}:
        if supplied_annotations:
            expected_counts = original_annotations.loc[finite_ids, "Cell_Type"].value_counts().to_dict()
        elif spot:
            expected_counts = nn_input.ana.cell_type_coding_df.loc[finite_ids].sum(axis=0).to_dict()
        else:
            expected_counts = original_metadata.loc[finite_ids, "Cell_Type"].value_counts().to_dict()
        assert captured["counts"]["count"].to_dict() == {
            name: expected_counts.get(name, 0) for name in expected_composition.columns
        }
    else:
        assert captured["counts"] is None
    pd.testing.assert_frame_equal(nn_input.ana.meta_data_df, original_metadata)
    pd.testing.assert_frame_equal(nn_input.ana.raw_cell_type_composition, original_composition)
    pd.testing.assert_frame_equal(nn_input.ana.NT_score, original_stored_scores)


@pytest.mark.parametrize("plot_family", ["violin", "kde", "hist", "heatmap"])
@pytest.mark.parametrize("spot", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_both_omitted_match_anadata_wrapper_rendering(nn_input, plot_family, spot, reverse, capsys):
    if spot:
        _as_spot_data(nn_input)
    ana = _with_stored_data(nn_input)
    ana.options.reverse = reverse
    ana.rel_params = None  # Stored composition needs no niche-weight paths.
    controls = {"bins": 3} if plot_family == "hist" else {"grid_size": 40}
    controls.update(cell_type_order=["Stored_C", "Stored_A"], palette=["#268286", "#9d5044"])
    scratch_plot = getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_scratch")
    anadata_plot = getattr(cell_type, f"plot_{plot_family}_cell_type_composition_along_NT_score_from_anadata")
    fig_scratch, _ = scratch_plot(ana, **controls)
    assert "Using cell type composition from AnaData" in capsys.readouterr().err
    fig_anadata, _ = anadata_plot(ana, **controls)
    fig_scratch.canvas.draw()
    fig_anadata.canvas.draw()
    np.testing.assert_array_equal(np.asarray(fig_scratch.canvas.buffer_rgba()), np.asarray(fig_anadata.canvas.buffer_rgba()))


def test_supplied_scores_with_stored_composition_do_not_load_stored_scores(nn_input, plot_family, capsys):
    class CompositionOnlyData(SimpleNamespace):
        @property
        def NT_score(self):
            pytest.fail("Supplied scores must override stored scores even with stored composition.")

    stored = _with_stored_data(nn_input)
    attributes = vars(stored).copy()
    del attributes["NT_score"]
    nn_input.ana = CompositionOnlyData(**attributes)
    nn_input.ana.rel_params = None
    nn_input.annotations = None
    nn_input.scores = nn_input.scores.rename(columns={"Niche_NTScore": "External_score"})
    result = _plot(nn_input, plot_family, value_col="External_score", annotation_col="ignored_column")
    assert set(_labels(result, plot_family)) == {"Stored_A", "Stored_B", "Stored_C"}
    assert "Using cell type composition from AnaData" in capsys.readouterr().err


def test_stored_scores_with_custom_annotations_do_not_load_stored_composition(nn_input, plot_family, capsys):
    class ScoredNNOnlyData(NNOnlyAnaData):
        @property
        def NT_score(self):
            return self._external_scores

    ana = ScoredNNOnlyData(nn_input.ana.options)
    ana._external_scores = nn_input.scores.copy(deep=True)
    nn_input.ana = ana
    nn_input.scores = None
    capsys.readouterr()
    result = _plot(nn_input, plot_family)
    assert set(_labels(result, plot_family)) == {"A", "B", "C"}
    assert "Using cell type composition from AnaData" not in capsys.readouterr().err


@pytest.mark.parametrize("custom_annotations", [False, True])
def test_missing_fallback_scores_warn_and_skip(nn_input, plot_family, custom_annotations, capsys):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.NT_score = None
    nn_input.scores = None
    if not custom_annotations:
        nn_input.annotations = None
    assert _plot(nn_input, plot_family) is None
    assert "No NT score data found" in capsys.readouterr().err


@pytest.mark.parametrize("custom_annotations", [False, True])
def test_missing_fallback_score_column_warns_and_skips(nn_input, plot_family, custom_annotations, capsys):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.NT_score = nn_input.ana.NT_score.rename(columns={"Niche_NTScore": "other"})
    nn_input.scores = None
    if not custom_annotations:
        nn_input.annotations = None
    assert _plot(nn_input, plot_family) is None
    assert "No `Niche_NTScore` column found" in capsys.readouterr().err


def test_missing_fallback_composition_warns_and_skips(nn_input, plot_family, capsys):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.raw_cell_type_composition = None
    nn_input.annotations = None
    assert _plot(nn_input, plot_family) is None
    messages = capsys.readouterr().err
    assert "Using cell type composition from AnaData" in messages
    assert "No raw cell type composition data found" in messages


def test_stored_composition_only_violin_requires_count_data(nn_input, plot_family, capsys):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.meta_data_df = nn_input.ana.meta_data_df.drop(columns="Cell_Type")
    nn_input.annotations = None
    result = _plot(nn_input, plot_family)
    if plot_family == "violin":
        assert result is None
        assert "No `Cell_Type` column found in metadata" in capsys.readouterr().err
    else:
        assert result is not None


def test_fallback_plots_still_save_transparent_pdfs(nn_input, plot_family, tmp_path, monkeypatch):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.ana.options.output = tmp_path
    nn_input.scores = None
    nn_input.annotations = None
    savefig = mpl.figure.Figure.savefig
    settings = []

    def record_savefig(fig, *args, **kwargs):
        settings.append(kwargs)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", record_savefig)
    assert _plot(nn_input, plot_family) is None
    path = tmp_path / f"cell_type_composition_along_NT_score_{plot_family}.pdf"
    assert path.read_bytes().startswith(b"%PDF-")
    assert settings[0]["transparent"] is True


def test_fallback_score_name_cannot_collide_with_stored_cell_type(nn_input, plot_family):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.annotations = None
    nn_input.scores = nn_input.scores.rename(columns={"Niche_NTScore": "Stored_A"})
    with pytest.raises(ValueError, match="Cell type names cannot use the score column name"):
        _plot(nn_input, plot_family, value_col="Stored_A")


def test_invalid_supplied_scores_are_rejected_with_omitted_annotations(nn_input, plot_family):
    nn_input.ana = _with_stored_data(nn_input)
    nn_input.scores = "not_a_dataframe"
    nn_input.annotations = None
    with pytest.raises(ValueError, match="must be a DataFrame or None"):
        _plot(nn_input, plot_family)
