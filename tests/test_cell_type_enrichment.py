"""Merged enrichment calculations, sample backgrounds and custom anchor inputs."""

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
# seaborn's own contrast helper, used here to check our copy of its rule still agrees with it.
relative_luminance = pytest.importorskip("seaborn.utils").relative_luminance

from ONTraC.analysis import cell_type


BASE = cell_type.plot_cell_type_enrichment_in_niche_clusters
ANADATA = cell_type.plot_cell_type_enrichment_in_niche_clusters_from_anadata
SAMPLES = cell_type.plot_cell_type_enrichment_in_niche_clusters_by_sample_from_anadata
SCRATCH = cell_type.plot_cell_type_enrichment_in_niche_clusters_from_scratch


@pytest.fixture(autouse=True)
def close_figures():
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        yield
    plt.close("all")


@pytest.fixture
def distribution():
    return pd.DataFrame(
        [[4, 2, 2, 2], [1, 1, 6, 2], [2, 4, 2, 2]],
        index=["NicheCluster_0", "NicheCluster_1", "NicheCluster_2"], columns=["A", "B", "C", "D"],
    )


@pytest.fixture
def ana():
    index = pd.Index([f"c{i}" for i in range(8)], name="Cell_ID")
    return SimpleNamespace(
        meta_data_df=pd.DataFrame(
            {"Cell_Type": ["A", "A", "B", "B", "C", "C", "D", "D"],
             "Sample": ["S1"] * 4 + ["S2"] * 4}, index=index,
        ),
        cell_type_codes=pd.DataFrame({"Cell_Type": ["A", "B", "C", "D"]}),
        cell_level_niche_cluster_assign=pd.DataFrame(
            [[.8, .2], [.6, .4], [.2, .8], [.1, .9], [.5, .5], [.4, .6], [.9, .1], [.3, .7]],
            index=index, columns=["NicheCluster_0", "NicheCluster_1"],
        ),
        niche_cluster_score=None,
        options=SimpleNamespace(reverse=False, output=None),
    )


def _values(result):
    return result[1][0].collections[0].get_array().reshape(
        len(result[1][0].get_yticklabels()), len(result[1][0].get_xticklabels()),
    )


def _columns(result):
    return [tick.get_text() for tick in result[1][0].get_xticklabels()]


@pytest.mark.parametrize("order, warned_empty", [
    (None, ["Empty_1", "Empty_2"]),
    (["Shown"], []),
    (["Shown", "Empty_1"], ["Empty_1"]),
    ([], []),
])
def test_empty_cluster_warning_respects_requested_clusters(order, warned_empty, capsys):
    distribution = pd.DataFrame(
        [[9, 1], [0, 0], [1, 19], [0, 0]],
        index=["Shown", "Empty_1", "Hidden", "Empty_2"], columns=["A", "B"],
    )
    cell_type._cal_cell_type_enrichment(distribution, niche_cluster_order=order)
    empty_warnings = [line for line in capsys.readouterr().err.splitlines() if "Empty niche cluster(s)" in line]
    assert len(empty_warnings) == bool(warned_empty)
    if warned_empty:
        assert f"detected: {warned_empty}. They are dropped." in empty_warnings[0]


@pytest.mark.parametrize("custom_background", [False, True])
def test_hidden_empty_clusters_preserve_enrichment_background_and_fractions(custom_background, capsys):
    distribution = pd.DataFrame(
        [[9, 1], [0, 0], [1, 19]],
        index=["Shown", "Empty", "Hidden"], columns=["A", "B"],
    )
    original = distribution.copy(deep=True)
    background = distribution.mul([2, 3], axis=1) if custom_background else None
    actual, fractions = cell_type._cal_cell_type_enrichment(
        distribution, background, niche_cluster_order=["Shown"],
    )
    assert capsys.readouterr().err == ""
    bg = distribution if background is None else background
    expected = np.log2(distribution.loc[["Shown"]].div(10).div(bg.sum() / bg.to_numpy().sum(), axis=1))
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_series_equal(fractions, distribution.sum(axis=1) / 30)
    pd.testing.assert_frame_equal(distribution, original)


@pytest.mark.parametrize("wrapper", [ANADATA, SCRATCH, SAMPLES])
def test_enrichment_wrappers_ignore_unselected_empty_clusters(ana, wrapper, capsys):
    ana.cell_level_niche_cluster_assign["Unselected_empty"] = 0.0
    result = wrapper(ana, niche_cluster_order=["NicheCluster_1", "NicheCluster_0"])
    assert result is not None
    assert "Empty niche cluster(s)" not in capsys.readouterr().err


@pytest.mark.parametrize("custom_background", [False, True])
def test_merge_sums_abundances_before_ratios_preserving_hidden_denominators(distribution, custom_background):
    background = distribution.mul([2, 1, 3, 4], axis=1) if custom_background else None
    mapping = {"AB": ["A", "B"], "C_group": ["C"]}
    original = distribution.copy(deep=True)
    merged, merged_bg, shown = cell_type._merge_cell_type_enrichment_plot_data(
        distribution, background, mapping, ["AB"],
    )
    assert shown == ["AB"]
    assert merged.columns.tolist() == ["AB", "C_group", "D"]
    np.testing.assert_allclose(merged.sum(axis=1), distribution.sum(axis=1))
    if background is not None:
        np.testing.assert_allclose(merged_bg.sum(axis=1), background.sum(axis=1))
    enrichment, fractions = cell_type._cal_cell_type_enrichment(merged, merged_bg, shown)
    bg = distribution if background is None else background
    expected = np.log2(
        distribution[["A", "B"]].sum(axis=1) / distribution.sum(axis=1)
        / (bg[["A", "B"]].to_numpy().sum() / bg.to_numpy().sum())
    )
    np.testing.assert_allclose(enrichment["AB"], expected)
    np.testing.assert_allclose(fractions, distribution.sum(axis=1) / distribution.to_numpy().sum())
    result = BASE(distribution, background, ["AB"], cell_type_merge_dict=mapping)
    assert _columns(result) == ["AB"]
    np.testing.assert_allclose(_values(result)[:, 0], expected)
    pd.testing.assert_frame_equal(distribution, original)


def test_unknown_members_repeats_and_consumed_name_reuse(distribution, capsys):
    mapping = {"A": ["A", "B", "A", "unknown"], "Empty": ["missing"]}
    original = deepcopy(mapping)
    merged, _, shown = cell_type._merge_cell_type_enrichment_plot_data(distribution, None, mapping, None)
    assert shown == ["A"]
    np.testing.assert_allclose(merged["A"], distribution["A"] + distribution["B"])
    assert "unknown" in capsys.readouterr().err
    assert mapping == original


@pytest.mark.parametrize("mapping", [
    [], {"X": "A"}, {"X": [1]}, {1: ["A"]}, {"": ["A"]}, {" ": ["A"]},
    {"Niche_NTScore": ["A"]}, {"others": ["A"]},
    {"X": ["A", "B"], "Y": ["B"]}, {"C": ["A", "B"]},
])
def test_invalid_mapping_raises(distribution, mapping):
    with pytest.raises(ValueError):
        BASE(distribution, cell_type_merge_dict=mapping)


@pytest.mark.parametrize("mapping", [{}, {"Empty": []}, {"Empty": ["unknown"]}])
def test_unusable_mapping_warns_and_skips(distribution, mapping, capsys):
    assert BASE(distribution, cell_type_merge_dict=mapping) is None
    assert "No usable cell type merge groups" in capsys.readouterr().err


def test_unmapped_types_cannot_be_displayed_and_incomplete_background_is_rejected(distribution, capsys):
    assert BASE(distribution, cell_type_order=["D"], cell_type_merge_dict={"AB": ["A", "B"]}) is None
    assert "Unknown merged cell type" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Background distribution is missing"):
        BASE(distribution, distribution.drop(columns="B"), cell_type_merge_dict={"AB": ["A", "B"]})


def test_none_preserves_base_rendering_and_order(distribution):
    first, _ = BASE(distribution, cell_type_order=["D", "A"])
    second, _ = BASE(distribution, cell_type_order=["D", "A"], cell_type_merge_dict=None)
    first.canvas.draw()
    second.canvas.draw()
    np.testing.assert_array_equal(np.asarray(first.canvas.buffer_rgba()), np.asarray(second.canvas.buffer_rgba()))


@pytest.mark.parametrize("n_groups", [1, 2])
def test_narrow_merged_figures_fit_header_ticks_and_colorbar(distribution, n_groups):
    mapping = {"A long merged annotation": ["A", "B"]}
    if n_groups == 2:
        mapping["Another annotation"] = ["C"]
    fig, axes = BASE(distribution, cell_type_merge_dict=mapping)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert bounds.x0 >= -.001 and bounds.y0 >= -.001
    assert bounds.x1 <= width + .001 and bounds.y1 <= height + .001
    colorbar_label = axes[1].xaxis.label.get_window_extent(renderer)
    assert colorbar_label.x0 >= 0 and colorbar_label.x1 <= fig.bbox.width
    heatmap = axes[0].get_window_extent()
    np.testing.assert_allclose(heatmap.width / n_groups, heatmap.height / 3)
    tick_bounds = sorted((tick.get_window_extent() for tick in axes[1].get_xticklabels()), key=lambda box: box.x0)
    assert all(first.x1 <= second.x0 for first, second in zip(tick_bounds, tick_bounds[1:]))


def test_aggregation_retains_cluster_names_and_aligns_soft_assignments(ana):
    ana.cell_level_niche_cluster_assign = ana.cell_level_niche_cluster_assign.iloc[::-1]
    original = ana.meta_data_df.copy(deep=True)
    result = cell_type._cal_cell_type_dis_in_niche_clusters(ana)
    coding = pd.get_dummies(ana.meta_data_df["Cell_Type"], dtype=float)
    expected = ana.cell_level_niche_cluster_assign.reindex(coding.index).T @ coding
    pd.testing.assert_frame_equal(result, expected)
    assert result.index.tolist() == ["NicheCluster_0", "NicheCluster_1"]
    plot = ANADATA(ana, cell_type_merge_dict={"AB": ["A", "B"], "CD": ["C", "D"]})
    assert _columns(plot) == ["AB", "CD"]
    assert plot[1][0].get_yticklabels()[0].get_text().startswith("NC0")
    pd.testing.assert_frame_equal(ana.meta_data_df, original)


def test_spot_distribution_uses_raw_coding_not_dominant_label(ana):
    ana.meta_data_df.index = ana.meta_data_df.index.rename("Spot_ID")
    coding = pd.DataFrame(
        np.arange(1, 33).reshape(8, 4), index=ana.meta_data_df.index, columns=["A", "B", "C", "D"],
    )
    ana.cell_type_coding_df = coding.iloc[::-1]
    expected = ana.cell_level_niche_cluster_assign.T @ coding
    actual = cell_type._cal_cell_type_dis_in_niche_clusters(ana)
    pd.testing.assert_frame_equal(actual, expected)
    assert ANADATA(ana, cell_type_merge_dict={"AB": ["A", "B"]}) is not None


@pytest.mark.parametrize("dataset_background", [False, True])
def test_sample_merges_use_correct_background_and_zero_groups(ana, dataset_background):
    results = SAMPLES(
        ana, dataset_background, cell_type_merge_dict={"AB": ["A", "B"], "CD": ["C", "D"]},
        annotate_threshold=0, show_cluster_size=False,
    )
    assert len(results) == 2
    for i, result in enumerate(results):
        assert _columns(result) == (["AB", "CD"] if dataset_background else [["AB"], ["CD"]][i])
        if dataset_background:
            ax = result[1][0]
            assert any(text.get_text() == "-inf" for text in ax.texts)
            missing_column = 1 if i == 0 else 0
            assert (_values(result)[:, missing_column] == ax.collections[0].norm.vmin).all()
        else:
            np.testing.assert_allclose(_values(result), 0, atol=1e-14)


class MetadataOnlyData:
    def __init__(self, metadata):
        self.meta_data_df = metadata
        self.options = SimpleNamespace(output=None)

    def __getattr__(self, name):
        pytest.fail(f"Custom enrichment unexpectedly read AnaData.{name}.")


def test_scratch_custom_inputs_need_only_metadata_and_align_partial_ids(ana):
    metadata = ana.meta_data_df.drop(columns=["Cell_Type", "Sample"]).iloc[::-1]
    custom = MetadataOnlyData(metadata)
    annotations = ana.meta_data_df[["Cell_Type"]].rename(columns={"Cell_Type": "custom_label"}).iloc[[0, 1, 4, 6]]
    annotations = pd.concat([annotations.iloc[::-1], pd.DataFrame({"custom_label": [None]}, index=["extra"])])
    assignments = ana.cell_level_niche_cluster_assign.iloc[::-1]
    assignments = pd.concat([assignments, pd.DataFrame([[-1, np.nan]], index=["extra"], columns=assignments.columns)])
    prepared = cell_type._prepare_cell_type_enrichment_from_scratch(custom, annotations, assignments, "custom_label")
    ids = metadata.index[metadata.index.isin(annotations.index)]
    coding = pd.get_dummies(annotations.loc[ids, "custom_label"], dtype=float)
    expected = assignments.loc[ids].T @ coding
    pd.testing.assert_frame_equal(prepared, expected)
    result = SCRATCH(custom, annotations, assignments, "custom_label", ["AC"], cell_type_merge_dict={"AC": ["A", "C"]})
    assert _columns(result) == ["AC"]


def test_scratch_wide_counts_are_not_row_normalized(ana):
    coding = pd.DataFrame(np.arange(1, 25).reshape(8, 3), index=ana.meta_data_df.index, columns=["X", "Y", "Z"])
    custom = MetadataOnlyData(ana.meta_data_df)
    actual = cell_type._prepare_cell_type_enrichment_from_scratch(custom, coding, ana.cell_level_niche_cluster_assign, None)
    expected = ana.cell_level_niche_cluster_assign.T @ coding
    pd.testing.assert_frame_equal(actual, expected.astype(float))
    result = SCRATCH(custom, coding, ana.cell_level_niche_cluster_assign, None, cell_type_merge_dict={"XY": ["X", "Y"]})
    assert _columns(result) == ["XY"]


@pytest.mark.parametrize("supplied_annotations", [False, True])
@pytest.mark.parametrize("supplied_assignments", [False, True])
def test_scratch_fallbacks_are_independent(ana, supplied_annotations, supplied_assignments, capsys):
    annotations = ana.meta_data_df[["Cell_Type"]].replace({"A": "Custom_A"}) if supplied_annotations else None
    assignments = ana.cell_level_niche_cluster_assign * 2 if supplied_assignments else None
    actual = cell_type._prepare_cell_type_enrichment_from_scratch(ana, annotations, assignments, "Cell_Type")
    coding_source = ana.meta_data_df[["Cell_Type"]] if annotations is None else annotations
    coding = pd.get_dummies(coding_source["Cell_Type"], dtype=float)
    weights = ana.cell_level_niche_cluster_assign if assignments is None else assignments
    pd.testing.assert_frame_equal(actual, weights.T @ coding)
    assert ("Using cell type annotations from AnaData" in capsys.readouterr().err) == (not supplied_annotations)


@pytest.mark.parametrize("invalid", ["nan", "negative", "infinite", "complex", "nonnumeric", "duplicate_ids", "duplicate_columns"])
def test_scratch_invalid_memberships_raise(ana, invalid):
    assignments = ana.cell_level_niche_cluster_assign.copy()
    if invalid == "duplicate_ids":
        assignments.index = ["c0"] * len(assignments)
    elif invalid == "duplicate_columns":
        assignments.columns = ["same", "same"]
    elif invalid == "complex":
        assignments = assignments.astype(complex)
        assignments.iloc[0, 0] = 1j
    elif invalid == "nonnumeric":
        assignments = assignments.astype(object)
        assignments.iloc[0, 0] = "bad"
    else:
        assignments.iloc[0, 0] = {"nan": np.nan, "negative": -1, "infinite": np.inf}[invalid]
    with pytest.raises(ValueError):
        SCRATCH(ana, ana.meta_data_df[["Cell_Type"]], assignments)


def test_unassigned_rows_skip_and_missing_inputs_warn(ana, capsys):
    assignments = ana.cell_level_niche_cluster_assign.copy()
    assignments.loc["c0"] = np.nan
    assignments.loc["c1"] = 0
    actual = cell_type._prepare_cell_type_enrichment_from_scratch(ana, ana.meta_data_df[["Cell_Type"]], assignments, "Cell_Type")
    coding = pd.get_dummies(ana.meta_data_df.loc["c2":, "Cell_Type"], dtype=float)
    expected = assignments.loc[coding.index].T @ coding
    np.testing.assert_allclose(actual[coding.columns], expected)
    ana.cell_level_niche_cluster_assign = None
    assert SCRATCH(ana, ana.meta_data_df[["Cell_Type"]]) is None
    assert "No niche cluster assign data found" in capsys.readouterr().err


def test_scratch_no_overlap_warns_and_invalid_annotations_raise(ana, capsys):
    annotations = pd.DataFrame({"Cell_Type": ["X"]}, index=["extra"])
    assert SCRATCH(ana, annotations) is None
    assert "No common observations" in capsys.readouterr().err
    annotations = ana.meta_data_df[["Cell_Type"]].copy()
    annotations.iloc[0, 0] = None
    with pytest.raises(ValueError, match="Cell type labels"):
        SCRATCH(ana, annotations)
    annotations = ana.meta_data_df[["Cell_Type"]].copy()
    annotations.index = ["duplicate"] * len(annotations)
    with pytest.raises(ValueError, match="unique"):
        SCRATCH(ana, annotations)


@pytest.mark.parametrize("wrapper", [ANADATA, SCRATCH])
def test_saved_merged_output_and_transparency(ana, wrapper, tmp_path, monkeypatch):
    ana.options.output = tmp_path
    settings = []
    savefig = mpl.figure.Figure.savefig

    def record(fig, *args, **kwargs):
        settings.append(kwargs)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(mpl.figure.Figure, "savefig", record)
    assert wrapper(ana, cell_type_merge_dict={"AB": ["A", "B"]}) is None
    assert (tmp_path / "cell_type_enrichment_in_niche_clusters.pdf").read_bytes().startswith(b"%PDF-")
    assert settings[0]["transparent"] is True
    assert plt.get_fignums() == []


def test_sample_save_names_remain_unchanged(ana, tmp_path):
    ana.options.output = tmp_path
    assert SAMPLES(ana, cell_type_merge_dict={"AB": ["A", "B"], "CD": ["C", "D"]}) is None
    for sample in ["S1", "S2"]:
        assert (tmp_path / f"cell_type_enrichment_in_niche_clusters_{sample}.pdf").read_bytes().startswith(b"%PDF-")
    assert plt.get_fignums() == []


def test_existing_niche_cluster_plot_pipeline_accepts_preserved_cluster_names(ana, tmp_path):
    ana.options.output = tmp_path
    assert cell_type.plot_cell_type_with_niche_cluster(ana) is None
    for filename in ["cell_type_loading_in_niche_clusters.pdf", "cell_type_composition_in_niche_clusters.pdf",
                     "cell_type_dis_across_niche_cluster.pdf", "cell_type_enrichment_in_niche_clusters.pdf"]:
        assert (tmp_path / filename).read_bytes().startswith(b"%PDF-")


def test_missing_stored_inputs_warn_and_skip(ana, capsys):
    ana.cell_type_codes = None
    assert ANADATA(ana) is None
    assert "No cell type codes" in capsys.readouterr().err
    ana.meta_data_df = ana.meta_data_df.drop(columns="Sample")
    assert SAMPLES(ana) is None
    assert "No `Sample` column" in capsys.readouterr().err


def test_external_membership_rows_and_columns_can_use_custom_names(ana):
    weights = ana.cell_level_niche_cluster_assign.rename(columns={"NicheCluster_0": "First", "NicheCluster_1": "Second"})
    result = SCRATCH(
        MetadataOnlyData(ana.meta_data_df), ana.meta_data_df[["Cell_Type"]], weights,
        niche_cluster_order=["Second", "First"], show_cluster_size=False,
    )
    assert [tick.get_text() for tick in result[1][0].get_yticklabels()] == ["Second", "First"]


def test_api_parameter_order_and_complete_parameter_docstrings():
    for plot in [BASE, ANADATA, SAMPLES, SCRATCH]:
        parameters = inspect.signature(plot).parameters
        names = list(parameters)
        assert names[names.index("cell_type_order") + 1] == "cell_type_merge_dict"
        assert parameters["cell_type_merge_dict"].default is None
        for parameter in list(parameters.values())[names.index("cell_type_merge_dict"):]:
            assert parameter.kind == inspect.Parameter.KEYWORD_ONLY
        docstring = inspect.getdoc(plot)
        for name in names:
            assert f"\n{name} :" in docstring
    assert "output_file_path" not in inspect.signature(SCRATCH).parameters
    assert "NTScore_df" not in inspect.signature(SCRATCH).parameters


def test_scratch_forwards_all_artist_controls_and_background(ana, distribution, monkeypatch):
    captured = {}

    def record(**kwargs):
        captured.update(kwargs)
        return "result"

    monkeypatch.setattr(cell_type, "plot_cell_type_enrichment_in_niche_clusters", record)
    controls = dict(
        cell_type_merge_dict={"AB": ["A", "B"]}, background_dis_df=distribution,
        niche_cluster_order=["NicheCluster_1"], niche_cluster_names={"NicheCluster_1": "Late"},
        annotate_threshold=.5, center=.2, vmin=-2, vmax=3, cmap="coolwarm", title="Title",
        subtitle="Subtitle", cbar_name="Scale", background_name="Reference", show_cluster_size=False,
        title_fontsize=12, subtitle_fontsize=10, annot_fontsize=8, cell_size=.4, linewidths=.5, figsize=(8, 6),
    )
    assert SCRATCH(ana, cell_type_order=["AB"], **controls) == "result"
    for name, value in controls.items():
        assert captured[name] is value or captured[name] == value
    assert captured["output_file_path"] is None
    assert captured["cell_type_order"] == ["AB"]


@pytest.mark.parametrize("annotate_threshold", [0, 1.0, 99])
def test_only_shown_cells_are_annotated_matching_seaborn_colors(annotate_threshold):
    """Drawing just the labelled cells must keep seaborn's text, placement and contrast colors."""
    distribution = pd.DataFrame(
        [[10., 0., 5., 1.], [0., 8., 0., 2.], [3., 3., 3., 3.], [1., 1., 20., 1.]],
        index=[f"NicheCluster_{i}" for i in range(4)], columns=list("ABCD"),
    )
    fig, axes = BASE(distribution, annotate_threshold=annotate_threshold)
    labels = [text for text in axes[0].texts if not isinstance(text, mpl.text.Annotation)]
    drawn = {(round(text.get_position()[0], 6), round(text.get_position()[1], 6)):
             (text.get_text(), mpl.colors.to_hex(text.get_color())) for text in labels}
    assert "" not in {text for text, _ in drawn.values()}  # no Text for an unlabelled cell

    # Rebuild what seaborn would have produced for the same mesh, including its own color rule.
    mesh = axes[0].collections[0]
    mesh.update_scalarmappable()
    luminance = relative_luminance(mesh.get_facecolors())
    log2_fold_change, _ = cell_type._cal_cell_type_enrichment(cell_type_dis_df=distribution)
    values = log2_fold_change.to_numpy(dtype=float)
    expected = {}
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if abs(values[row, column]) < annotate_threshold:
                continue
            expected[(column + .5, row + .5)] = (
                cell_type._format_cell_type_enrichment_log2fc(values[row, column]),
                mpl.colors.to_hex(".15" if luminance[row * values.shape[1] + column] > .408 else "w"),
            )
    assert drawn == expected
    assert all(not text.get_in_layout() for text in labels)  # inside the heatmap, never measured
    plt.close(fig)


def test_annotated_figure_matches_a_full_seaborn_annotation_pixel_for_pixel():
    """The selective annotation must render exactly like passing every label to seaborn."""
    distribution = pd.DataFrame(
        [[6., 0., 2.], [0., 9., 1.], [2., 2., 2.]],
        index=[f"NicheCluster_{i}" for i in range(3)], columns=list("ABC"),
    )
    fig, axes = BASE(distribution, annotate_threshold=1.0)
    fig.canvas.draw()
    selective = np.asarray(fig.canvas.buffer_rgba()).copy()

    # Re-annotate the same axes the way seaborn does, for every cell, and compare the rasters.
    for text in [t for t in axes[0].texts if not isinstance(t, mpl.text.Annotation)]:
        text.remove()
    mesh = axes[0].collections[0]
    mesh.update_scalarmappable()
    luminance = relative_luminance(mesh.get_facecolors())
    log2_fold_change, _ = cell_type._cal_cell_type_enrichment(cell_type_dis_df=distribution)
    values = log2_fold_change.to_numpy(dtype=float)
    fontsize = 0.8 * cell_type.resolve_fontsize(fontsize=None, key="axes.titlesize")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            label = "" if abs(values[row, column]) < 1.0 else \
                cell_type._format_cell_type_enrichment_log2fc(values[row, column])
            axes[0].text(column + .5, row + .5, label, ha="center", va="center", fontsize=fontsize,
                         color=".15" if luminance[row * values.shape[1] + column] > .408 else "w")
    fig.canvas.draw()
    np.testing.assert_array_equal(selective, np.asarray(fig.canvas.buffer_rgba()))
    plt.close(fig)
