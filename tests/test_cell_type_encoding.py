"""Check label encoding through preprocessing and downstream aggregation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ONTraC.analysis.cell_type import _cal_cell_type_dis_in_niche_clusters
from ONTraC.analysis.utils import cal_niche_level_raw_cell_type_counts_from_anadata
from ONTraC.preprocessing.pp_control import cal_cell_type_coding


@pytest.mark.parametrize("last_label", ["A", None])
def test_coding_preserves_ids_categories_and_saved_values(tmp_path, last_label):
    metadata = pd.DataFrame(
        {
            "Cell_ID": ["cell3", "cell1", "cell2"],
            "Cell_Type": pd.Categorical(
                ["A", "B", last_label], categories=["B", "A", "unused"], ordered=True
            ),
        },
        index=[30, 10, 20],
    )
    expected = pd.DataFrame(
        [[0, 1, 0], [1, 0, 0], [0, int(last_label == "A"), 0]],
        index=pd.Index(metadata["Cell_ID"]),
        columns=["B", "A", "unused"],
        dtype=float,
    )

    result = cal_cell_type_coding({"meta_data": metadata}, tmp_path)

    pd.testing.assert_frame_equal(result["ct_coding"], expected)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "ct_coding.csv", index_col=0), expected)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "cell_type_code.csv"),
        pd.DataFrame({"Code": [0, 1, 2], "Cell_Type": ["B", "A", "unused"]}),
    )


@pytest.mark.parametrize("last_label", ["A", None])
def test_raw_niche_counts_preserve_sample_and_cell_order(tmp_path, last_label):
    metadata = pd.DataFrame(
        {
            "Sample": ["S2", "S1", "S2", "S1"],
            "Cell_Type": pd.Categorical(
                ["A", "B", "B", last_label], categories=["B", "A", "unused"]
            ),
        },
        index=pd.Index(["c3", "c1", "c4", "c2"], name="Cell_ID"),
    )
    for sample in ("S1", "S2"):
        np.savetxt(tmp_path / f"{sample}_NeighborIndicesMatrix.csv.gz", [[0, 1], [1, 0]], delimiter=",")
    ana = SimpleNamespace(
        meta_data_df=metadata,
        cell_type_codes=pd.DataFrame({"Cell_Type": ["B", "A", "unused"]}),
        options=SimpleNamespace(NN_dir=tmp_path),
    )
    expected = pd.DataFrame(
        [[1, 1, 0], [1, int(last_label == "A"), 0], [1, 1, 0], [1, int(last_label == "A"), 0]],
        index=metadata.index,
        columns=["B", "A", "unused"],
        dtype=float,
    )

    pd.testing.assert_frame_equal(cal_niche_level_raw_cell_type_counts_from_anadata(ana), expected)


@pytest.mark.parametrize("subset", [False, True])
def test_cluster_counts_preserve_weights_and_ignore_unknown_labels(subset):
    ids = pd.Index(["c3", "c1", "c5", "c2", "c4"], name="Cell_ID")
    assignments = pd.DataFrame(
        [[0.75, 0.25], [0.25, 0.75], [0.5, 0.5], [1, 0], [0, 1]],
        index=ids,
        columns=["NC2", "NC1"],
    )
    ana = SimpleNamespace(
        meta_data_df=pd.DataFrame({"Cell_Type": ["A", "B", "A", None, "unknown"]}, index=ids),
        cell_type_codes=pd.DataFrame({"Cell_Type": ["B", "A", "unused"]}),
        cell_level_niche_cluster_assign=assignments.iloc[::-1],
    )
    selected = pd.Index(["c4", "c5", "c1", "c2"]) if subset else None
    expected = pd.DataFrame(
        [[0.25, 0.5 if subset else 1.25, 0], [0.75, 0.5 if subset else 0.75, 0]],
        index=["NC2", "NC1"],
        columns=pd.Index(["B", "A", "unused"], name="Cell_Type"),
        dtype=float,
    )

    pd.testing.assert_frame_equal(_cal_cell_type_dis_in_niche_clusters(ana, selected), expected)
