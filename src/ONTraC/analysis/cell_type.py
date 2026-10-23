"""This module contains functions for cell type-based analysis."""

from .utils import (resolve_fontsize, saptial_figsize, select_and_order, text_height, text_width,
                    validate_cell_type_palette)
from .niche_cluster import cal_nc_order_from_anadata
from .data import AnaData
from ..log import info, warning
from ..niche_net._niche_net import calc_cell_type_composition
import seaborn as sns
import matplotlib.pyplot as plt
from copy import deepcopy
from matplotlib.gridspec import GridSpec
from pathlib import Path
from scipy.sparse import issparse, load_npz
from scipy.stats import gaussian_kde
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib as mpl
import numpy as np
import pandas as pd
import warnings

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Arial"

def plot_spatial_cell_type_distribution_dataset(
    data_df: pd.DataFrame,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot spatial cell type distribution.

    Parameters
    ----------
    data_df :
        pd.DataFrame, the data for visualization.
    output_file_path :
        Optional[Union[str, Path]], the output directory.
    kwargs :
        Additional keyword arguments passed to ``matplotlib.axes.Axes.scatter``.
        For example, use ``s`` to control marker area. Defaults to ``s=8``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    # data_df should have 'x', 'y', 'Cell_Type', and 'Sample' columns
    if "Cell_Type" not in data_df.columns:
        warning("No `Cell_Type` column found. Skip spatial cell type distribution visualization.")
        return None
    if "Sample" not in data_df.columns:
        warning("No `Sample` column found. Skip spatial cell type distribution visualization.")
        return None
    if "x" not in data_df.columns:
        warning("No `x` column found. Skip spatial cell type distribution visualization.")
        return None
    if "y" not in data_df.columns:
        warning("No `y` column found. Skip spatial cell type distribution visualization.")
        return None

    # Cell_Type column should be categorical
    data_df["Cell_Type"] = data_df["Cell_Type"].astype("category")

    # Check parameters for palette
    cell_types = data_df["Cell_Type"].cat.categories.tolist()
    palette = kwargs.get("palette", None)
    kwargs["palette"] = validate_cell_type_palette(cell_types=cell_types, palette=palette)
    kwargs.setdefault("s", 8)

    samples = data_df["Sample"].unique()
    N = len(samples)

    fig, axes = plt.subplots(1, N, figsize=(4 * N, 3))
    for i, sample in enumerate(samples):
        sample_df = data_df.loc[data_df["Sample"] == sample]
        ax: plt.Axes = axes[i] if N > 1 else axes  # type: ignore
        sns.scatterplot(data=sample_df, x="x", y="y", hue="Cell_Type", ax=ax, **kwargs)
        ax.set_xlabel("X coordinate")
        ax.set_ylabel("Y coordinate")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/spatial_cell_type_distribution.pdf", transparent=True)
        plt.close(fig)
        return None
    else:
        return fig, axes


def plot_spatial_cell_type_distribution_dataset_from_anadata(
    ana_data: AnaData,
    **kwargs,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot spatial cell type distribution.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    kwargs :
        Additional keyword arguments passed to ``matplotlib.axes.Axes.scatter``.
        For example, use ``s`` to control marker area. Defaults to ``s=8``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    if "Cell_Type" not in ana_data.meta_data_df.columns:
        warning("No cell type data found. Skip spatial cell type distribution visualization.")
        return None

    return plot_spatial_cell_type_distribution_dataset(
        data_df=ana_data.meta_data_df,
        output_file_path=ana_data.options.output,
        **kwargs,
    )


def plot_spatial_cell_type_distribution_sample(
    data_df: pd.DataFrame,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[List[Tuple[plt.Figure, plt.Axes]]]:
    """Plot spatial cell type distribution.

    Parameters
    ----------
    data_df :
        pd.DataFrame, the data for visualization.
    output_file_path :
        Optional[Union[str, Path]], the output directory.
    kwargs :
        Additional keyword arguments passed to ``matplotlib.axes.Axes.scatter``.
        For example, use ``s`` to control marker area. Defaults to ``s=8``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    # data_df should have 'x', 'y', 'Cell_Type', and 'Sample' columns
    if "Cell_Type" not in data_df.columns:
        warning("No `Cell_Type` column found. Skip spatial cell type distribution visualization.")
        return None
    if "Sample" not in data_df.columns:
        warning("No `Sample` column found. Skip spatial cell type distribution visualization.")
        return None
    if "x" not in data_df.columns:
        warning("No `x` column found. Skip spatial cell type distribution visualization.")
        return None
    if "y" not in data_df.columns:
        warning("No `y` column found. Skip spatial cell type distribution visualization.")
        return None

    # Cell_Type column should be categorical
    data_df["Cell_Type"] = data_df["Cell_Type"].astype("category")

    # Check parameters for palette
    cell_types = data_df["Cell_Type"].cat.categories.tolist()
    palette = kwargs.get("palette", None)
    kwargs["palette"] = validate_cell_type_palette(cell_types=cell_types, palette=palette)
    kwargs.setdefault("s", 8)

    samples = data_df["Sample"].unique()
    output = []

    for sample in samples:
        sample_df = data_df.loc[data_df["Sample"] == sample]
        fig, ax = plt.subplots(figsize=saptial_figsize(sample_df))
        sns.scatterplot(data=sample_df, x="x", y="y", hue="Cell_Type", ax=ax, **kwargs)
        ax.set_xlabel("X coordinate")
        ax.set_ylabel("Y coordinate")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        output.append((fig, ax))
        if output_file_path is not None:
            fig.savefig(f"{output_file_path}/spatial_cell_type_distribution_{sample}.pdf", transparent=True)
            plt.close(fig)
    return output


def plot_spatial_cell_type_distribution_sample_from_anadata(
    ana_data: AnaData,
    **kwargs,
) -> Optional[List[Tuple[plt.Figure, plt.Axes]]]:
    """Plot spatial cell type distribution.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    kwargs :
        Additional keyword arguments passed to ``matplotlib.axes.Axes.scatter``.
        For example, use ``s`` to control marker area. Defaults to ``s=8``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    if "Cell_Type" not in ana_data.meta_data_df.columns:
        warning("No cell type data found. Skip spatial cell type distribution visualization.")
        return None

    return plot_spatial_cell_type_distribution_sample(
        data_df=ana_data.meta_data_df,
        output_file_path=ana_data.options.output,
        **kwargs,
    )


def _count_weighted_kde(
    values: np.ndarray,
    x_grid: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bw_method: Any = None,
    fallback_sigma: Optional[float] = None,
) -> np.ndarray:
    """Estimate a count-weighted one-dimensional density on a fixed grid.

    Parameters
    ----------
    values :
        np.ndarray, NT-score values used as KDE observations.
    x_grid :
        np.ndarray, x coordinates where the density is evaluated.
    weights :
        Optional[np.ndarray], non-negative observation weights. If None, each
        value contributes weight 1.
    bw_method :
        Optional bandwidth method passed to ``scipy.stats.gaussian_kde``.
    fallback_sigma :
        Optional[float], Gaussian standard deviation used when KDE cannot be
        fit because the input has fewer than two distinct finite values.

    Returns
    -------
    np.ndarray
        Density evaluated at ``x_grid`` and scaled by total input weight.

    Process logic
    -------------
    Non-finite values, non-finite weights and non-positive weights are removed.
    For valid inputs with at least two distinct values, weighted
    ``gaussian_kde`` is used and multiplied by total weight so the density
    represents abundance rather than probability. Singleton or identical-value
    inputs use a Gaussian fallback centered on each valid value."""

    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.ones_like(values, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    valid_mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[valid_mask]
    weights = weights[valid_mask]
    total_weight = float(weights.sum())

    if len(values) == 0 or total_weight <= 0:
        return np.zeros_like(x_grid, dtype=float)

    if len(values) >= 2 and np.unique(values).size >= 2:
        kde = gaussian_kde(values, bw_method=bw_method, weights=weights)
        return kde(x_grid) * total_weight

    if fallback_sigma is None:
        fallback_sigma = (x_grid.max() - x_grid.min()) / 100
    fallback_sigma = max(fallback_sigma, 1e-8)

    density = np.zeros_like(x_grid, dtype=float)
    for value, weight in zip(values, weights):
        density += weight * np.exp(-0.5 * ((x_grid - value) / fallback_sigma) ** 2)
    return density / (fallback_sigma * np.sqrt(2 * np.pi))


def _resolve_cell_type_composition_order(
    cell_type_order: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
) -> Optional[List[str]]:
    """Resolve the display subset and order, warning about deprecated aliases.

    Parameters
    ----------
    cell_type_order :
        Optional[List[str]], cell types to display in the requested order.
    order :
        Optional[List[str]], deprecated alias with second-highest priority.
    show_categories :
        Optional[List[str]], deprecated alias with lowest priority.

    Returns
    -------
    Optional[List[str]]
        The highest-priority non-None list, including an explicitly empty list,
        or None to use the plot's default ordering of all valid cell types.

    Process logic
    -------------
    Emit a DeprecationWarning for every supplied deprecated alias, even if it
    is overridden. Resolve priority as ``cell_type_order``, then ``order``,
    then ``show_categories``. Lower-priority lists do not filter the result.
    Warnings point to the caller of the public plotting function.
    """

    for name, value in (("order", order), ("show_categories", show_categories)):
        if value is not None:
            warnings.warn(
                f"`{name}` is deprecated; use `cell_type_order` to select cell types "
                "and set their display order. Priority is `cell_type_order` > "
                "`order` > `show_categories`.",
                DeprecationWarning,
                stacklevel=3,
            )

    if cell_type_order is not None:
        return cell_type_order
    if order is not None:
        return order
    return show_categories


def _clean_cell_type_composition_nt_score_data(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    plot_name: str = "cell type composition plot",
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Clean composition values and align finite NT scores by observation ID.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, observation-by-cell-type composition table.
    NT_score_df :
        pd.DataFrame, NT scores indexed by observation ID. Row order may differ
        from ``ct_composition_df``; missing observations are excluded.
    value_col :
        str, NT-score column to retain.
    plot_name :
        str, plot description used in warning messages.

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.DataFrame]
        Separate numeric composition and score tables with identical ordered
        indices. Returns None for missing columns, ambiguous indices or no
        finite scores or positive composition.

    Process logic
    -------------
    Require unique, non-missing observation IDs and unique composition columns.
    Reindex scores to composition IDs, coerce scores to numeric, and remove rows
    with missing or infinite scores from both tables. Coerce composition values
    to numeric, replace missing or infinite values with zero, and clip negative
    values to zero. Inputs are copied and never modified.
    """

    if value_col not in NT_score_df.columns:
        warning(f"No `{value_col}` column found. Skip {plot_name}.")
        return None
    if ct_composition_df.shape[1] == 0:
        warning(f"No cell type composition columns found. Skip {plot_name}.")
        return None
    if (
        not ct_composition_df.index.is_unique
        or not NT_score_df.index.is_unique
        or ct_composition_df.index.hasnans
        or NT_score_df.index.hasnans
        or not ct_composition_df.columns.is_unique
        or not NT_score_df.columns.is_unique
    ):
        warning(f"Observation IDs and column names must be unambiguous. Skip {plot_name}.")
        return None

    scores = pd.to_numeric(NT_score_df[value_col].reindex(ct_composition_df.index), errors="coerce")
    scores = pd.Series(
        scores.to_numpy(dtype=float, na_value=np.nan), index=ct_composition_df.index, name=value_col,
    )
    finite_scores = np.isfinite(scores.to_numpy())
    if not finite_scores.any():
        warning(f"No finite NT score data found. Skip {plot_name}.")
        return None

    composition = (
        ct_composition_df.loc[finite_scores]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .clip(lower=0)
    )
    if not (composition.sum(axis=0) > 0).any():
        warning(f"No positive cell type composition values found. Skip {plot_name}.")
        return None
    return composition, scores.loc[finite_scores].to_frame()


def _prepare_cell_type_composition_plot_data(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_type_order: Optional[List[str]] = None,
    default_order_by: str = "abundance",
    max_cell_types: int = 100,
    plot_name: str = "cell type composition plot",
) -> Optional[Tuple[pd.DataFrame, List[str], List[str]]]:
    """Choose displayed cell types from prevalidated composition and score data.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, cleaned, finite, non-negative composition values with one
        cell type per column and one observation per row. Contains no score or
        metadata columns.
    NT_score_df :
        pd.DataFrame, finite numeric NT scores with the same ordered observation
        index as ``ct_composition_df``.
    value_col :
        str, name of the NT-score column.
    cell_type_order :
        Optional[List[str]], cell types to display in the requested order.
        If None, show all valid cell types using ``default_order_by``.
    default_order_by :
        str, fallback ordering rule when ``cell_type_order`` is None. Supported values are
        ``"mean_nt_score"`` and ``"abundance"``.
    max_cell_types :
        int, maximum number of displayed cell types before the plot is skipped.
    plot_name :
        str, human-readable plot name used in warning messages.

    Returns
    -------
    None or Tuple[pd.DataFrame, List[str], List[str]]
        A data frame containing ``value_col`` and all positive cell-type
        columns, the full valid cell-type list, and the displayed cell-type
        list. Returns None when no displayed types remain or the display limit
        is exceeded.

    Process logic
    -------------
    Data checks, alignment and cleaning are the caller's responsibility. Drop
    zero-abundance types from display consideration, then apply the requested
    subset and order or the default sorting rule. Retain every positive type in
    the returned table and denominator list, including hidden types.
    """

    data = ct_composition_df.copy()
    data[value_col] = NT_score_df[value_col]
    valid_cell_types = [cell_type for cell_type in ct_composition_df.columns if data[cell_type].sum() > 0]
    if len(valid_cell_types) == 0:
        warning(f"No positive cell type composition values found. Skip {plot_name}.")
        return None

    if cell_type_order is None and default_order_by == "mean_nt_score":  # rank by mean NT score weighted by composition
        shown_cell_types = sorted(
            valid_cell_types,
            key=lambda cell_type: np.average(data[value_col], weights=data[cell_type]),
        )
    elif cell_type_order is None:
        shown_cell_types = sorted(valid_cell_types, key=lambda cell_type: data[cell_type].sum(), reverse=True)
    else:
        shown_cell_types = select_and_order(items=valid_cell_types, order=cell_type_order, item_name="cell type")

    if len(shown_cell_types) == 0:
        warning(f"No cell types to show. Skip {plot_name}.")
        return None
    if len(shown_cell_types) > max_cell_types:
        warning(f"More than {max_cell_types} cell types detected; skipping {plot_name} to avoid long runtime.")
        return None

    return data[[value_col] + valid_cell_types], valid_cell_types, shown_cell_types


def _prepare_cell_type_composition_nt_score_data_from_anadata(
    ana_data: AnaData,
    *,
    NTScore_df: Optional[pd.DataFrame] = None,
    value_col: str = "Niche_NTScore",
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Load, validate and clean AnaData composition and niche-level NT scores.

    Parameters
    ----------
    ana_data :
        AnaData, analysis container providing ``raw_cell_type_composition``,
        ``cell_type_codes`` and ``NT_score``.
    NTScore_df :
        Optional[pd.DataFrame], external scores to pair with stored composition.
        If None, load ``ana_data.NT_score``. Supplied scores are aligned by ID
        and do not trigger loading of stored scores.
    value_col :
        str, score column to retain. Defaults to ``Niche_NTScore``.

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.DataFrame]
        A composition-only table and a ``value_col`` table with identical
        ordered observation indices. Returns None when sources are missing,
        cell-type schemas disagree, or no usable data remain.

    Process logic
    -------------
    Ignore the optional ``Sample`` metadata column and require composition
    columns to match the coded cell types. Reorder columns to the codes, clean
    and align tables by observation ID, and remove non-finite score rows.
    Composition row sums above one (beyond floating-point tolerance) are
    rejected. Reverse cleaned scores with ``1 - score`` when requested.
    """

    if NTScore_df is None:
        NTScore_df = ana_data.NT_score
    if NTScore_df is None:
        warning("No NT score data found. Skip cell type composition along NT score visualization.")
        return None
    if value_col not in NTScore_df.columns:
        warning(f"No `{value_col}` column found. Skip cell type composition along NT score visualization.")
        return None

    try:
        raw_cell_type_composition = ana_data.raw_cell_type_composition
        cell_type_codes = ana_data.cell_type_codes
    except FileNotFoundError as e:
        warning(str(e))
        return None

    if raw_cell_type_composition is None:
        warning("No raw cell type composition data found. Skip cell type composition along NT score visualization.")
        return None
    if cell_type_codes is None or "Cell_Type" not in cell_type_codes.columns:
        warning("No cell type codes found. Skip cell type composition along NT score visualization.")
        return None

    cell_types = pd.Index(cell_type_codes["Cell_Type"])
    composition_columns = raw_cell_type_composition.columns.drop("Sample", errors="ignore")
    if (
        len(cell_types) == 0
        or cell_types.hasnans
        or not cell_types.is_unique
        or not composition_columns.is_unique
        or set(cell_types) != set(composition_columns)
    ):
        warning(
            "Mismatch between cell type codes and raw composition columns. Skip cell type composition along NT score visualization."
        )
        return None

    cleaned = _clean_cell_type_composition_nt_score_data(
        ct_composition_df=raw_cell_type_composition[cell_types.tolist()],
        NT_score_df=NTScore_df,
        value_col=value_col,
        plot_name="cell type composition along NT score visualization",
    )
    if cleaned is None:
        return None
    composition, scores = cleaned
    if (composition.sum(axis=1) > 1 + 1e-8).any():
        warning("Composition row sums exceed one. Skip cell type composition along NT score visualization.")
        return None
    if getattr(ana_data.options, "reverse", False):
        scores = 1 - scores
    return composition, scores


def _validate_cell_type_merge_dict(
    cell_types: List[str],
    cell_type_merge_dict: Dict[str, List[str]],
    plot_name: str = "cell type composition plot",
) -> Optional[Tuple[Dict[str, List[str]], List[str]]]:
    """Resolve disjoint merge groups while retaining unmapped denominator types.

    Parameters
    ----------
    cell_types :
        List[str], original cell-type names in their input column order.
    cell_type_merge_dict :
        Dict[str, List[str]], new group names mapped to original member names.
    plot_name :
        str, plot description used when no usable groups remain.

    Returns
    -------
    None or Tuple[Dict[str, List[str]], List[str]]
        Validated groups and unmapped original names. Unknown members warn and
        are ignored; duplicate members within a group count once. Empty groups
        are skipped. Warn and return None if no usable groups remain.

    Raises
    ------
    ValueError
        For malformed mappings, overlapping groups, reserved group names or
        names colliding with unmapped types.

    Process logic
    -------------
    Validate against the original names before summing anything, so groups
    cannot reference newly created groups or double-count a source type.
    Preserve mapping order and input column order without changing inputs.
    ``Niche_NTScore`` and ``others`` remain reserved across plotting families.
    """

    if not isinstance(cell_type_merge_dict, dict):
        raise ValueError("`cell_type_merge_dict` must be a dict mapping group names to lists of cell types.")
    original_cell_types = set(cell_types)
    merge_groups = {}
    member_groups = {}
    for group, members in cell_type_merge_dict.items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Merge group names must be non-empty strings.")
        if group in {"Niche_NTScore", "others"}:
            raise ValueError(f"Merge group name `{group}` is reserved for plotting.")
        if not isinstance(members, list) or any(not isinstance(member, str) for member in members):
            raise ValueError(f"Members of merge group `{group}` must be a list of cell-type names.")
        members = list(dict.fromkeys(members))
        unknown = [member for member in members if member not in original_cell_types]
        if unknown:
            warning(f"Unknown cell types in merge group `{group}` ignored: {unknown}.")
        valid = [member for member in members if member in original_cell_types]
        if not valid:
            warning(f"No valid cell types in merge group `{group}`. Skip this group.")
            continue
        for member in valid:
            if member in member_groups:
                raise ValueError(
                    f"Cell type `{member}` belongs to multiple merge groups: "
                    f"`{member_groups[member]}` and `{group}`."
                )
            member_groups[member] = group
        merge_groups[group] = valid
    if not merge_groups:
        warning(f"No usable cell type merge groups. Skip {plot_name}.")
        return None
    unmapped = [name for name in cell_types if name not in member_groups]
    collisions = [group for group in merge_groups if group in unmapped]
    if collisions:
        raise ValueError(f"Merge group names collide with unmapped cell types: {collisions}.")
    return merge_groups, unmapped


def _merge_cell_type_composition_columns(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    cell_type_merge_dict: Dict[str, List[str]],
    cell_type_order: Optional[List[str]] = None,
) -> Optional[Tuple[pd.DataFrame, Dict[str, List[str]], List[str]]]:
    """Merge original cell types and select the new groups for display.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, prevalidated, finite, non-negative composition values
        indexed by observation ID, with original cell types as columns.
    NT_score_df :
        pd.DataFrame, finite ``Niche_NTScore`` values with the same ordered
        observation index as ``ct_composition_df``.
    cell_type_merge_dict :
        Dict[str, List[str]], new group names mapped to original cell types.
        Unknown members are reported and ignored; repeated members within a
        group are counted once. Groups cannot share valid source types.
    cell_type_order :
        Optional[List[str]], new groups to display in the requested order.
        Defaults to positive-composition groups sorted by ascending weighted
        mean NT score. Unmapped original types cannot be selected for display.

    Returns
    -------
    None or Tuple[pd.DataFrame, Dict[str, List[str]], List[str]]
        Merged composition, validated groups with deduplicated original member
        names, and displayed group names. The table retains unmapped original
        types as hidden inputs. Returns None when no usable groups or displayed
        groups remain.

    Raises
    ------
    ValueError
        For invalid mapping types, empty/non-string group names, non-string
        members, overlapping groups, reserved group names, or a group name
        colliding with an unmapped original cell type.

    Process logic
    -------------
    Validate and filter the mapping against original composition columns.
    Sum original member columns simultaneously; groups cannot reference the
    newly created groups. Remove consumed original types and append unmapped
    types unchanged, preserving total composition. A new group cannot reuse an
    unmapped type's name: for example, ``{"C": ["A", "B"]}`` conflicts when
    original ``C`` remains, which would produce duplicate ``C`` columns.
    Select only new positive-composition groups for display. Inputs, mappings
    and NT scores are never modified; cleaning happens upstream. KDE and
    histogram callers use this helper without loading count data.
    """

    validated = _validate_cell_type_merge_dict(ct_composition_df.columns.tolist(), cell_type_merge_dict)
    if validated is None:
        return None
    merge_groups, unmapped_cell_types = validated

    merged_composition = pd.DataFrame(
        {group: ct_composition_df[members].sum(axis=1) for group, members in merge_groups.items()},
        index=ct_composition_df.index,
    )
    merged_composition = pd.concat([merged_composition, ct_composition_df[unmapped_cell_types]], axis=1)
    positive_groups = [group for group in merge_groups if merged_composition[group].sum() > 0]
    if cell_type_order is None:
        shown_groups = sorted(
            positive_groups,
            key=lambda group: np.average(NT_score_df["Niche_NTScore"], weights=merged_composition[group]),
        )
    else:
        shown_groups = select_and_order(items=positive_groups, order=cell_type_order, item_name="merged cell type")
    if not shown_groups:
        warning("No merged cell types to show. Skip cell type composition plot.")
        return None
    return merged_composition, merge_groups, shown_groups


def _merge_cell_type_composition_plot_data(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    cell_type_merge_dict: Dict[str, List[str]],
    cell_types_counts_df: pd.DataFrame,
    cell_type_order: Optional[List[str]] = None,
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, List[str]]]:
    """Merge composition columns and required count rows for the violin plot.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, prevalidated, finite, non-negative composition values
        indexed by observation ID, with original cell types as columns.
    NT_score_df :
        pd.DataFrame, finite ``Niche_NTScore`` values with the same ordered
        observation index as ``ct_composition_df``.
    cell_type_merge_dict :
        Dict[str, List[str]], new group names mapped to original cell types.
        Unknown members are reported and ignored; duplicate members within a
        group are counted once. Groups cannot share valid source types.
    cell_types_counts_df :
        pd.DataFrame, required prevalidated ``count`` values indexed by all
        original cell types. The AnaData wrapper supplies finite-score anchor
        counts from metadata for cells or cell-type coding for spots.
    cell_type_order :
        Optional[List[str]], new groups to display in the requested order.
        Defaults to positive-composition groups sorted by ascending weighted
        mean NT score. Unmapped original types cannot be selected for display.

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.DataFrame, List[str]]
        Merged composition, merged counts, and displayed group names. Both
        tables retain unmapped original types as hidden inputs. Returns None
        when no usable groups or displayed groups remain.

    Raises
    ------
    ValueError
        For invalid mappings as described by
        ``_merge_cell_type_composition_columns``.

    Process logic
    -------------
    Delegate mapping validation, composition aggregation and display selection
    to ``_merge_cell_type_composition_columns``. Sum count rows using the same
    validated, deduplicated member lists, then retain unmapped counts in the
    merged composition column order. Inputs are never modified; count loading,
    validation and cleaning happen in the AnaData wrapper before this helper.
    """

    merged_data = _merge_cell_type_composition_columns(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        cell_type_merge_dict=cell_type_merge_dict,
        cell_type_order=cell_type_order,
    )
    if merged_data is None:
        return None
    merged_composition, merge_groups, shown_groups = merged_data
    unmapped_cell_types = [cell_type for cell_type in merged_composition.columns if cell_type not in merge_groups]
    merged_counts = pd.DataFrame(
        {"count": [cell_types_counts_df.loc[members, "count"].sum() for members in merge_groups.values()]},
        index=pd.Index(list(merge_groups), name=cell_types_counts_df.index.name),
    )
    merged_counts = pd.concat([merged_counts, cell_types_counts_df.loc[unmapped_cell_types, ["count"]]])
    return merged_composition, merged_counts, shown_groups


def _add_others_to_cell_type_composition_plot_data(
    data: pd.DataFrame,
    all_cell_types: List[str],
    shown_cell_types: List[str],
    cell_type_order: Optional[List[str]] = None,
    others_name: str = "others",
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Collapse hidden cell types into an ``others`` composition column.

    Parameters
    ----------
    data :
        pd.DataFrame, cleaned composition data containing all cell-type columns.
    all_cell_types :
        List[str], all valid cell types currently used as composition
        denominators.
    shown_cell_types :
        List[str], cell types selected for display.
    cell_type_order :
        Optional[List[str]], resolved display subset and order. If None, no collapse
        is needed.
    others_name :
        str, name for the collapsed hidden-category column.

    Returns
    -------
    Tuple[pd.DataFrame, List[str], List[str]]
        Updated data frame, updated denominator cell-type list and updated
        displayed cell-type list.

    Process logic
    -------------
    When ``cell_type_order`` hides valid cell types, their row-wise composition
    values are summed into ``others``. The updated denominator list is changed to
    the displayed groups so KDE and histogram plots preserve total displayed
    composition without keeping hidden columns in the stack."""

    if cell_type_order is None:
        return data, all_cell_types, shown_cell_types

    hidden_cell_types = [cell_type for cell_type in all_cell_types if cell_type not in shown_cell_types]
    if len(hidden_cell_types) == 0:
        return data, shown_cell_types, shown_cell_types

    data = data.copy()
    hidden_composition = data[hidden_cell_types].sum(axis=1)
    if others_name in shown_cell_types:
        data[others_name] = data[others_name] + hidden_composition
    else:
        data[others_name] = hidden_composition
        shown_cell_types = shown_cell_types + [others_name]

    # After collapsing hidden columns, displayed groups cover the full composition.
    return data, shown_cell_types, shown_cell_types


def _validate_cell_type_composition_palette(
    cell_types: List[str],
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    others_name: str = "others",
    force_others_gray: bool = False,
) -> Dict[str, str]:
    """Validate colors for composition KDE/hist plots and handle ``others``.

    Parameters
    ----------
    cell_types :
        List[str], displayed cell types, possibly including ``others``.
    palette :
        Optional[List[str] or Dict[str, str]], user-provided palette forwarded
        to ``validate_cell_type_palette`` for real cell types.
    others_name :
        str, name of the auto-generated hidden-category group.
    force_others_gray :
        bool, whether to override the color of ``others`` with a neutral gray.

    Returns
    -------
    Dict[str, str]
        Mapping from displayed group name to color.

    Process logic
    -------------
    Normal cell types use the standard ONTraC palette validation. When
    ``others`` is auto-generated, real cell types are validated first, then the
    first neutral gray not already used by those colors is assigned to
    ``others``. If every fallback gray conflicts, ``#808080`` is used."""

    if others_name not in cell_types or not force_others_gray:
        return validate_cell_type_palette(cell_types=cell_types, palette=palette)

    non_others_cell_types = [cell_type for cell_type in cell_types if cell_type != others_name]
    non_others_palette = validate_cell_type_palette(cell_types=non_others_cell_types, palette=palette)
    validated_palette = {cell_type: non_others_palette[cell_type] for cell_type in non_others_cell_types}

    used_colors = set()
    for color in validated_palette.values():
        try:
            used_colors.add(mpl.colors.to_hex(color).lower())
        except ValueError:
            continue

    for gray in ["#808080", "#A0A0A0", "#666666", "#BDBDBD", "#4D4D4D"]:
        normalized_gray = mpl.colors.to_hex(gray).lower()
        if normalized_gray not in used_colors:
            validated_palette[others_name] = gray
            break
    else:
        validated_palette[others_name] = "#808080"

    return validated_palette


def _cell_type_composition_violin_grid(
    data_df: pd.DataFrame,
    value_col: str,
    shown_cell_types: List[str],
    bw_method: Any,
    grid_size: int,
    cut: float,
) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]]]:
    """Build a shared KDE grid and per-cell-type violin drawing bounds.

    Parameters
    ----------
    data_df :
        pd.DataFrame, prevalidated finite scores and non-negative composition.
        Every shown type must have positive total composition.
    value_col :
        str, NT-score column. Input alignment and cleaning happen upstream.
    shown_cell_types :
        List[str], displayed cell types whose drawing bounds are required.
    bw_method :
        Any, bandwidth method passed to weighted ``gaussian_kde``. Used to
        determine the extension only when ``cut > 0``.
    grid_size :
        int, regular evaluation-grid size before adding exact support endpoints.
    cut :
        float, finite non-negative number of KDE bandwidths beyond each type's
        observed score range. Zero trims to the minimum and maximum scores at
        observations with positive composition for that type.

    Returns
    -------
    Tuple[np.ndarray, Dict[str, Tuple[float, float]]]
        Shared evaluation grid and mapping from type to lower/upper drawing
        limits. The grid includes all exact endpoints, including singleton
        supports, and can therefore contain more than ``grid_size`` points.

    Raises
    ------
    ValueError
        If ``cut`` is negative, non-finite or non-numeric.

    Process logic
    -------------
    Retain the usual padded aggregate-density domain. For each type, find the
    score range among its positive-weight observations, then extend by ``cut``
    times its weighted KDE standard deviation. Singleton/constant scores use
    the same fallback bandwidth as the density helper. Expand the shared grid
    to cover these ranges and insert their exact endpoints, allowing outlines,
    fills and baselines to stop precisely at the requested bounds. This only
    changes drawing support, not KDE weights or composition denominators.
    """

    if (isinstance(cut, (bool, np.bool_)) or not isinstance(cut, (int, float, np.integer, np.floating))
            or not np.isfinite(cut) or cut < 0):
        raise ValueError("`cut` must be a finite non-negative number.")
    values = data_df[value_col].to_numpy(dtype=float)
    x_min, x_max = values.min(), values.max()
    padding = 0.03 * (x_max - x_min) if x_max > x_min else 1
    grid_min, grid_max = x_min - padding, x_max + padding
    fallback_sigma = max((grid_max - grid_min) / 100, 1e-8)
    bounds = {}
    for cell_type in shown_cell_types:
        weights = data_df[cell_type].to_numpy(dtype=float)
        positive = weights > 0
        observed = values[positive]
        lower, upper = observed.min(), observed.max()
        if cut > 0:
            if len(observed) >= 2 and np.unique(observed).size >= 2:
                kde = gaussian_kde(observed, weights=weights[positive], bw_method=bw_method)
                bandwidth = float(np.sqrt(kde.covariance[0, 0]))
            else:
                bandwidth = fallback_sigma
            lower -= cut * bandwidth
            upper += cut * bandwidth
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("`cut` produces non-finite violin support bounds.")
        bounds[cell_type] = (lower, upper)
        grid_min, grid_max = min(grid_min, lower), max(grid_max, upper)
    endpoints = np.array(list(bounds.values())).ravel()
    x_grid = np.unique(np.concatenate((np.linspace(grid_min, grid_max, grid_size), endpoints)))
    return x_grid, bounds


def _calculate_cell_type_composition_density(
    data_df: pd.DataFrame,
    value_col: str,
    all_cell_types: List[str],
    shown_cell_types: List[str],
    bw_method: Any,
    grid_size: int,
    *,
    x_grid: Optional[np.ndarray] = None,
    renormalize_shown: bool,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate NT-score density and cell-type composition along the score axis.

    Parameters
    ----------
    data_df :
        pd.DataFrame, cleaned composition data containing ``value_col`` and all
        cell-type columns.
    value_col :
        str, NT-score column used as the x-axis.
    all_cell_types :
        List[str], cell types contributing to the denominator when
        ``renormalize_shown`` is False.
    shown_cell_types :
        List[str], cell types returned in the composition matrix.
    bw_method :
        Optional bandwidth method for weighted KDE.
    grid_size :
        int, number of points in the NT-score grid when ``x_grid`` is None.
    x_grid :
        Optional[np.ndarray], keyword-only, precomputed increasing evaluation
        grid that overrides ``grid_size``. If None, build the usual padded grid
        with ``grid_size`` points. Violin callers provide a grid containing
        their exact per-type support endpoints.
    renormalize_shown :
        bool, keyword-only, whether to normalize only among ``shown_cell_types``.
    eps :
        float, keyword-only denominator offset that avoids division by zero.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        ``x_grid``, total weighted density over all cell types, and a matrix of
        shown-cell-type composition values with shape
        ``(len(shown_cell_types), len(x_grid))``.

    Process logic
    -------------
    Unless provided, a padded NT-score grid is built from the finite score
    range. Each cell type gets a count-weighted KDE using its composition as
    weights. Shown densities are divided either by their own sum or by the sum
    across all denominator cell types. A separate total-density curve is computed from row-wise total
    composition across ``all_cell_types``. The fallback bandwidth is derived
    from the original padded score range, even when a custom grid extends
    further, so drawing-domain changes do not change fallback smoothing."""

    values = data_df[value_col].to_numpy(dtype=float)
    x_min = data_df[value_col].min()
    x_max = data_df[value_col].max()
    x_padding = 0.03 * (x_max - x_min) if x_max > x_min else 1
    if x_grid is None:
        x_grid = np.linspace(x_min - x_padding, x_max + x_padding, grid_size)
    fallback_sigma = ((x_max + x_padding) - (x_min - x_padding)) / 100

    category_density_all = {}
    for cell_type in all_cell_types:
        category_density_all[cell_type] = _count_weighted_kde(
            values=values,
            weights=data_df[cell_type].to_numpy(dtype=float),
            x_grid=x_grid,
            bw_method=bw_method,
            fallback_sigma=fallback_sigma,
        )

    shown_density_matrix = np.vstack([category_density_all[cell_type] for cell_type in shown_cell_types])
    if renormalize_shown:
        denominator = shown_density_matrix.sum(axis=0)
    else:
        all_density_matrix = np.vstack([category_density_all[cell_type] for cell_type in all_cell_types])
        denominator = all_density_matrix.sum(axis=0)

    composition_matrix = shown_density_matrix / (denominator[None, :] + eps)
    all_weights = data_df[all_cell_types].sum(axis=1).to_numpy(dtype=float)
    density_all = _count_weighted_kde(
        values=values,
        weights=all_weights,
        x_grid=x_grid,
        bw_method=bw_method,
        fallback_sigma=fallback_sigma,
    )
    return x_grid, density_all, composition_matrix


def _cell_type_composition_heatmap_values(
    composition_matrix: np.ndarray,
    density_all: np.ndarray,
    heatmap_values: str,
    eps: float,
) -> Tuple[str, np.ma.MaskedArray]:
    """Transform smoothed composition into raw or row-wise z-score heatmap values.

    Parameters
    ----------
    composition_matrix :
        np.ndarray, precomputed composition fractions with cell types as rows
        and the regular NT-score evaluation grid as columns.
    density_all :
        np.ndarray, total weighted KDE on the same grid. Columns with density
        at or below ``eps`` are treated as unsupported, not as zero composition.
    heatmap_values :
        str, ``"raw"`` for unchanged fractions or ``"zscore"`` for within-type
        standardization. ``"zcore"`` is accepted as an alias for ``"zscore"``.
    eps :
        float, positive finite tolerance for density support and zero variance.

    Returns
    -------
    Tuple[str, np.ma.MaskedArray]
        Canonical mode name and transformed values with unsupported/non-finite
        entries masked. The input arrays are not modified.

    Raises
    ------
    ValueError
        If ``heatmap_values`` is not one of the supported modes.

    Process logic
    -------------
    Mask non-finite entries and columns without total-density support. For
    z-scores, subtract each row's mean over its unmasked grid values and divide
    by its population standard deviation (``ddof=0``). Rows with standard
    deviation at or below ``eps`` become zero while retaining their mask.
    Thus z-scores measure relative change within a type, not absolute abundance
    or statistical significance. Raw fractions retain hidden-type denominators
    selected by the upstream KDE calculation.
    """

    if not isinstance(heatmap_values, str) or heatmap_values not in {"raw", "zscore", "zcore"}:
        raise ValueError("`heatmap_values` must be 'raw', 'zscore', or 'zcore'.")
    mode = "zscore" if heatmap_values == "zcore" else heatmap_values
    unsupported = ~np.isfinite(density_all) | (density_all <= eps)
    mask = ~np.isfinite(composition_matrix) | unsupported[None, :]
    values = np.ma.array(composition_matrix, mask=mask, copy=True)
    if mode == "zscore":
        means = values.mean(axis=1).filled(0)
        stds = values.std(axis=1, ddof=0).filled(0)
        varying = stds > eps
        standardized = (values.data - means[:, None]) / np.where(varying, stds, 1)[:, None]
        standardized[~varying, :] = 0
        values = np.ma.array(standardized, mask=mask)
    return mode, values


def _cell_type_composition_legend_layout(
    n_cell_types: int,
    base_figsize: Tuple[float, float],
    figsize: Optional[Tuple[float, float]] = None,
    max_legend_rows: int = 12,
) -> Tuple[int, Tuple[float, float]]:
    """Choose legend columns and the minimum figure size needed for the legend.

    Parameters
    ----------
    n_cell_types :
        int, number of legend entries.
    base_figsize :
        Tuple[float, float], default figure size before legend expansion.
    figsize :
        Optional[Tuple[float, float]], user-provided figure size treated as a
        lower bound rather than a hard cap.
    max_legend_rows :
        int, target maximum number of legend rows per column.

    Returns
    -------
    Tuple[int, Tuple[float, float]]
        Number of legend columns and resolved figure size.

    Process logic
    -------------
    The legend column count is ``ceil(n_cell_types / max_legend_rows)`` with a
    minimum of one column. Width grows with extra columns and height grows with
    legend rows. If the caller supplied ``figsize``, each dimension is expanded
    only when the computed minimum is larger."""

    legend_ncol = max(1, int(np.ceil(n_cell_types / max_legend_rows)))
    legend_rows = max(1, int(np.ceil(n_cell_types / legend_ncol)))
    min_figsize = (
        base_figsize[0] + max(0, legend_ncol - 1) * 1.6,
        max(base_figsize[1], 1.0 + legend_rows * 0.25),
    )
    if figsize is None:
        return legend_ncol, min_figsize
    return legend_ncol, (max(figsize[0], min_figsize[0]), max(figsize[1], min_figsize[1]))


def _cell_type_composition_entity_labels(ana_data: AnaData) -> Tuple[str, str]:
    """Return default aggregate labels for cell- or spot-level AnaData plots.

    Parameters
    ----------
    ana_data :
        AnaData, analysis container whose metadata index name identifies the
        spatial resolution.

    Returns
    -------
    Tuple[str, str]
        Y-axis label for the top density panel and x-axis label for the right
        count panel.

    Process logic
    -------------
    ``Cell_ID`` metadata uses cell-oriented labels, ``Spot_ID`` metadata uses
    spot-oriented labels and unknown index names fall back to cell labels with a
    warning."""

    if ana_data.meta_data_df.index.name == 'Cell_ID':
        return "All cells", "Number of cells"
    elif ana_data.meta_data_df.index.name == 'Spot_ID':
        return "All spots", "Number of spots"
    else:
        warning("Unrecognized metadata index name. Defaulting to 'All cells' and 'Number of cells' for cell type composition plot labels.")
        return "All cells", "Number of cells"


def _finite_nt_score_index(data_df: pd.DataFrame, value_col: str) -> pd.Index:
    """Return indices of rows with finite NT-score values.

    Parameters
    ----------
    data_df :
        pd.DataFrame, table containing the NT-score column.
    value_col :
        str, NT-score column name.

    Returns
    -------
    pd.Index
        Row index values whose score can be coerced to a finite float. If
        ``value_col`` is absent, an empty index with the same index type is
        returned.

    Process logic
    -------------
    Scores are coerced with ``pd.to_numeric(errors="coerce")`` and filtered
    with ``np.isfinite`` so ``NaN``, ``inf`` and ``-inf`` are excluded."""

    if value_col not in data_df.columns:
        return data_df.index[:0]
    nt_score = pd.to_numeric(data_df[value_col], errors="coerce")
    return data_df.index[np.isfinite(nt_score.to_numpy(dtype=float))]


def _calculate_cell_type_count_bar_values_from_anadata(
    ana_data: AnaData,
    cell_types: List[str],
    valid_index: Optional[pd.Index] = None,
) -> Optional[pd.DataFrame]:
    """Calculate right-panel violin/heatmap anchor counts from AnaData.

    Parameters
    ----------
    ana_data :
        AnaData, source of metadata, cell-type codes and spot-level coding.
    cell_types :
        List[str], ordered cell types expected by the composition plot.
    valid_index :
        Optional[pd.Index], rows retained after NT-score filtering. If None, all
        metadata rows are counted.

    Returns
    -------
    Optional[pd.DataFrame]
        A finite, non-negative ``count`` column indexed by ``cell_types``.
        Returns None when metadata or coding is unavailable or ambiguous;
        callers then skip the plot rather than substitute density sums.

    Process logic
    -------------
    The valid index is intersected with metadata rows. Spot-level data sums
    ``ana_data.cell_type_coding_df`` across valid spots using cell-type names
    and observation IDs for alignment. Coding indices and columns are checked
    against metadata and cell-type codes, then numeric values are cleaned.
    Cell-level data counts
    ``meta_data_df["Cell_Type"]`` across valid cells. Values are reindexed to
    the plot cell-type order and missing cell types receive zero."""

    if not ana_data.meta_data_df.index.is_unique or ana_data.meta_data_df.index.hasnans:
        warning("Metadata observation IDs must be unique and non-missing. Skip cell type count bar.")
        return None
    if valid_index is None:
        valid_index = ana_data.meta_data_df.index
    else:
        valid_index = pd.Index(valid_index)
        valid_index = valid_index[valid_index.isin(ana_data.meta_data_df.index)]

    if len(valid_index) == 0:
        warning("No finite NT-score rows found for cell type count bar.")
        return None

    spatial_res = getattr(ana_data.options, "spatial_res", None)

    if spatial_res == "spot" or ana_data.meta_data_df.index.name == "Spot_ID":
        try:
            cell_type_codes = ana_data.cell_type_codes
            cell_type_coding = ana_data.cell_type_coding_df
        except (FileNotFoundError, ValueError) as e:
            warning(f"Cannot load cell type coding for spot-level count bar: {e}")
            return None

        cell_type_names = cell_type_codes["Cell_Type"].tolist()
        if (
            cell_type_coding.shape != (ana_data.meta_data_df.shape[0], len(cell_type_names))
            or not cell_type_coding.index.is_unique
            or not cell_type_coding.columns.is_unique
            or not ana_data.meta_data_df.index.isin(cell_type_coding.index).all()
            or set(cell_type_coding.columns) != set(cell_type_names)
        ):
            warning(
                "Cell type coding does not match metadata IDs and cell type codes. Skip cell type count bar."
            )
            return None

        coding = (
            cell_type_coding.loc[valid_index, cell_type_names]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .clip(lower=0)
        )
        return coding.sum(axis=0).reindex(cell_types, fill_value=0).to_frame(name="count")

    # cell-level data counts the `Cell_Type` column in metadata.
    if "Cell_Type" not in ana_data.meta_data_df.columns:
        warning("No `Cell_Type` column found in metadata. Skip cell type count bar.")
        return None

    return (
        ana_data.meta_data_df.loc[valid_index, "Cell_Type"]
        .value_counts()
        .reindex(cell_types, fill_value=0)
        .to_frame(name="count")
    )


def _resolve_violin_width_scale(
    shown_cell_types: List[str],
    violin_width_scale: Optional[Union[float, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """Resolve and validate direct per-cell-type violin width scales.

    Parameters
    ----------
    shown_cell_types :
        List[str], cell types displayed by the violin plot.
    violin_width_scale :
        Optional[Union[float, Dict[str, float]]], None for all scales 1, a
        scalar applied to all shown cell types, or a dict mapping cell type name
        to scale. Missing dict entries default to 1.

    Returns
    -------
    Dict[str, float]
        Width scale for each shown cell type.

    Process logic
    -------------
    Dict keys must be strings and all scale values must be finite numbers
    greater than or equal to 1. The returned factors are direct multipliers used
    in ``composition * max_violin_width * scale``; they are not normalized."""

    if violin_width_scale is None:
        raw_scales = {cell_type: 1.0 for cell_type in shown_cell_types}
    elif isinstance(violin_width_scale, dict):
        for cell_type, scale in violin_width_scale.items():
            if not isinstance(cell_type, str):
                raise ValueError("violin_width_scale keys must be cell type names.")
            try:
                scale = float(scale)
            except (TypeError, ValueError) as e:
                raise ValueError("violin_width_scale values must be finite numbers >= 1.") from e
            if not np.isfinite(scale) or scale < 1:
                raise ValueError("violin_width_scale values must be finite numbers >= 1.")
        raw_scales = {
            cell_type: float(violin_width_scale.get(cell_type, 1.0)) for cell_type in shown_cell_types
        }
    else:
        try:
            scale = float(violin_width_scale)
        except (TypeError, ValueError) as e:
            raise ValueError("violin_width_scale must be None, a scalar, or a cell type to scale dict.") from e
        if not np.isfinite(scale) or scale < 1:
            raise ValueError("violin_width_scale must be a finite number >= 1.")
        raw_scales = {cell_type: scale for cell_type in shown_cell_types}

    return raw_scales


def _format_violin_scale_label(scale: float) -> str:
    """Format the composition represented by the scale-bar reference width.

    Parameters
    ----------
    scale :
        float, direct violin width scale for one cell type.

    Returns
    -------
    str
        Percentage label equal to ``100 / scale`` with trailing zeros removed.

    Process logic
    -------------
    A scale of 1 means the reference half-height represents 100% composition,
    while a scale of 10 means the same reference height represents 10% actual
    composition."""

    return f"{100 / scale:.2f}".rstrip("0").rstrip(".") + "%"


def plot_violin_cell_type_composition_along_NT_score(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    cell_types_counts_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_type_order: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: str = "Number of cells",
    top_density_name: str = "All cells",
    bw_method: Any = None,
    grid_size: int = 400,
    *,
    cut: float = 0,
    max_violin_width: float = 0.35,
    violin_width_scale: Optional[Union[float, Dict[str, float]]] = None,
    show_violin_scale_bar: Optional[bool] = None,
    show_fill: bool = False,
    fill_alpha: float = 0.15,
    linewidth: float = 1.2,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot composition violins from prevalidated composition, score and count tables.

    This function trusts its input tables. Perform data checks, cleaning and
    index alignment before calling it, or use the AnaData wrapper.
    All parameters after ``grid_size`` are keyword-only.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, finite, non-negative cell type composition data with no
        NT-score or metadata columns. Rows are observations and columns are
        cell types. Hidden cell types must remain present for full denominators.
    NT_score_df :
        pd.DataFrame, finite numeric NT scores. Must have the same ordered
        observation index as ``ct_composition_df``.
    cell_types_counts_df :
        pd.DataFrame, table containing cell type counts for the right-panel
        bar plot. Its index must match the columns in ``ct_composition_df``.
        Column ``count`` must contain finite, non-negative numeric values.
    value_col :
        str, column storing spatial trajectory values (Niche_NTScore) in ``NT_score_df``.
    cell_type_order :
        Optional[List[str]], cell types to display, in this exact order. Omitted
        cell types remain in composition denominators when
        ``renormalize_shown=False``. Defaults to all valid cell types sorted by
        ascending weighted mean NT score.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only. Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette.
    category_name :
        str, y-axis label for cell type categories.
    value_name :
        str, x-axis label for NT score values.
    count_name :
        str, x-axis label for the count panel.
    top_density_name :
        str, y-axis label for the all-cell density panel.
    bw_method :
        Optional, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, regular NT-score grid size. Exact violin support endpoints are
        inserted as additional evaluation points.
    cut :
        float, keyword-only, finite non-negative number of KDE bandwidths to
        extend each violin beyond its observed NT-score range. Defaults to 0,
        trimming outlines, fills and baselines to the minimum/maximum score
        among observations with positive composition for that cell type.
        Positive values use the type's weighted KDE bandwidth, or the Gaussian
        fallback bandwidth for singleton/identical scores. Does not truncate
        KDE weights, composition denominators, top density or count bars.
    max_violin_width :
        float, base half-width for cell types with ``violin_width_scale=1``.
    violin_width_scale :
        Optional[Union[float, Dict[str, float]]], direct per-cell-type width
        multiplier. Displayed half-width is composition multiplied by
        ``max_violin_width`` and this scale. Missing dict entries default to 1.
        Scalar values apply to all shown cell types. Values must be finite
        numbers >= 1.
    show_violin_scale_bar :
        Optional[bool], whether to show scale bars indicating the
        actual composition represented by a standard ``max_violin_width``
        half-width. Labels are ``100 / violin_width_scale``. If None,
        scale bars are shown only when any width scale is not 1.
        Row spacing is fixed, so large scales may overlap neighboring rows or
        clip at plot boundaries unless ``max_violin_width`` is reduced.
    show_fill :
        bool, whether to fill each composition violin.
    fill_alpha :
        float, fill transparency when ``show_fill`` is true.
    linewidth :
        float, line width for composition violin outlines.
    top_color :
        str, color for the all-cell density panel.
    figsize :
        Optional[Tuple[float, float]], figure size.
    show_grid :
        bool, whether to show vertical guide grids.
    eps :
        float, small denominator offset for stable composition calculation.
    output_file_path :
        Optional[Union[str, Path]], the output directory.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]. The axes list is
    ``[ax_top, ax_violin, ax_bar]`` by default, or
    ``[ax_top, ax_violin, ax_scale, ax_bar]`` when scale bars are shown.

    Raises
    ------
    ValueError
        If ``cut`` is negative, non-finite, non-numeric or produces non-finite
        support bounds, or if violin width-scale controls are invalid."""

    prepared_data = _prepare_cell_type_composition_plot_data(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        value_col=value_col,
        cell_type_order=cell_type_order,
        default_order_by="mean_nt_score",
        plot_name="cell type composition violin plot",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data

    n_categories = len(shown_cell_types)
    y_positions = np.arange(n_categories)
    violin_grid, violin_bounds = _cell_type_composition_violin_grid(
        data, value_col, shown_cell_types, bw_method, grid_size, cut,
    )
    x_grid, density_all, composition_matrix = _calculate_cell_type_composition_density(
        data_df=data,
        value_col=value_col,
        all_cell_types=all_cell_types,
        shown_cell_types=shown_cell_types,
        bw_method=bw_method,
        grid_size=grid_size,
        x_grid=violin_grid,
        renormalize_shown=renormalize_shown,
        eps=eps,
    )
    validated_palette = validate_cell_type_palette(cell_types=shown_cell_types, palette=palette)
    width_scale = _resolve_violin_width_scale(
        shown_cell_types=shown_cell_types,
        violin_width_scale=violin_width_scale,
    )
    max_width_scale = max(width_scale.values())
    if max_violin_width * max_width_scale >= 0.5:
        warning(
            "Scaled violin widths may overlap adjacent cell-type rows or clip at plot boundaries. "
            "Consider reducing `max_violin_width`."
        )
    row_y_limits = (n_categories - 0.5, -0.5)
    if show_violin_scale_bar is None:
        show_violin_scale_bar = any(scale != 1.0 for scale in width_scale.values())

    if figsize is None:
        figsize = (10 + (0.35 if show_violin_scale_bar else 0), max(5, 0.42 * n_categories + 1.5))

    fig = plt.figure(figsize=figsize)
    if show_violin_scale_bar:
        gs = GridSpec(
            nrows=2,
            ncols=3,
            figure=fig,
            width_ratios=[5, 0.38, 1.3],
            height_ratios=[1.2, max(3, n_categories * 0.45)],
            wspace=0.03,
            hspace=0.05,
        )
        ax_top = fig.add_subplot(gs[0, 0])
        ax_violin = fig.add_subplot(gs[1, 0], sharex=ax_top)
        ax_scale = fig.add_subplot(gs[1, 1], sharey=ax_violin)
        ax_bar = fig.add_subplot(gs[1, 2], sharey=ax_violin)
        ax_empty_scale = fig.add_subplot(gs[0, 1])
        ax_empty_bar = fig.add_subplot(gs[0, 2])
        ax_empty_scale.axis("off")
        ax_empty_bar.axis("off")
    else:
        gs = GridSpec(
            nrows=2,
            ncols=2,
            figure=fig,
            width_ratios=[5, 1.3],
            height_ratios=[1.2, max(3, n_categories * 0.45)],
            wspace=0.06,
            hspace=0.05,
        )
        ax_top = fig.add_subplot(gs[0, 0])
        ax_violin = fig.add_subplot(gs[1, 0], sharex=ax_top)
        ax_bar = fig.add_subplot(gs[1, 1], sharey=ax_violin)
        ax_empty = fig.add_subplot(gs[0, 1])
        ax_empty.axis("off")

    ax_top.fill_between(x_grid, 0, density_all, color=top_color, alpha=0.2, linewidth=0)
    ax_top.plot(x_grid, density_all, color=top_color, linewidth=1.5)
    ax_top.set_ylabel(top_density_name)
    ax_top.tick_params(axis="x", labelbottom=False)
    if show_grid:
        ax_top.grid(axis="x", linestyle=":", color="0.7", linewidth=0.8)
    else:
        ax_top.grid(False)

    for i, cell_type in enumerate(shown_cell_types):
        color = validated_palette[cell_type]
        lower, upper = violin_bounds[cell_type]
        in_support = (x_grid >= lower) & (x_grid <= upper)
        row_grid = x_grid[in_support]
        width = composition_matrix[i, in_support] * max_violin_width * width_scale[cell_type]
        y_lower = i - width
        y_upper = i + width
        ax_violin.hlines(
            y=i,
            xmin=lower,
            xmax=upper,
            color=color,
            linewidth=0.8,
            alpha=0.8,
        )
        if show_fill:
            ax_violin.fill_between(row_grid, y_lower, y_upper, color=color, alpha=fill_alpha, linewidth=0)
        ax_violin.plot(row_grid, y_upper, color=color, linewidth=linewidth)
        ax_violin.plot(row_grid, y_lower, color=color, linewidth=linewidth)
        if lower == upper:
            ax_violin.vlines(lower, y_lower[0], y_upper[0], color=color, linewidth=linewidth)

    ax_violin.set_yticks(y_positions)
    ax_violin.set_yticklabels(shown_cell_types)
    ax_violin.tick_params(axis="y", labelleft=True, left=True)
    ax_violin.set_xlabel(value_name)
    ax_violin.set_ylabel(category_name)
    ax_violin.set_ylim(*row_y_limits)
    if show_grid:
        ax_violin.grid(axis="x", linestyle=":", color="0.7", linewidth=0.8)
    else:
        ax_violin.grid(False)

    if show_violin_scale_bar:
        for i, cell_type in enumerate(shown_cell_types):
            color = validated_palette[cell_type]
            scale = width_scale[cell_type]
            y_start = i
            y_end = i - max_violin_width
            ax_scale.vlines(
                x=0,
                ymin=y_end,
                ymax=y_start,
                color=color,
                linewidth=linewidth,
            )
            ax_scale.hlines(
                y=[y_start, y_end],
                xmin=-0.05,
                xmax=0,
                color=color,
                linewidth=linewidth,
            )
            ax_scale.text(
                0.04,
                i - max_violin_width / 2,
                _format_violin_scale_label(scale),
                va="center",
                ha="left",
                fontsize=8,
            )
        ax_scale.set_xlim(-0.07, 0.34)
        ax_scale.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_scale.tick_params(axis="y", left=False, labelleft=False)
        ax_scale.set_ylim(*row_y_limits)
        sns.despine(ax=ax_scale, left=True, bottom=True)

    count_values = cell_types_counts_df.loc[shown_cell_types, "count"].to_numpy(dtype=float)
    ax_bar.barh(
        y_positions,
        count_values,
        color=[validated_palette[cell_type] for cell_type in shown_cell_types],
        height=0.6,
    )
    ax_bar.set_xlabel(count_name)
    ax_bar.tick_params(axis="y", labelleft=False, left=False)
    ax_bar.set_ylim(*row_y_limits)

    sns.despine(ax=ax_top)
    sns.despine(ax=ax_violin)
    sns.despine(ax=ax_bar, left=True)

    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/cell_type_composition_along_NT_score_violin.pdf", transparent=True)
        plt.close(fig)
        return None
    if show_violin_scale_bar:
        return fig, [ax_top, ax_violin, ax_scale, ax_bar]
    return fig, [ax_top, ax_violin, ax_bar]


def plot_violin_cell_type_composition_along_NT_score_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: Optional[str] = None,
    top_density_name: Optional[str] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    cut: float = 0,
    max_violin_width: float = 0.35,
    violin_width_scale: Optional[Union[float, Dict[str, float]]] = None,
    show_violin_scale_bar: Optional[bool] = None,
    show_fill: bool = False,
    fill_alpha: float = 0.15,
    linewidth: float = 1.2,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
    order: Optional[List[str]] = None,  # deprecated alias
    show_categories: Optional[List[str]] = None,  # deprecated alias
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Prepare AnaData inputs and plot cell type composition along niche NT score.

    Tables are validated, cleaned and aligned by observation ID before the
    base violin function is called. Non-finite NT-score rows are excluded from
    composition, density and count panels.
    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Niche_NTScore``.
    cell_type_order :
        Optional[List[str]], loaded cell types to display, in this exact order.
        All valid cell types are loaded; omitted types remain in composition
        denominators when ``renormalize_shown=False``. Defaults to all valid
        types sorted by ascending weighted mean NT score. Takes priority over
        ``order`` and ``show_categories``.
        When merging, names refer to new groups; unmapped original types cannot
        be displayed individually.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], keyword-only mapping from new group names
        to original cell types. None preserves current behavior. After normal
        preparation, sum member composition columns and anchor-cell/spot count
        rows. Unknown members are warned about and ignored; empty groups are
        skipped and duplicate members within a group are counted once.
        Unmapped original types remain hidden denominator inputs. Reject invalid
        mappings, overlapping groups, reserved names (``Niche_NTScore`` and
        ``others``), and names colliding with unmapped types with ValueError.
        If no usable displayed groups remain, warn and return None.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only. Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette.
        When merging, dict keys refer to new groups and list colors follow the
        displayed group order.
    category_name :
        str, y-axis label for cell type categories.
    value_name :
        str, x-axis label for NT score values.
    count_name :
        Optional[str], x-axis label for the count panel. If None, defaults to
        ``Number of spots`` for spot-level data and ``Number of cells`` otherwise.
        Count values come from ``ct_coding.csv`` for spot-level data and from
        ``meta_data_df["Cell_Type"].value_counts()`` for cell-level data.
    top_density_name :
        Optional[str], y-axis label for the aggregate density panel. If None,
        defaults to ``All spots`` for spot-level data and ``All cells`` otherwise.
    bw_method :
        Optional, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, regular KDE grid size, plus exact per-type support endpoints.
    cut :
        float, finite non-negative KDE-bandwidth extension beyond each type's
        observed NT-score range. Defaults to 0: trim each violin to scores at
        retained observations with positive composition for that type (or
        merged group). Positive values use the weighted KDE bandwidth, with a
        Gaussian fallback for singleton/identical scores. Affects only violin
        drawing support, not composition denominators, top density or counts.
    max_violin_width :
        float, base half-width for cell types with ``violin_width_scale=1``.
    violin_width_scale :
        Optional[Union[float, Dict[str, float]]], direct per-cell-type width
        multiplier. Displayed half-width is composition multiplied by
        ``max_violin_width`` and this scale. Missing dict entries default to 1.
        Scalar values apply to all shown cell types. Values must be finite
        numbers >= 1.
        When merging, dict keys refer to new group names.
    show_violin_scale_bar :
        Optional[bool], whether to show scale bars indicating the
        actual composition represented by a standard ``max_violin_width``
        half-width. Labels are ``100 / violin_width_scale``. If None,
        scale bars are shown only when any width scale is not 1.
        Row spacing is fixed, so large scales may overlap neighboring rows or
        clip at plot boundaries unless ``max_violin_width`` is reduced.
    show_fill :
        bool, whether to fill each composition violin.
    fill_alpha :
        float, fill transparency when ``show_fill`` is true.
    linewidth :
        float, line width for composition violin outlines.
    top_color :
        str, color for the all-cell density panel.
    figsize :
        Optional[Tuple[float, float]], figure size.
    show_grid :
        bool, whether to show vertical guide grids.
    eps :
        float, small denominator offset for stable composition calculation.
    order :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Takes priority over
        ``show_categories`` and is ignored when ``cell_type_order`` is supplied.
    show_categories :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Used only when both
        ``cell_type_order`` and ``order`` are None; its list determines both
        selection and order.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]. The axes list is
    ``[ax_top, ax_violin, ax_bar]`` by default, or
    ``[ax_top, ax_violin, ax_scale, ax_bar]`` when scale bars are shown."""

    cell_type_order = _resolve_cell_type_composition_order(
        cell_type_order=cell_type_order, order=order, show_categories=show_categories,
    )
    prepared_data = _prepare_cell_type_composition_nt_score_data_from_anadata(ana_data=ana_data)
    if prepared_data is None:
        return None
    ct_composition_df, NT_score_df = prepared_data
    cell_types = ct_composition_df.columns.tolist()
    default_top_density_name, default_count_name = _cell_type_composition_entity_labels(ana_data=ana_data)
    if count_name is None:
        count_name = default_count_name
    if top_density_name is None:
        top_density_name = default_top_density_name
    cell_types_counts_df = _calculate_cell_type_count_bar_values_from_anadata(
        ana_data=ana_data,
        cell_types=cell_types,
        valid_index=_finite_nt_score_index(data_df=NT_score_df, value_col="Niche_NTScore"),
    )
    if cell_types_counts_df is None:
        return None

    if cell_type_merge_dict is not None:
        merged_data = _merge_cell_type_composition_plot_data(
            ct_composition_df=ct_composition_df,
            NT_score_df=NT_score_df,
            cell_type_merge_dict=cell_type_merge_dict,
            cell_type_order=cell_type_order,
            cell_types_counts_df=cell_types_counts_df,
        )
        if merged_data is None:
            return None
        ct_composition_df, cell_types_counts_df, cell_type_order = merged_data

    return plot_violin_cell_type_composition_along_NT_score(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        cell_types_counts_df=cell_types_counts_df,
        value_col="Niche_NTScore",
        cell_type_order=cell_type_order,
        renormalize_shown=renormalize_shown,
        palette=palette,
        category_name=category_name,
        value_name=value_name,
        count_name=count_name,
        top_density_name=top_density_name,
        bw_method=bw_method,
        grid_size=grid_size,
        cut=cut,
        max_violin_width=max_violin_width,
        violin_width_scale=violin_width_scale,
        show_violin_scale_bar=show_violin_scale_bar,
        show_fill=show_fill,
        fill_alpha=fill_alpha,
        linewidth=linewidth,
        top_color=top_color,
        figsize=figsize,
        show_grid=show_grid,
        eps=eps,
        output_file_path=ana_data.options.output,
    )


def plot_heatmap_cell_type_composition_along_NT_score(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    cell_types_counts_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_type_order: Optional[List[str]] = None,
    *,
    heatmap_values: str = "raw",
    renormalize_shown: bool = False,
    cmap: Optional[Union[str, mpl.colors.Colormap]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cbar_name: Optional[str] = None,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: str = "Number of cells",
    top_density_name: str = "All cells",
    bw_method: Any = None,
    grid_size: int = 400,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot KDE-smoothed composition as a heatmap with density and count panels.

    Like the base violin function, this function trusts prevalidated tables;
    cleaning and ID alignment belong in the AnaData/scratch wrappers. Heatmap
    columns are an increasing, regular NT-score grid, not individual niches.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, finite, non-negative composition values indexed by
        observation ID, with one column per cell type and no metadata columns.
        Retain hidden types for full-composition denominators.
    NT_score_df :
        pd.DataFrame, finite numeric scores with the same ordered observation
        index as ``ct_composition_df``.
    cell_types_counts_df :
        pd.DataFrame, finite non-negative ``count`` column indexed by all
        composition cell types. Counts describe retained anchors, not summed
        smoothed niche compositions.
    value_col :
        str, score column in ``NT_score_df``. Defaults to ``Niche_NTScore``.
    cell_type_order :
        Optional[List[str]], displayed subset in the requested order. Defaults
        to positive-composition types sorted by ascending weighted mean NT
        score, before any z-score transformation. Hidden types are not combined
        into an ``others`` row.
    heatmap_values :
        str, ``"raw"`` (default) shows the same KDE-derived composition fractions
        as violin widths. ``"zscore"`` standardizes each cell-type row over
        supported NT-grid columns using its population SD (``ddof=0``).
        ``"zcore"`` is an alias. Constant rows become zero; if all retained
        scores are identical, every z-score row is zero. Unsupported columns
        and non-finite entries are masked and excluded from row statistics.
        Z-scores show within-type dynamics, not absolute abundance.
    renormalize_shown :
        bool, normalize KDE densities among shown types only when True.
        Defaults to False, retaining all types in the denominator.
    cmap :
        Optional[str or matplotlib.colors.Colormap], heatmap colormap. Defaults
        to ``viridis`` for raw values and ``RdBu_r`` for z-scores.
    vmin :
        Optional[float], lower color limit. Defaults to 0 for raw values or
        minus the maximum absolute supported z-score (1 for all-zero
        values). Does not change the underlying heatmap values.
    vmax :
        Optional[float], upper color limit. Defaults to 1 for raw values or the
        maximum absolute supported z-score (1 for all-zero values).
    cbar_name :
        Optional[str], colorbar label. Defaults to ``Cell type composition`` or
        ``Row-wise z-score`` according to ``heatmap_values``.
    palette :
        Optional[List[str] or Dict[str, str]], colors for count bars only.
        List colors follow displayed order; dict keys are cell-type names.
    category_name :
        str, heatmap y-axis label. Defaults to ``Cell Type``.
    value_name :
        str, score-axis label. Defaults to ``Niche-level NT score``.
    count_name :
        str, count-panel x-axis label. Defaults to ``Number of cells``.
    top_density_name :
        str, aggregate-density y-axis label. Defaults to ``All cells``.
    bw_method :
        Any, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of regular KDE evaluation points, at least 2. Defaults to 400.
    top_color :
        str, aggregate-density color. Defaults to ``"0.3"``.
    figsize :
        Optional[Tuple[float, float]], figure size in inches. None automatically
        sizes the figure according to the number of displayed cell types.
    show_grid :
        bool, show vertical guide grids on density and heatmap panels.
    eps :
        float, positive finite denominator offset. Also the total-density
        support threshold and zero-SD tolerance. Defaults to 1e-12.
    output_file_path :
        Optional[Union[str, Path]], output directory. None returns the figure.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_top, ax_heatmap, ax_bar, ax_colorbar]``. When an output
        directory is supplied, save a transparent, tightly bounded PDF named
        ``cell_type_composition_along_NT_score_heatmap_raw.pdf`` or
        ``cell_type_composition_along_NT_score_heatmap_zscore.pdf``, close the
        figure and return None. Also warns and returns None if no types remain
        or more than 100 types would be displayed.

    Raises
    ------
    ValueError
        For unsupported modes, invalid grid size/epsilon or non-finite/unordered
        color limits. Input-table validation is the caller's responsibility.
    """

    if not isinstance(heatmap_values, str) or heatmap_values not in {"raw", "zscore", "zcore"}:
        raise ValueError("`heatmap_values` must be 'raw', 'zscore', or 'zcore'.")
    if isinstance(grid_size, bool) or not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("`grid_size` must be an integer >= 2.")
    if not isinstance(eps, (int, float, np.integer, np.floating)) or not np.isfinite(eps) or eps <= 0:
        raise ValueError("`eps` must be a positive finite number.")

    prepared = _prepare_cell_type_composition_plot_data(
        ct_composition_df, NT_score_df, value_col=value_col,
        cell_type_order=cell_type_order, default_order_by="mean_nt_score",
        plot_name="cell type composition heatmap",
    )
    if prepared is None:
        return None
    data, all_cell_types, shown_cell_types = prepared
    x_grid, density_all, composition_matrix = _calculate_cell_type_composition_density(
        data_df=data, value_col=value_col, all_cell_types=all_cell_types,
        shown_cell_types=shown_cell_types, bw_method=bw_method, grid_size=grid_size,
        renormalize_shown=renormalize_shown, eps=eps,
    )
    mode, values = _cell_type_composition_heatmap_values(composition_matrix, density_all, heatmap_values, eps)
    if mode == "zscore" and data[value_col].nunique() == 1:
        # A zero score span has no dynamics; do not standardize fallback-tail roundoff.
        values = np.ma.array(np.zeros_like(composition_matrix), mask=np.ma.getmaskarray(values))
    if mode == "raw":
        default_vmin, default_vmax = 0.0, 1.0
        default_cmap, default_cbar_name = "viridis", "Cell type composition"
    else:
        supported_values = values.compressed()
        max_abs = float(np.max(np.abs(supported_values))) if supported_values.size else 0.0
        color_range = max_abs if max_abs > 0 else 1.0
        default_vmin, default_vmax = -color_range, color_range
        default_cmap, default_cbar_name = "RdBu_r", "Row-wise z-score"
    try:
        vmin = default_vmin if vmin is None else float(vmin)
        vmax = default_vmax if vmax is None else float(vmax)
    except (TypeError, ValueError) as exc:
        raise ValueError("`vmin` and `vmax` must be finite numbers with vmin < vmax.") from exc
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        raise ValueError("`vmin` and `vmax` must be finite numbers with vmin < vmax.")
    validated_palette = validate_cell_type_palette(cell_types=shown_cell_types, palette=palette)
    n_categories = len(shown_cell_types)
    if figsize is None:
        figsize = (11, max(5, 0.42 * n_categories + 1.5))
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = GridSpec(
        nrows=2, ncols=3, figure=fig, width_ratios=[5, 1.3, 0.16],
        height_ratios=[1.2, max(3, n_categories * 0.45)], wspace=0.08, hspace=0.05,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_heatmap = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_bar = fig.add_subplot(gs[1, 1], sharey=ax_heatmap)
    ax_colorbar = fig.add_subplot(gs[1, 2])
    ax_top.fill_between(x_grid, 0, density_all, color=top_color, alpha=0.2, linewidth=0)
    ax_top.plot(x_grid, density_all, color=top_color, linewidth=1.5)
    ax_top.set_ylabel(top_density_name)
    ax_top.tick_params(axis="x", labelbottom=False)

    step = x_grid[1] - x_grid[0]
    x_edges = np.concatenate(([x_grid[0] - step / 2], x_grid + step / 2))
    y_edges = np.arange(n_categories + 1) - 0.5
    ax_heatmap.grid(False)
    mesh = ax_heatmap.pcolormesh(
        x_edges, y_edges, values, shading="flat", rasterized=True,
        cmap=default_cmap if cmap is None else cmap, vmin=vmin, vmax=vmax,
    )
    ax_heatmap.set_xlim(x_edges[0], x_edges[-1])
    ax_heatmap.set_ylim(n_categories - 0.5, -0.5)
    ax_heatmap.set_yticks(np.arange(n_categories))
    ax_heatmap.set_yticklabels(shown_cell_types)
    ax_heatmap.set_xlabel(value_name)
    ax_heatmap.set_ylabel(category_name)
    for ax in (ax_top, ax_heatmap):
        if show_grid:
            ax.grid(axis="x", linestyle=":", color="0.7", linewidth=0.8)
        else:
            ax.grid(False)
    ax_bar.barh(
        np.arange(n_categories), cell_types_counts_df.loc[shown_cell_types, "count"].to_numpy(dtype=float),
        color=[validated_palette[cell_type] for cell_type in shown_cell_types], height=0.6,
    )
    ax_bar.set_xlabel(count_name)
    ax_bar.tick_params(axis="y", labelleft=False, left=False)
    ax_bar.grid(False)
    fig.colorbar(mesh, cax=ax_colorbar, label=default_cbar_name if cbar_name is None else cbar_name)
    sns.despine(ax=ax_top)
    sns.despine(ax=ax_heatmap)
    sns.despine(ax=ax_bar, left=True)
    if output_file_path is not None:
        fig.savefig(
            Path(output_file_path) / f"cell_type_composition_along_NT_score_heatmap_{mode}.pdf",
            transparent=True, bbox_inches="tight",
        )
        plt.close(fig)
        return None
    return fig, [ax_top, ax_heatmap, ax_bar, ax_colorbar]


def plot_heatmap_cell_type_composition_along_NT_score_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    heatmap_values: str = "raw",
    renormalize_shown: bool = False,
    cmap: Optional[Union[str, mpl.colors.Colormap]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cbar_name: Optional[str] = None,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: Optional[str] = None,
    top_density_name: Optional[str] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Prepare AnaData composition, niche scores and anchor counts for a heatmap.

    Clean and align inputs by observation ID before calling the plotting-only
    base function. Exclude non-finite NT-score centers from every panel. Scores
    are fixed to ``Niche_NTScore`` and reversed once when ``options.reverse``.

    Parameters
    ----------
    ana_data :
        AnaData, source of ``raw_cell_type_composition``, ``cell_type_codes``,
        ``NT_score``, metadata and output/reversal settings. All valid original
        composition columns are loaded, including hidden denominator inputs.
    cell_type_order :
        Optional[List[str]], displayed subset in exact order. Defaults to
        ascending composition-weighted mean NT score, computed before z-scoring.
        With merging, names refer to new groups only. No ``others`` row is added.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], new group names mapped to original types.
        Sum member composition columns and count rows after cleaning. Unknown
        members warn and are ignored, duplicates within a group count once,
        and unusable groups are skipped. Unmapped originals remain hidden
        denominator inputs. None preserves original cell types.
    heatmap_values :
        str, ``"raw"`` (default) shows violin-equivalent KDE composition;
        ``"zscore"`` (alias ``"zcore"``) standardizes each cell type across
        supported NT-grid columns using population SD (``ddof=0``). Constant
        rows become zero, as do all rows if retained scores are identical.
        Unsupported/non-finite values are masked and excluded from statistics.
        These are smoothed grids, not individual niche values.
    renormalize_shown :
        bool, normalize among displayed types only. Defaults to False.
    cmap :
        Optional[str or matplotlib.colors.Colormap], heatmap colormap. Defaults
        to ``viridis`` for raw values and ``RdBu_r`` for z-scores.
    vmin :
        Optional[float], lower color limit. Defaults to 0 for raw values or the
        negative maximum absolute supported z-score (negative 1 if all zero).
    vmax :
        Optional[float], upper color limit. Defaults to 1 for raw values or the
        maximum absolute supported z-score (1 if all zero).
    cbar_name :
        Optional[str], colorbar label. None uses ``Cell type composition`` or
        ``Row-wise z-score`` according to mode.
    palette :
        Optional[List[str] or Dict[str, str]], count-bar colors only; not the
        heatmap colormap. Merged palettes refer to new group names.
    category_name :
        str, heatmap y-axis label. Defaults to ``Cell Type``.
    value_name :
        str, score-axis label. Defaults to ``Niche-level NT score``.
    count_name :
        Optional[str], count-panel label. None infers ``Number of cells`` or
        ``Number of spots`` from metadata. Counts use retained finite-score
        anchors: metadata ``Cell_Type`` frequencies for cells, or sums of
        ``cell_type_coding_df`` (``ct_coding.csv``) for spots.
    top_density_name :
        Optional[str], aggregate-density label. None infers ``All cells`` or
        ``All spots`` from metadata.
    bw_method :
        Any, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of regular KDE evaluation points, at least 2. Defaults to 400.
    top_color :
        str, aggregate-density color. Defaults to ``"0.3"``.
    figsize :
        Optional[Tuple[float, float]], figure size in inches; None sizes by the
        displayed type count.
    show_grid :
        bool, show vertical guide grids. Defaults to False.
    eps :
        float, positive finite denominator offset, total-density support
        threshold and zero-SD tolerance. Defaults to 1e-12.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_top, ax_heatmap, ax_bar, ax_colorbar]``. When
        ``ana_data.options.output`` is set, save the transparent, tightly bounded
        ``cell_type_composition_along_NT_score_heatmap_{raw|zscore}.pdf``, close
        the figure and return None. Warn and return None for missing required
        data/counts, no finite-score centers, no displayed types/groups, or more
        than 100 displayed types.

    Raises
    ------
    ValueError
        For ambiguous IDs, malformed composition/coding or merge mappings,
        overlapping groups, reserved/colliding group names or invalid plot controls.
    """

    prepared = _prepare_cell_type_composition_nt_score_data_from_anadata(ana_data)
    if prepared is None:
        return None
    composition, scores = prepared
    counts = _calculate_cell_type_count_bar_values_from_anadata(
        ana_data, cell_types=composition.columns.tolist(), valid_index=scores.index,
    )
    if counts is None:
        return None
    if cell_type_merge_dict is not None:
        merged = _merge_cell_type_composition_plot_data(
            ct_composition_df=composition, NT_score_df=scores,
            cell_type_merge_dict=cell_type_merge_dict, cell_types_counts_df=counts,
            cell_type_order=cell_type_order,
        )
        if merged is None:
            return None
        composition, counts, cell_type_order = merged
    default_top_name, default_count_name = _cell_type_composition_entity_labels(ana_data)
    return plot_heatmap_cell_type_composition_along_NT_score(
        ct_composition_df=composition, NT_score_df=scores, cell_types_counts_df=counts,
        value_col="Niche_NTScore", cell_type_order=cell_type_order,
        heatmap_values=heatmap_values, renormalize_shown=renormalize_shown,
        cmap=cmap, vmin=vmin, vmax=vmax, cbar_name=cbar_name, palette=palette,
        category_name=category_name, value_name=value_name,
        count_name=default_count_name if count_name is None else count_name,
        top_density_name=default_top_name if top_density_name is None else top_density_name,
        bw_method=bw_method, grid_size=grid_size, top_color=top_color,
        figsize=figsize, show_grid=show_grid, eps=eps, output_file_path=ana_data.options.output,
    )


def plot_heatmap_cell_type_composition_along_NT_score_from_scratch(
    ana_data: AnaData,
    NTScore_df: Optional[pd.DataFrame] = None,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    value_col: str = "Niche_NTScore",
    annotation_col: Optional[str] = "Cell_Type",
    *,
    heatmap_values: str = "raw",
    renormalize_shown: bool = False,
    cmap: Optional[Union[str, mpl.colors.Colormap]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cbar_name: Optional[str] = None,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: Optional[str] = None,
    top_density_name: Optional[str] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot composition heatmaps from NN outputs and optional external annotations.

    Score and annotation fallbacks are independent, just like the scratch
    violin API. Custom recomputation requires original within-sample metadata
    order for the saved NN weights, but never requires coordinate files.
    All plot controls after ``annotation_col`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData initialized with NN outputs. Provides metadata, sample/weight
        paths, reversal/output settings and stored data for omitted inputs.
    NTScore_df :
        Optional[pd.DataFrame], scores indexed by observation ID. None uses
        ``ana_data.NT_score``. Extra IDs are ignored silently. Missing,
        non-numeric, NaN and infinite scores exclude plotted centers only;
        annotated observations remain available as neighbors.
    cell_type_annotation_df :
        Optional[pd.DataFrame], ID-indexed custom annotations covering all NN
        observations; extra IDs are ignored silently. None warns and uses
        stored composition/codes and resolution-specific counts instead.
        Supplied scores and annotations require only NN outputs.
    cell_type_order :
        Optional[List[str]], displayed subset and order. Defaults to ascending
        composition-weighted mean NT score before z-scoring. Hidden types stay
        in denominators unless renormalized; no ``others`` row is added.
    value_col :
        str, column in supplied or stored scores. Defaults to ``Niche_NTScore``.
    annotation_col :
        Optional[str], categorical label column. Defaults to ``Cell_Type``.
        If None, every column contains finite non-negative counts or fractions
        for one type. Normalize rows before applying NN weights; sum original
        coding values at retained anchors for count bars. Ignored when
        annotations are omitted. Categorical counts are anchor frequencies.
    heatmap_values :
        str, ``"raw"`` (default) shows KDE-smoothed composition, not individual
        niches. ``"zscore"`` (alias ``"zcore"``) standardizes each type across
        supported grid columns using population SD (``ddof=0``). Constant rows
        become zero, as do all rows if retained scores are identical.
        Unsupported/non-finite entries are masked and omitted from statistics.
        Z-scores show within-type dynamics, not absolute abundance.
    renormalize_shown :
        bool, normalize only displayed types. Defaults to False.
    cmap :
        Optional[str or matplotlib.colors.Colormap], heatmap colormap. Defaults
        to ``viridis`` for raw values or ``RdBu_r`` for z-scores.
    vmin :
        Optional[float], lower color limit. Defaults to 0 for raw values or the
        negative maximum absolute supported z-score (negative 1 if all zero).
    vmax :
        Optional[float], upper color limit. Defaults to 1 for raw values or the
        maximum absolute supported z-score (1 if all zero).
    cbar_name :
        Optional[str], colorbar label. None uses ``Cell type composition`` or
        ``Row-wise z-score`` according to mode.
    palette :
        Optional[List[str] or Dict[str, str]], custom count-bar colors only.
        Use ``cmap`` to control heatmap colors.
    category_name :
        str, heatmap y-axis label. Defaults to ``Cell Type``.
    value_name :
        str, score-axis label. Defaults to ``Niche-level NT score``.
    count_name :
        Optional[str], count-panel label. None infers ``Number of cells`` or
        ``Number of spots`` from metadata. Wide coding counts retain the units
        of the supplied values.
    top_density_name :
        Optional[str], aggregate-density label. None infers ``All cells`` or
        ``All spots`` from metadata.
    bw_method :
        Any, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of regular KDE evaluation points, at least 2. Defaults to 400.
    top_color :
        str, aggregate-density color. Defaults to ``"0.3"``.
    figsize :
        Optional[Tuple[float, float]], figure size in inches; None sizes by the
        displayed type count.
    show_grid :
        bool, display vertical guide grids. Defaults to False.
    eps :
        float, positive finite denominator offset, total-density support
        threshold and zero-SD tolerance. Defaults to 1e-12.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_top, ax_heatmap, ax_bar, ax_colorbar]``. When
        ``ana_data.options.output`` is set, save the transparent, tightly bounded
        ``cell_type_composition_along_NT_score_heatmap_{raw|zscore}.pdf``, close
        the figure and return None. Warn and return None for unavailable
        fallback data/counts, no finite-score centers, no displayed types or
        more than 100 displayed types.

    Raises
    ------
    ValueError
        For invalid/incomplete annotations, ambiguous IDs, invalid NN data or
        invalid plot controls. Metadata must preserve original within-sample
        NN row order because saved weight matrices contain no observation IDs.
    OSError
        If required NN weight files cannot be read.
    """

    prepared = _prepare_cell_type_composition_nt_score_data_from_scratch(
        ana_data, NTScore_df, cell_type_annotation_df, value_col, annotation_col,
    )
    if prepared is None:
        return None
    composition, scores, counts = prepared
    if counts is None:
        counts = _calculate_cell_type_count_bar_values_from_anadata(
            ana_data, cell_types=composition.columns.tolist(), valid_index=scores.index,
        )
        if counts is None:
            return None
    default_top_name, default_count_name = _cell_type_composition_entity_labels(ana_data)
    return plot_heatmap_cell_type_composition_along_NT_score(
        ct_composition_df=composition, NT_score_df=scores, cell_types_counts_df=counts,
        value_col=value_col, cell_type_order=cell_type_order,
        heatmap_values=heatmap_values, renormalize_shown=renormalize_shown,
        cmap=cmap, vmin=vmin, vmax=vmax, cbar_name=cbar_name, palette=palette,
        category_name=category_name, value_name=value_name,
        count_name=default_count_name if count_name is None else count_name,
        top_density_name=default_top_name if top_density_name is None else top_density_name,
        bw_method=bw_method, grid_size=grid_size, top_color=top_color,
        figsize=figsize, show_grid=show_grid, eps=eps, output_file_path=ana_data.options.output,
    )


def plot_kde_cell_type_composition_along_NT_score(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_type_order: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot composition KDE from prevalidated composition and score tables.

    This function trusts its input tables. Perform data checks, cleaning and
    index alignment before calling it, or use the AnaData wrapper.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, finite, non-negative cell type composition data with no
        NT-score or metadata columns. Rows are observations and columns are
        cell types. Keep hidden types present for full composition denominators.
    NT_score_df :
        pd.DataFrame, finite numeric NT scores. Must have the same ordered
        observation index as ``ct_composition_df``.
    value_col :
        str, NT-score column in ``NT_score_df``. Defaults to ``Niche_NTScore``.
    cell_type_order :
        Optional[List[str]], cell types to display individually, in this exact
        order. With ``renormalize_shown=False``, omitted types are grouped as
        ``others`` at the end of the stack and legend. Defaults to all valid
        types sorted by ascending weighted mean NT score.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When the resolved display list is a subset, False adds
        ``others`` for hidden cell types; True excludes hidden cell types and
        normalizes the selected groups.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette. If
        ``others`` is auto-generated, it is forced to a neutral gray that avoids
        displayed cell-type colors when possible.
    bw_method :
        Optional, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of NT-score grid points used for KDE evaluation.
    figsize :
        Optional[Tuple[float, float]], figure size. If None, automatically sized
        to fit the legend.
    eps :
        float, small denominator offset for stable composition calculation.
    output_file_path :
        Optional[Union[str, Path]], the output directory.
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.stackplot``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and KDE axis when not saved. Returns None when saved or when
        there are no displayed cell types or the display limit is exceeded.
    """

    prepared_data = _prepare_cell_type_composition_plot_data(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        value_col=value_col,
        cell_type_order=cell_type_order,
        default_order_by="mean_nt_score",
        plot_name="cell type composition KDE plot",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data
    has_hidden_cell_types = cell_type_order is not None and any(
        cell_type not in shown_cell_types for cell_type in all_cell_types
    )
    has_auto_others = has_hidden_cell_types and not renormalize_shown
    if has_auto_others:
        data, all_cell_types, shown_cell_types = _add_others_to_cell_type_composition_plot_data(
            data=data,
            all_cell_types=all_cell_types,
            shown_cell_types=shown_cell_types,
            cell_type_order=cell_type_order,
        )

    x_grid, _, composition_matrix = _calculate_cell_type_composition_density(
        data_df=data,
        value_col=value_col,
        all_cell_types=all_cell_types,
        shown_cell_types=shown_cell_types,
        bw_method=bw_method,
        grid_size=grid_size,
        renormalize_shown=renormalize_shown,
        eps=eps,
    )
    validated_palette = _validate_cell_type_composition_palette(
        cell_types=shown_cell_types,
        palette=palette,
        force_others_gray=has_auto_others,
    )

    legend_ncol, figsize = _cell_type_composition_legend_layout(
        n_cell_types=len(shown_cell_types),
        base_figsize=(8, 4),
        figsize=figsize,
    )
    fig, ax = plt.subplots(figsize=figsize)
    ax.stackplot(
        x_grid,
        composition_matrix,
        colors=[validated_palette[cell_type] for cell_type in shown_cell_types],
        labels=shown_cell_types,
        **kwargs,
    )
    ax.set_xlabel(
        {"Niche_NTScore": "Niche-level NT score", "Cell_NTScore": "Cell-level NT score"}.get(value_col, value_col)
    )
    ax.set_ylabel("Fraction of cells")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), ncol=legend_ncol)
    fig.tight_layout()
    if output_file_path is not None:
        fig.savefig(
            f"{output_file_path}/cell_type_composition_along_NT_score_kde.pdf",
            transparent=True,
            bbox_inches="tight",
        )
        plt.close(fig)
        return None
    else:
        return fig, ax


def plot_kde_cell_type_composition_along_NT_score_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    order: Optional[List[str]] = None,  # deprecated alias
    show_categories: Optional[List[str]] = None,  # deprecated alias
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Prepare AnaData inputs and plot cell type composition KDE along niche NT score.

    Validate, clean and align composition and score tables by observation ID
    before calling the base plot. Non-finite NT scores are removed and scores
    are reversed when ``ana_data.options.reverse`` is true.
    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Niche_NTScore``.
        Non-finite scores are excluded after alignment by observation ID.
    cell_type_order :
        Optional[List[str]], loaded cell types to display individually, in this
        exact order. All valid types are loaded; with ``renormalize_shown=False``,
        omitted types are grouped as ``others`` at the end of the stack and
        legend. Defaults to all valid types sorted by ascending weighted mean
        NT score. Takes priority over ``order`` and ``show_categories``.
        When merging, names refer to new groups; unmapped original types cannot
        be displayed individually.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], keyword-only mapping from new group names
        to original cell types. None preserves current behavior. After normal
        preparation, sum member composition columns. Unknown members are warned
        about and ignored; empty groups are skipped and repeated members within
        a group are counted once. Only new groups are displayed individually.
        With ``renormalize_shown=False``, unmapped types and unselected groups
        become gray ``others``; with True, normalize only displayed groups.
        Reject invalid mappings, overlaps, reserved names (``Niche_NTScore`` and
        ``others``), and names colliding with unmapped types with ValueError.
        If no usable displayed groups remain, warn and return None.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When the resolved display list is a subset, False adds
        ``others`` for hidden cell types; True excludes hidden cell types and
        normalizes the selected groups.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette. If
        ``others`` is auto-generated, it is forced to a neutral gray that avoids
        displayed cell-type colors when possible.
        When merging, dict keys refer to new groups and list colors follow the
        displayed group order.
    bw_method :
        Optional, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of NT-score grid points used for KDE evaluation.
    figsize :
        Optional[Tuple[float, float]], figure size. If None, automatically sized
        to fit the legend.
    eps :
        float, small denominator offset for stable composition calculation.
    order :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Takes priority over
        ``show_categories`` and is ignored when ``cell_type_order`` is supplied.
    show_categories :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Used only when both
        ``cell_type_order`` and ``order`` are None; its list determines both
        selection and order.
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.stackplot``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and KDE axis when ``ana_data.options.output`` is None. Returns
        None when saved, input preparation fails or no plot can be produced.
    """

    cell_type_order = _resolve_cell_type_composition_order(
        cell_type_order=cell_type_order, order=order, show_categories=show_categories,
    )
    prepared_data = _prepare_cell_type_composition_nt_score_data_from_anadata(ana_data=ana_data)
    if prepared_data is None:
        return None
    ct_composition_df, NT_score_df = prepared_data

    if cell_type_merge_dict is not None:
        merged_data = _merge_cell_type_composition_columns(
            ct_composition_df=ct_composition_df,
            NT_score_df=NT_score_df,
            cell_type_merge_dict=cell_type_merge_dict,
            cell_type_order=cell_type_order,
        )
        if merged_data is None:
            return None
        ct_composition_df, _, cell_type_order = merged_data

    return plot_kde_cell_type_composition_along_NT_score(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        value_col="Niche_NTScore",
        cell_type_order=cell_type_order,
        renormalize_shown=renormalize_shown,
        palette=palette,
        bw_method=bw_method,
        grid_size=grid_size,
        figsize=figsize,
        eps=eps,
        output_file_path=ana_data.options.output,
        **kwargs,
    )


def plot_hist_cell_type_composition_along_NT_score(
    ct_composition_df: pd.DataFrame,
    NT_score_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_type_order: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bins: Any = 20,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot a composition histogram from prevalidated composition and score tables.

    This function trusts its input tables. Perform data checks, cleaning and
    index alignment before calling it, or use the AnaData wrapper.

    Parameters
    ----------
    ct_composition_df :
        pd.DataFrame, finite, non-negative cell type composition data with no
        NT-score or metadata columns. Rows are observations and columns are
        cell types. Keep hidden types present for full composition denominators.
    NT_score_df :
        pd.DataFrame, finite numeric NT scores. Must have the same ordered
        observation index as ``ct_composition_df``.
    value_col :
        str, NT-score column in ``NT_score_df``. Defaults to ``Niche_NTScore``.
    cell_type_order :
        Optional[List[str]], cell types to display individually, in this exact
        order. With ``renormalize_shown=False``, omitted types are grouped as
        ``others`` at the end of the stack and legend. Defaults to all valid
        types sorted by ascending weighted mean NT score.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When the resolved display list is a subset, False adds
        ``others`` for hidden cell types; True excludes hidden cell types and
        normalizes the selected groups.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette. If
        ``others`` is auto-generated, it is forced to a neutral gray that avoids
        displayed cell-type colors when possible.
    bins :
        Histogram bins passed to ``numpy.histogram_bin_edges``.
    figsize :
        Optional[Tuple[float, float]], figure size. If None, automatically sized
        to fit the legend.
    eps :
        float, small denominator offset for stable composition calculation.
    output_file_path :
        Optional[Union[str, Path]], the output directory.
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.bar``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and histogram axis when not saved. Returns None when saved,
        there are no displayed cell types, the display limit is exceeded or
        histogram bins cannot be constructed.
    """

    prepared_data = _prepare_cell_type_composition_plot_data(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        value_col=value_col,
        cell_type_order=cell_type_order,
        default_order_by="mean_nt_score",
        plot_name="cell type composition histogram",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data
    has_hidden_cell_types = cell_type_order is not None and any(
        cell_type not in shown_cell_types for cell_type in all_cell_types
    )
    has_auto_others = has_hidden_cell_types and not renormalize_shown
    if has_auto_others:
        data, all_cell_types, shown_cell_types = _add_others_to_cell_type_composition_plot_data(
            data=data,
            all_cell_types=all_cell_types,
            shown_cell_types=shown_cell_types,
            cell_type_order=cell_type_order,
        )

    values = data[value_col].to_numpy(dtype=float)
    bin_edges = np.histogram_bin_edges(values, bins=bins)
    if len(bin_edges) < 2:
        warning("Cannot build NT-score histogram bins. Skip cell type composition histogram.")
        return None
    n_bins = len(bin_edges) - 1
    bin_indices = np.digitize(values, bin_edges[1:-1], right=False)

    shown_weight_matrix = np.vstack(
        [
            np.bincount(bin_indices, weights=data[cell_type].to_numpy(dtype=float), minlength=n_bins)
            for cell_type in shown_cell_types
        ]
    )
    if renormalize_shown:
        denominator = shown_weight_matrix.sum(axis=0)
    else:
        all_weight_matrix = np.vstack(
            [
                np.bincount(bin_indices, weights=data[cell_type].to_numpy(dtype=float), minlength=n_bins)
                for cell_type in all_cell_types
            ]
        )
        denominator = all_weight_matrix.sum(axis=0)
    hist_matrix = shown_weight_matrix / (denominator[None, :] + eps)

    validated_palette = _validate_cell_type_composition_palette(
        cell_types=shown_cell_types,
        palette=palette,
        force_others_gray=has_auto_others,
    )
    base_figsize = (max(8, len(shown_cell_types) / 2), 4)
    legend_ncol, figsize = _cell_type_composition_legend_layout(
        n_cell_types=len(shown_cell_types),
        base_figsize=base_figsize,
        figsize=figsize,
    )

    fig, ax = plt.subplots(figsize=figsize)
    bin_widths = np.diff(bin_edges)
    bin_centers = bin_edges[:-1] + bin_widths / 2
    bottom = np.zeros(n_bins)
    for i, cell_type in enumerate(shown_cell_types):
        ax.bar(
            bin_centers,
            hist_matrix[i],
            width=bin_widths * 0.95,
            bottom=bottom,
            color=validated_palette[cell_type],
            align="center",
            label=cell_type,
            **kwargs,
        )
        bottom += hist_matrix[i]
    ax.set_xlabel(
        {"Niche_NTScore": "Niche-level NT score", "Cell_NTScore": "Cell-level NT score"}.get(value_col, value_col)
    )
    ax.set_ylabel("Fraction of cells")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), ncol=legend_ncol)
    fig.tight_layout()
    if output_file_path is not None:
        fig.savefig(
            f"{output_file_path}/cell_type_composition_along_NT_score_hist.pdf",
            transparent=True,
            bbox_inches="tight",
        )
        plt.close(fig)
        return None
    else:
        return fig, ax


def plot_hist_cell_type_composition_along_NT_score_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bins: Any = 20,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    order: Optional[List[str]] = None,  # deprecated alias
    show_categories: Optional[List[str]] = None,  # deprecated alias
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Prepare AnaData inputs and plot a composition histogram along niche NT score.

    Validate, clean and align composition and score tables by observation ID
    before calling the base plot. Non-finite NT scores are removed and scores
    are reversed when ``ana_data.options.reverse`` is true.
    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Niche_NTScore``.
        Non-finite scores are excluded after alignment by observation ID.
    cell_type_order :
        Optional[List[str]], loaded cell types to display individually, in this
        exact order. All valid types are loaded; with ``renormalize_shown=False``,
        omitted types are grouped as ``others`` at the end of the stack and
        legend. Defaults to all valid types sorted by ascending weighted mean
        NT score. Takes priority over ``order`` and ``show_categories``.
        When merging, names refer to new groups; unmapped original types cannot
        be displayed individually.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], keyword-only mapping from new group names
        to original cell types. None preserves current behavior. After normal
        preparation, sum member composition columns. Unknown members are warned
        about and ignored; empty groups are skipped and repeated members within
        a group are counted once. Only new groups are displayed individually.
        With ``renormalize_shown=False``, unmapped types and unselected groups
        become gray ``others``; with True, normalize only displayed groups.
        Reject invalid mappings, overlaps, reserved names (``Niche_NTScore`` and
        ``others``), and names colliding with unmapped types with ValueError.
        If no usable displayed groups remain, warn and return None.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When the resolved display list is a subset, False adds
        ``others`` for hidden cell types; True excludes hidden cell types and
        normalizes the selected groups.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette. If
        ``others`` is auto-generated, it is forced to a neutral gray that avoids
        displayed cell-type colors when possible.
        When merging, dict keys refer to new groups and list colors follow the
        displayed group order.
    bins :
        Histogram bins passed to ``numpy.histogram_bin_edges``.
    figsize :
        Optional[Tuple[float, float]], figure size. If None, automatically sized
        to fit the legend.
    eps :
        float, small denominator offset for stable composition calculation.
    order :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Takes priority over
        ``show_categories`` and is ignored when ``cell_type_order`` is supplied.
    show_categories :
        Optional[List[str]], keyword-only deprecated alias for ``cell_type_order``.
        Emits a DeprecationWarning when supplied. Used only when both
        ``cell_type_order`` and ``order`` are None; its list determines both
        selection and order.
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.bar``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and histogram axis when ``ana_data.options.output`` is None.
        Returns None when saved, input preparation fails or no plot can be
        produced.
    """

    cell_type_order = _resolve_cell_type_composition_order(
        cell_type_order=cell_type_order, order=order, show_categories=show_categories,
    )
    prepared_data = _prepare_cell_type_composition_nt_score_data_from_anadata(ana_data=ana_data)
    if prepared_data is None:
        return None
    ct_composition_df, NT_score_df = prepared_data

    if cell_type_merge_dict is not None:
        merged_data = _merge_cell_type_composition_columns(
            ct_composition_df=ct_composition_df,
            NT_score_df=NT_score_df,
            cell_type_merge_dict=cell_type_merge_dict,
            cell_type_order=cell_type_order,
        )
        if merged_data is None:
            return None
        ct_composition_df, _, cell_type_order = merged_data

    return plot_hist_cell_type_composition_along_NT_score(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        value_col="Niche_NTScore",
        cell_type_order=cell_type_order,
        renormalize_shown=renormalize_shown,
        palette=palette,
        bins=bins,
        figsize=figsize,
        eps=eps,
        output_file_path=ana_data.options.output,
        **kwargs,
    )


def _prepare_scratch_cell_type_annotation_data(
    cell_type_annotation_df: pd.DataFrame,
    observation_index: pd.Index,
    annotation_col: Optional[str],
    value_col: str,
) -> pd.DataFrame:
    """Validate custom annotations and encode all saved NN observations.

    Parameters
    ----------
    cell_type_annotation_df :
        pd.DataFrame, custom annotations indexed by observation ID. Indices and
        columns must be unique and IDs must be non-missing. Extra IDs are
        ignored silently, including their annotation values.
    observation_index :
        pd.Index, validated metadata IDs in the desired output order.
    annotation_col :
        Optional[str], categorical label column to one-hot encode. If None,
        every column is a cell type containing numeric counts or fractions.
    value_col :
        str, score column name that cannot also be a cell-type name.

    Returns
    -------
    pd.DataFrame
        Finite non-negative coding indexed exactly like ``observation_index``.
        Categorical rows sum to one; wide numeric rows retain their original
        counts or fractions for the violin count panel.

    Raises
    ------
    ValueError
        For ambiguous IDs/columns, missing observations or labels, invalid cell
        type names, or non-numeric, negative, non-finite or empty coding rows.

    Process logic
    -------------
    Align annotations by ID, requiring coverage of all NN observations so
    missing labels cannot silently change niche denominators. One-hot encode
    observed categorical labels, excluding unused categories, or validate wide
    numeric coding. Reject reserved ``others`` and score-column names. Return
    new tables without mutating caller input. Normalization for niche
    composition happens separately; raw coding is kept for anchor counts.
    """

    if not isinstance(cell_type_annotation_df, pd.DataFrame):
        raise ValueError("`cell_type_annotation_df` must be a DataFrame.")
    if (
        not cell_type_annotation_df.index.is_unique
        or cell_type_annotation_df.index.hasnans
        or not cell_type_annotation_df.columns.is_unique
    ):
        raise ValueError("Annotation IDs and column names must be unique and IDs must be non-missing.")
    missing_ids = observation_index[~observation_index.isin(cell_type_annotation_df.index)]
    if len(missing_ids):
        raise ValueError(f"Missing cell type annotations for NN observations: {missing_ids.tolist()}.")
    annotations = cell_type_annotation_df.reindex(observation_index)

    if annotation_col is not None:
        if annotation_col not in annotations.columns:
            raise ValueError(f"No `{annotation_col}` column found in cell type annotations.")
        labels = annotations[annotation_col]
        if labels.isna().any():
            raise ValueError("Cell type labels must be present for every NN observation.")
        try:
            cell_types = pd.unique(labels).tolist()
        except TypeError as error:
            raise ValueError("Cell type names must be non-empty strings.") from error
        if any(not isinstance(name, str) or not name.strip() for name in cell_types):
            raise ValueError("Cell type names must be non-empty strings.")
        cell_types.sort()
        coding = pd.get_dummies(pd.Categorical(labels, categories=cell_types), dtype=float)
        coding.index = observation_index
        coding.columns = pd.Index(cell_types)
    else:
        cell_types = annotations.columns.tolist()
        if not cell_types or any(not isinstance(name, str) or not name.strip() for name in cell_types):
            raise ValueError("Wide annotations must have non-empty string cell-type column names.")
        coding = annotations.apply(pd.to_numeric, errors="coerce")
        if any(pd.api.types.is_complex_dtype(dtype) for dtype in coding.dtypes):
            raise ValueError("Wide annotation values must be numeric, finite and non-negative real numbers.")
        values = coding.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Wide annotation values must be numeric, finite and non-negative.")
        coding = pd.DataFrame(values, index=observation_index, columns=cell_types)
        row_totals = coding.sum(axis=1).to_numpy(dtype=float)
        if not np.isfinite(row_totals).all() or (row_totals <= 0).any():
            raise ValueError("Every NN observation must have positive finite total annotation weight.")

    if value_col in cell_types or "others" in cell_types:
        raise ValueError(f"Cell type names cannot use reserved names `{value_col}` or `others`.")
    return coding


def _prepare_cell_type_composition_nt_score_data_from_scratch(
    ana_data: AnaData,
    NTScore_df: Optional[pd.DataFrame] = None,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    value_col: str = "Niche_NTScore",
    annotation_col: Optional[str] = "Cell_Type",
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]]:
    """Prepare custom or stored composition, then retain finite-score centers.

    Parameters
    ----------
    ana_data :
        AnaData, providing metadata, resolved NN sample paths and ``reverse``.
        Only NN files are required when scores and annotations are supplied.
        Omitted inputs use the corresponding AnaData lazy-loaded data.
        For custom annotations, metadata must retain the original NN order
        within each sample; weight matrices contain no observation IDs.
    NTScore_df :
        Optional[pd.DataFrame], external scores indexed by observation ID.
        If None, use ``ana_data.NT_score``. Supplied IDs may be in
        a different order or cover only part of metadata. Extra IDs are ignored
        silently; missing/non-finite/non-numeric scores exclude plotted centers.
    cell_type_annotation_df :
        Optional[pd.DataFrame], categorical labels or wide numeric coding.
        If None, warn and use stored composition through the AnaData preparation
        helper. Supplied annotations must cover all saved NN observations,
        including those without scores; extra IDs are ignored silently.
    value_col :
        str, score column in ``NTScore_df``, preserved in the returned table.
    annotation_col :
        Optional[str], label column; None selects wide numeric coding. Ignored
        when ``cell_type_annotation_df`` is None.

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]
        Composition and score tables with identical ordered finite-score IDs,
        plus a ``count`` table indexed by custom cell type. Custom counts use
        original coding only at retained anchors, not niche-composition sums.
        For stored composition, the count table is None; the violin wrapper
        loads resolution-specific counts, while KDE/histogram need no counts.
        Returns None with a warning for unavailable fallback inputs or when no
        finite-score centers remain.

    Raises
    ------
    ValueError
        For ambiguous IDs, incomplete annotations, inconsistent NN manifests,
        matrix dimensions or invalid weights.
    OSError
        If a referenced NN weight file cannot be read.

    Process logic
    -------------
    Resolve missing inputs independently. With no annotations, warn and
    delegate stored-composition preparation, including score alignment and
    reversal, without reading niche weights. Otherwise validate schemas and
    full annotation coverage. Filter metadata by sample, preserving its row
    order, and use those IDs for both axes of the saved sparse weight matrix.
    Coordinate files are not required or read for custom recomputation. The
    original within-sample NN metadata order is a caller requirement: a
    same-size reordered metadata table cannot be detected from the matrix.
    Divide annotation coding by row totals, then apply row-normalized NN
    weights, including self weights. Reassemble composition in metadata order. Only afterward
    align and filter scores, retaining unscored observations as neighbors.
    Reverse valid scores when requested, and sum raw custom coding at plotted
    centers for the count panel. Caller DataFrames are never changed. AnaData
    fallback properties may populate their normal lazy-loading caches.
    """

    if NTScore_df is not None and not isinstance(NTScore_df, pd.DataFrame):
        raise ValueError("`NTScore_df` must be a DataFrame or None.")
    if cell_type_annotation_df is None:
        warning("`cell_type_annotation_df` is None. Using cell type composition from AnaData.")
        prepared = _prepare_cell_type_composition_nt_score_data_from_anadata(
            ana_data, NTScore_df=NTScore_df, value_col=value_col,
        )
        if prepared is None:
            return None
        composition, scores = prepared
        if value_col in composition.columns:
            raise ValueError(f"Cell type names cannot use the score column name `{value_col}`.")
        return composition, scores, None

    if NTScore_df is None:
        NTScore_df = ana_data.NT_score
        if NTScore_df is None:
            warning("No NT score data found. Skip cell type composition from scratch.")
            return None
        if value_col not in NTScore_df.columns:
            warning(f"No `{value_col}` column found. Skip cell type composition from scratch.")
            return None

    metadata = ana_data.meta_data_df
    if (
        not metadata.index.is_unique
        or metadata.index.hasnans
        or not metadata.columns.is_unique
        or "Sample" not in metadata.columns
        or metadata["Sample"].isna().any()
        or metadata.empty
    ):
        raise ValueError("NN metadata must have unique, non-missing IDs and a non-missing `Sample` column.")
    if not isinstance(NTScore_df, pd.DataFrame) or value_col not in NTScore_df.columns:
        raise ValueError(f"`NTScore_df` must be a DataFrame containing `{value_col}`.")
    if not NTScore_df.index.is_unique or NTScore_df.index.hasnans or not NTScore_df.columns.is_unique:
        raise ValueError("NT-score IDs and column names must be unique and IDs must be non-missing.")

    coding = _prepare_scratch_cell_type_annotation_data(
        cell_type_annotation_df, metadata.index, annotation_col, value_col,
    )
    normalized_coding = coding.div(coding.sum(axis=1), axis=0)
    samples = ana_data.rel_params.get("Data")
    if not isinstance(samples, list) or not samples:
        raise ValueError("NN samples manifest must contain a non-empty `Data` list.")
    sample_names = []
    for sample in samples:
        if not isinstance(sample, dict) or not all(key in sample for key in ("Name", "NicheWeightMatrix")):
            raise ValueError("Each NN sample requires `Name` and `NicheWeightMatrix`.")
        if not isinstance(sample["NicheWeightMatrix"], (str, Path)):
            raise ValueError("NN niche-weight paths must be strings or Path objects.")
        sample_names.append(str(sample["Name"]))
    metadata_samples = metadata["Sample"].astype(str)
    if len(set(sample_names)) != len(sample_names) or set(sample_names) != set(metadata_samples):
        raise ValueError("NN manifest sample names must uniquely match metadata samples.")

    compositions = []
    for sample, sample_name in zip(samples, sample_names):
        ids = metadata.index[metadata_samples == sample_name]
        weights = load_npz(sample["NicheWeightMatrix"]).tocsr()
        if weights.shape != (len(ids), len(ids)):
            raise ValueError(f"Niche-weight matrix for NN sample `{sample_name}` must have shape {(len(ids), len(ids))}.")
        if np.iscomplexobj(weights.data) or not np.isfinite(weights.data).all() or (weights.data < 0).any():
            raise ValueError(f"Niche weights for NN sample `{sample_name}` must be finite and non-negative.")
        row_totals = np.asarray(weights.sum(axis=1)).ravel()
        if not np.isfinite(row_totals).all() or (row_totals <= 0).any():
            raise ValueError(f"Every niche-weight row for NN sample `{sample_name}` must have a positive finite total.")
        composition = calc_cell_type_composition(weights, normalized_coding.loc[ids].to_numpy(dtype=float))
        if issparse(composition):
            composition = composition.toarray()
        composition = np.asarray(composition)
        if (
            not np.isfinite(composition).all()
            or (composition < 0).any()
            or not np.allclose(composition.sum(axis=1), 1)
        ):
            raise ValueError(f"Computed composition for NN sample `{sample_name}` must be finite and sum to one per row.")
        compositions.append(pd.DataFrame(composition, index=ids, columns=coding.columns))

    composition_df = pd.concat(compositions).reindex(metadata.index)
    prepared = _clean_cell_type_composition_nt_score_data(
        composition_df, NTScore_df, value_col=value_col,
        plot_name="cell type composition from scratch",
    )
    if prepared is None:
        return None
    composition_df, scores = prepared
    if getattr(ana_data.options, "reverse", False):
        scores = 1 - scores
    counts = coding.loc[scores.index].sum(axis=0).to_frame(name="count")
    if not np.isfinite(counts["count"]).all():
        raise ValueError("Custom annotation count totals must be finite.")
    return composition_df, scores, counts


def plot_violin_cell_type_composition_along_NT_score_from_scratch(
    ana_data: AnaData,
    NTScore_df: Optional[pd.DataFrame] = None,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    value_col: str = "Niche_NTScore",
    annotation_col: Optional[str] = "Cell_Type",
    *,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: Optional[str] = None,
    top_density_name: Optional[str] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    cut: float = 0,
    max_violin_width: float = 0.35,
    violin_width_scale: Optional[Union[float, Dict[str, float]]] = None,
    show_violin_scale_bar: Optional[bool] = None,
    show_fill: bool = False,
    fill_alpha: float = 0.15,
    linewidth: float = 1.2,
    top_color: str = "0.3",
    figsize: Optional[Tuple[float, float]] = None,
    show_grid: bool = False,
    eps: float = 1e-12,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot custom composition violins using NN outputs and external DataFrames.

    All parameters after ``annotation_col`` are keyword-only. Supplied scores
    and annotations require only NN outputs. Omitted inputs independently use
    the corresponding AnaData data; omitted annotations emit a warning.
    Custom recomputation requires original within-sample NN metadata order,
    but does not require coordinate files.

    Parameters
    ----------
    ana_data :
        AnaData initialized with NN outputs. Supplies metadata, sample paths,
        reversal and output settings, plus stored data for omitted inputs.
    NTScore_df :
        Optional[pd.DataFrame], scores indexed by observation ID. Defaults to
        None, which uses ``ana_data.NT_score``. Extra IDs are ignored
        silently. Missing, non-numeric, NaN and infinite scores exclude plotted
        centers only; annotated observations remain available as neighbors.
    cell_type_annotation_df :
        Optional[pd.DataFrame], custom annotations indexed by observation ID.
        Defaults to None: warn and use ``ana_data.raw_cell_type_composition``
        with stored cell-type codes and resolution-specific anchor counts,
        just like the AnaData wrapper. Supplied annotations must cover all NN
        observations; extra IDs are ignored silently. Indices and columns must
        be unique and IDs must be non-missing.
    cell_type_order :
        Optional[List[str]], custom cell types to display in the given order.
        Defaults to ascending composition-weighted mean NT score. Omitted types
        remain in denominators unless ``renormalize_shown=True``.
    value_col :
        str, column in supplied or stored scores. Defaults to ``Niche_NTScore``.
    annotation_col :
        Optional[str], categorical label column. Defaults to ``Cell_Type``.
        If None, every annotation column contains non-negative finite counts
        or fractions for one cell type. Rows are normalized for niche
        composition; raw values are summed at retained anchors for count bars.
        Categorical counts are the number of retained anchors with each label.
        Ignored when ``cell_type_annotation_df`` is None.
    renormalize_shown :
        bool, normalize only displayed cell types. Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], custom cell-type colors.
    category_name :
        str, category-axis label. Defaults to ``Cell Type``.
    value_name :
        str, score-axis label. Defaults to ``Niche-level NT score``.
    count_name :
        Optional[str], count-panel label. If None, infer ``Number of cells`` or
        ``Number of spots`` from metadata. Wide coding counts retain the units
        of the supplied counts or fractions.
    top_density_name :
        Optional[str], aggregate-density label. If None, infer ``All cells`` or
        ``All spots`` from metadata.
    bw_method :
        Any, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, regular KDE grid size, plus exact per-type support endpoints.
        Defaults to 400 regular points.
    cut :
        float, finite non-negative KDE-bandwidth extension beyond each type's
        observed NT-score range. Defaults to 0: trim to scores at retained
        centers with positive niche composition for that type, after NN
        reconstruction or stored-composition fallback. Positive values use the
        weighted KDE bandwidth, with a Gaussian fallback for singleton/identical
        scores. Does not change composition denominators, top density or counts.
    max_violin_width :
        float, base half-width for a width scale of one. Defaults to 0.35.
    violin_width_scale :
        Optional[float or Dict[str, float]], finite multipliers >= 1 for custom
        cell types. Half-width is composition times ``max_violin_width`` times
        this scale. Missing keys default to one; row spacing stays fixed.
        Large scales can overlap or clip unless ``max_violin_width`` is reduced.
    show_violin_scale_bar :
        Optional[bool], display the scale axis between violin and count axes.
        If None, show it when any displayed scale differs from one. Labels are
        ``100 / violin_width_scale`` percent.
    show_fill :
        bool, fill violin outlines. Defaults to False.
    fill_alpha :
        float, fill transparency. Defaults to 0.15.
    linewidth :
        float, violin line width. Defaults to 1.2.
    top_color :
        str, aggregate-density color. Defaults to ``"0.3"``.
    figsize :
        Optional[Tuple[float, float]], figure size; None uses automatic sizing.
    show_grid :
        bool, display vertical guide grids. Defaults to False.
    eps :
        float, denominator offset for numerical stability. Defaults to 1e-12.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_top, ax_violin, ax_bar]``, or
        ``[ax_top, ax_violin, ax_scale, ax_bar]`` with scale bars. If
        ``ana_data.options.output`` is set, save the transparent
        ``cell_type_composition_along_NT_score_violin.pdf`` and return None.
        Also returns None with a warning when fallback data/counts are
        unavailable, no usable score centers or displayed types remain, or the
        100-displayed-type limit is exceeded.

    Raises
    ------
    ValueError
        For invalid or incomplete annotations, ambiguous IDs, invalid NN data
        or invalid ``cut``/violin-width controls.
    OSError
        If required NN weight files cannot be read.
    """

    prepared = _prepare_cell_type_composition_nt_score_data_from_scratch(
        ana_data, NTScore_df, cell_type_annotation_df, value_col, annotation_col,
    )
    if prepared is None:
        return None
    composition, scores, counts = prepared
    if counts is None:
        counts = _calculate_cell_type_count_bar_values_from_anadata(
            ana_data, cell_types=composition.columns.tolist(), valid_index=scores.index,
        )
        if counts is None:
            return None
    default_top_name, default_count_name = _cell_type_composition_entity_labels(ana_data)
    return plot_violin_cell_type_composition_along_NT_score(
        ct_composition_df=composition, NT_score_df=scores, cell_types_counts_df=counts,
        value_col=value_col, cell_type_order=cell_type_order,
        renormalize_shown=renormalize_shown, palette=palette,
        category_name=category_name, value_name=value_name,
        count_name=default_count_name if count_name is None else count_name,
        top_density_name=default_top_name if top_density_name is None else top_density_name,
        bw_method=bw_method, grid_size=grid_size, cut=cut, max_violin_width=max_violin_width,
        violin_width_scale=violin_width_scale, show_violin_scale_bar=show_violin_scale_bar,
        show_fill=show_fill, fill_alpha=fill_alpha, linewidth=linewidth, top_color=top_color,
        figsize=figsize, show_grid=show_grid, eps=eps, output_file_path=ana_data.options.output,
    )


def plot_kde_cell_type_composition_along_NT_score_from_scratch(
    ana_data: AnaData,
    NTScore_df: Optional[pd.DataFrame] = None,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    value_col: str = "Niche_NTScore",
    annotation_col: Optional[str] = "Cell_Type",
    *,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot custom composition KDE using NN outputs and external DataFrames.

    All parameters after ``annotation_col`` are keyword-only. Supplied inputs
    use only NN outputs; omitted inputs use the corresponding AnaData data.
    Omitted annotations emit a warning and bypass niche-weight recomputation.
    Custom recomputation requires original within-sample NN metadata order,
    but does not require coordinate files.

    Parameters
    ----------
    ana_data :
        AnaData initialized from NN outputs; supplies metadata, sample paths,
        reversal, output settings and stored data for omitted inputs.
    NTScore_df :
        Optional[pd.DataFrame], external scores indexed by observation ID.
        Defaults to None, which uses ``ana_data.NT_score``. Extra IDs are
        ignored silently; missing, non-numeric, NaN or infinite scores exclude
        plotted centers only, not annotated neighbors.
    cell_type_annotation_df :
        Optional[pd.DataFrame], custom categorical labels or wide coding.
        Defaults to None: warn and use ``ana_data.raw_cell_type_composition``
        and stored cell-type codes, just like the AnaData wrapper. Supplied
        annotations must cover all NN observations, including unscored
        neighbors. Extra IDs are ignored silently; IDs must be unique and
        non-missing and column names must be unique.
    cell_type_order :
        Optional[List[str]], display subset and order. Defaults to ascending
        composition-weighted mean NT score. Hidden types become gray ``others``
        when ``renormalize_shown=False``.
    value_col :
        str, column in supplied or stored scores. Defaults to ``Niche_NTScore``;
        also determines the score-axis label through the base plotting function.
    annotation_col :
        Optional[str], categorical label column, default ``Cell_Type``. If None,
        all columns are cell-type counts or fractions with finite non-negative
        values and positive row totals; rows are normalized before applying
        niche weights.
        Ignored when ``cell_type_annotation_df`` is None.
    renormalize_shown :
        bool, normalize among displayed types only, omitting ``others``.
        Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], colors for custom cell types.
        Auto-generated ``others`` overrides its palette entry with neutral gray.
    bw_method :
        Any, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, KDE evaluation-grid size. Defaults to 400.
    figsize :
        Optional[Tuple[float, float]], minimum figure size; None uses automatic
        sizing, including expansion for the right-side legend.
    eps :
        float, denominator offset. Defaults to 1e-12.
    kwargs :
        Additional artist arguments passed only to ``matplotlib.axes.Axes.stackplot``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and axis when ``ana_data.options.output`` is None. Otherwise
        save transparent ``cell_type_composition_along_NT_score_kde.pdf`` with
        tight bounds and return None. Also returns None with a warning when no
        usable centers or displayed types remain, fallback data are unavailable,
        or more than 100 types are selected.

    Raises
    ------
    ValueError
        For invalid annotations, ambiguous IDs or inconsistent NN data.
    OSError
        If required NN weight files cannot be read.
    """

    prepared = _prepare_cell_type_composition_nt_score_data_from_scratch(
        ana_data, NTScore_df, cell_type_annotation_df, value_col, annotation_col,
    )
    if prepared is None:
        return None
    composition, scores, _ = prepared
    return plot_kde_cell_type_composition_along_NT_score(
        ct_composition_df=composition, NT_score_df=scores, value_col=value_col,
        cell_type_order=cell_type_order, renormalize_shown=renormalize_shown,
        palette=palette, bw_method=bw_method, grid_size=grid_size,
        figsize=figsize, eps=eps, output_file_path=ana_data.options.output, **kwargs,
    )


def plot_hist_cell_type_composition_along_NT_score_from_scratch(
    ana_data: AnaData,
    NTScore_df: Optional[pd.DataFrame] = None,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    value_col: str = "Niche_NTScore",
    annotation_col: Optional[str] = "Cell_Type",
    *,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bins: Any = 20,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot custom composition histograms using NN outputs and external DataFrames.

    All parameters after ``annotation_col`` are keyword-only. Supplied inputs
    use only NN outputs; omitted inputs independently use AnaData data. Omitted
    annotations emit a warning and use stored composition without NN weights.
    Custom recomputation requires original within-sample NN metadata order,
    but does not require coordinate files.

    Parameters
    ----------
    ana_data :
        AnaData initialized from NN outputs; supplies metadata, sample paths,
        reversal, output settings and stored data for omitted inputs.
    NTScore_df :
        Optional[pd.DataFrame], external scores indexed by observation ID.
        Defaults to None, which uses ``ana_data.NT_score``. Extra IDs are
        ignored silently. Missing, non-numeric, NaN and infinite scores exclude
        plotted centers only; annotated neighbors remain in niche calculations.
    cell_type_annotation_df :
        Optional[pd.DataFrame], custom annotations covering all NN observations.
        Defaults to None: warn and use ``ana_data.raw_cell_type_composition``
        and stored cell-type codes, as in the AnaData wrapper. Supplied extra
        IDs are ignored silently; indices and columns must be unique and IDs
        must be non-missing. Annotations and scores may have different orders.
    cell_type_order :
        Optional[List[str]], custom cell types to display, in the requested
        order. Defaults to ascending composition-weighted mean NT score.
        Hidden types become gray ``others`` unless ``renormalize_shown=True``.
    value_col :
        str, column in supplied or stored scores, default ``Niche_NTScore``. The base
        function derives the score-axis label from this name.
    annotation_col :
        Optional[str], categorical label column, default ``Cell_Type``. None
        selects wide cell-type counts or fractions; all values must be finite
        and non-negative and every row must have positive total weight. Wide
        coding is row-normalized before calculating niche composition.
        Ignored when ``cell_type_annotation_df`` is None.
    renormalize_shown :
        bool, normalize only displayed types and do not add ``others``.
        Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], custom cell-type colors.
        Auto-generated ``others`` uses neutral gray, overriding its palette entry.
    bins :
        Any, bins passed to ``numpy.histogram_bin_edges``. Defaults to 20.
    figsize :
        Optional[Tuple[float, float]], minimum figure size. None uses automatic
        sizing; the figure expands as needed for the right-side legend.
    eps :
        float, denominator offset. Defaults to 1e-12.
    kwargs :
        Additional artist arguments passed only to ``matplotlib.axes.Axes.bar``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]
        Figure and axis when ``ana_data.options.output`` is None. Otherwise
        save transparent ``cell_type_composition_along_NT_score_hist.pdf`` with
        tight bounds and return None. Also returns None with a warning when
        centers or displayed types are unusable, fallback data are unavailable,
        more than 100 types are selected, or histogram bins cannot be constructed.

    Raises
    ------
    ValueError
        For invalid annotations, ambiguous IDs or inconsistent NN data.
    OSError
        If required NN weight files cannot be read.
    """

    prepared = _prepare_cell_type_composition_nt_score_data_from_scratch(
        ana_data, NTScore_df, cell_type_annotation_df, value_col, annotation_col,
    )
    if prepared is None:
        return None
    composition, scores, _ = prepared
    return plot_hist_cell_type_composition_along_NT_score(
        ct_composition_df=composition, NT_score_df=scores, value_col=value_col,
        cell_type_order=cell_type_order, renormalize_shown=renormalize_shown,
        palette=palette, bins=bins, figsize=figsize, eps=eps,
        output_file_path=ana_data.options.output, **kwargs,
    )


def plot_cell_type_along_NT_score(ana_data: AnaData) -> None:
    """Plot all visualization of cell type along NT score.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None."""

    prepared_data = _prepare_cell_type_composition_nt_score_data_from_anadata(ana_data=ana_data)
    if prepared_data is None:
        return None
    ct_composition_df, NT_score_df = prepared_data
    cell_types = ct_composition_df.columns.tolist()
    top_density_name, count_name = _cell_type_composition_entity_labels(ana_data=ana_data)
    cell_types_counts_df = _calculate_cell_type_count_bar_values_from_anadata(
        ana_data=ana_data,
        cell_types=cell_types,
        valid_index=NT_score_df.index,
    )
    if cell_types_counts_df is not None:
        plot_violin_cell_type_composition_along_NT_score(
            ct_composition_df=ct_composition_df,
            NT_score_df=NT_score_df,
            cell_types_counts_df=cell_types_counts_df,
            count_name=count_name,
            top_density_name=top_density_name,
            output_file_path=ana_data.options.output,
        )
    plot_kde_cell_type_composition_along_NT_score(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        output_file_path=ana_data.options.output,
    )
    plot_hist_cell_type_composition_along_NT_score(
        ct_composition_df=ct_composition_df,
        NT_score_df=NT_score_df,
        output_file_path=ana_data.options.output,
    )


def plot_cell_type_loading_in_niche_clusters(
    cell_type_dis_df: pd.DataFrame, output_file_path: Optional[Union[str, Path]] = None
) -> Optional[sns.FacetGrid]:
    """Plot cell type loading in each niche cluster.

    Parameters
    ----------
    cell_type_dis_df :
        pd.DataFrame, the cell type distribution in each niche cluster.
    output_file_path :
        Optional[Union[str, Path]], the output directory.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    if cell_type_dis_df.shape[0] > 50:
        warning(
            "More than 50 cell types detected; skipping niche-cluster loading plot."
        )
        return None

    data_df = deepcopy(cell_type_dis_df)
    cell_type = data_df.columns
    data_df["cluster"] = data_df.index
    cell_type_dis_melt_df = pd.melt(
        data_df,
        id_vars="cluster",  # type: ignore
        var_name="Cell type",
        value_vars=cell_type,  # type: ignore
        value_name="Number",
    )
    # g = sns.catplot(..., kind="bar", x="Number", y="Cell type", col="cluster", ...)
    g = sns.catplot(
        cell_type_dis_melt_df,
        kind="bar",
        x="Number",
        y="Cell type",
        col="cluster",
        height=2 + len(cell_type) / 6,
        aspect=0.5,
    )  # type: ignore
    g.add_legend()
    g.tight_layout()
    g.set_xticklabels(rotation="vertical")
    if output_file_path is not None:
        g.savefig(f"{output_file_path}/cell_type_loading_in_niche_clusters.pdf", transparent=True)
        return None
    else:
        return g


def plot_cell_type_loading_in_niche_clusters_from_anadata(ana_data: AnaData) -> Optional[sns.FacetGrid]:
    """Plot cell type loading in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type loading in niche clusters.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    nc_order = cal_nc_order_from_anadata(ana_data=ana_data)
    cell_type_dis_df = cell_type_dis_df.loc[nc_order]

    return plot_cell_type_loading_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )


def plot_cell_type_com_in_niche_clusters(
    cell_type_dis_df: pd.DataFrame, output_file_path: Optional[Union[str, Path]] = None
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot cell type composition in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_type_dis_df :
        pd.DataFrame, the cell type distribution in each niche cluster.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]"""

    fig, ax = plt.subplots(figsize=(2 + cell_type_dis_df.shape[1] / 3, 1 + cell_type_dis_df.shape[0] / 5))
    sns.heatmap(cell_type_dis_df.apply(lambda x: x / x.sum(), axis=1), ax=ax)
    ax.set_xlabel("Cell Type")
    ax.set_ylabel("Niche Cluster")
    fig.tight_layout()
    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/cell_type_composition_in_niche_clusters.pdf", transparent=True)
        plt.close(fig)
        return None
    else:
        return fig, ax


def plot_cell_type_com_in_niche_clusters_from_anadata(ana_data: AnaData) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot cell type composition in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type composition in niche clusters visualization.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    nc_order = cal_nc_order_from_anadata(ana_data=ana_data)
    # cell type distribution dataframe
    cell_type_dis_df = cell_type_dis_df.loc[nc_order]

    return plot_cell_type_com_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )


def plot_cell_type_dis_across_niche_cluster(
    cell_type_dis_df: pd.DataFrame, output_file_path: Optional[Union[str, Path]] = None
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot cell type distribution across niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_type_dis_df :
        pd.DataFrame, the cell type distribution in each niche cluster.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]"""

    fig, ax = plt.subplots(figsize=(2 + cell_type_dis_df.shape[1] / 3, 1 + cell_type_dis_df.shape[0] / 5))
    sns.heatmap(cell_type_dis_df.apply(lambda x: x / x.sum(), axis=0), ax=ax)
    ax.set_xlabel("Cell Type")
    ax.set_ylabel("Niche Cluster")
    fig.tight_layout()
    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/cell_type_dis_across_niche_cluster.pdf", transparent=True)
        plt.close(fig)
        return None
    else:
        return fig, ax


def plot_cell_type_dis_across_niche_cluster_from_anadata(ana_data: AnaData) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot cell type distribution across niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type distribution across niche cluster.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    nc_order = cal_nc_order_from_anadata(ana_data=ana_data)
    # cell type distribution dataframe
    cell_type_dis_df = cell_type_dis_df.loc[nc_order]

    return plot_cell_type_dis_across_niche_cluster(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )


def _aligned_to_ids(table: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    """Restrict a table to the given IDs, skipping the realignment when it already matches.

    Parameters
    ----------
    table :
        pd.DataFrame, observation-ID-indexed table to align.
    ids :
        pd.Index, the IDs to align to, in the wanted order.

    Returns
    -------
    pd.DataFrame
        ``table.reindex(ids)``, or ``table`` itself when its index is already
        exactly ``ids``. The result is read-only by contract, as it may be the
        caller's own table rather than a copy.

    Process logic
    -------------
    ``reindex`` copies the whole table even when it changes nothing, which on a
    large dataset costs far more than comparing the two indices first. The
    comparison is skipped outright when the lengths differ.
    """

    return table if len(table.index) == len(ids) and ids.equals(table.index) else table.reindex(ids)


def _coerced_float_matrix(table: pd.DataFrame, name: str) -> np.ndarray:
    """Return a table of abundances or weights as a float64 matrix.

    Parameters
    ----------
    table :
        pd.DataFrame, the numeric table to convert. Missing entries become
        ``np.nan``; the caller decides whether those are tolerated.
    name :
        str, how the table is called in the error message.

    Returns
    -------
    np.ndarray
        Two-dimensional float64 array holding the table values in table order.

    Raises
    ------
    ValueError
        When any column holds complex numbers, which are not real abundances.

    Process logic
    -------------
    Columns that are already numeric are handed to NumPy directly, because a
    ``pd.to_numeric`` pass copies every column and fragments the block manager,
    which then costs far more in the matrix product than the coercion itself.
    Object or string columns still go through ``pd.to_numeric``, so unparsable
    entries become ``np.nan`` and are rejected by the caller's finiteness check.
    The input is never modified.
    """

    dtypes = list(table.dtypes)
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in dtypes):
        raise ValueError(f"{name} must be finite non-negative real numbers.")
    numeric = table if all(pd.api.types.is_numeric_dtype(dtype) for dtype in dtypes) \
        else table.apply(pd.to_numeric, errors="coerce")
    return numeric.to_numpy(dtype=float, na_value=np.nan)


def _check_non_negative_abundances(values: np.ndarray, name: str) -> None:
    """Reject non-finite or negative entries in a weight or abundance matrix.

    Parameters
    ----------
    values :
        np.ndarray, float matrix to validate.
    name :
        str, how the matrix is called in the error message.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        When any entry is missing, infinite or negative.
    """

    if values.size and not (values.min() >= 0 and np.isfinite(values.max())):
        raise ValueError(f"{name} must be finite non-negative real numbers.")


def _prepare_cluster_weights(
    niche_cluster_assign_df: pd.DataFrame,
    ids: pd.Index,
) -> Tuple[pd.Index, np.ndarray]:
    """Align membership weights to the given anchors and drop unassigned ones.

    Parameters
    ----------
    niche_cluster_assign_df :
        pd.DataFrame, observation-ID-indexed non-negative membership weights,
        with one column per niche cluster.
    ids :
        pd.Index, the anchor IDs to align to, in the wanted order. IDs absent
        from the weights are treated as unassigned and dropped.

    Returns
    -------
    Tuple[pd.Index, np.ndarray]
        The retained anchor IDs and their weights as a float64 matrix.

    Raises
    ------
    ValueError
        For non-finite, negative, complex or non-numeric weights on a retained anchor.

    Process logic
    -------------
    Anchors missing from the weights, and anchors whose weights are missing in
    every cluster, are unassigned and silently dropped; an anchor missing a
    weight in only some clusters is invalid and raises. Zero-weight anchors are
    kept here, so that the caller validates its own table against them before
    dropping them. Inputs are never modified.
    """

    weights = _aligned_to_ids(niche_cluster_assign_df, ids)
    assigned = ~weights.isna().all(axis=1).to_numpy()
    values = _coerced_float_matrix(weights, "niche-cluster weights")
    if not assigned.all():  # skip the copy when every anchor is assigned, as is usual
        ids, values = ids[assigned], values[assigned]
    _check_non_negative_abundances(values, "niche-cluster weights")
    return ids, values


def _cluster_abundance_frame(
    values: np.ndarray,
    niche_cluster_assign_df: pd.DataFrame,
    columns: pd.Index,
) -> pd.DataFrame:
    """Wrap an aggregated cluster-by-cell-type matrix in a named DataFrame.

    Parameters
    ----------
    values :
        np.ndarray, the aggregated abundances (niche clusters x cell types).
    niche_cluster_assign_df :
        pd.DataFrame, the membership weights the cluster names come from.
    columns :
        pd.Index, the cell type names.

    Returns
    -------
    pd.DataFrame
        The abundances with original cluster and cell-type names.

    Raises
    ------
    ValueError
        When any aggregated abundance is not finite.
    """

    if not np.isfinite(values).all():
        raise ValueError("Aggregated cell-type abundance must be finite.")
    return pd.DataFrame(values, index=niche_cluster_assign_df.columns.copy(), columns=columns.copy())


def _cell_type_distribution_from_assignments(
    niche_cluster_assign_df: pd.DataFrame,
    coding_df: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """Aggregate aligned anchor annotations with hard or soft cluster weights.

    Parameters
    ----------
    niche_cluster_assign_df :
        pd.DataFrame, observation-ID-indexed non-negative membership weights,
        with one column per niche cluster. Entirely missing or zero-weight rows
        are unassigned and ignored. Partially missing/invalid weights raise.
    coding_df :
        pd.DataFrame, finite non-negative annotation coding indexed by anchor
        ID, with cell types as columns. Values retain their count/fraction units.

    Returns
    -------
    None or pd.DataFrame
        ``membership.T @ coding`` with original cluster and cell-type names.
        Warn and return None when no common assigned anchors remain.

    Raises
    ------
    ValueError
        For ambiguous IDs/columns or non-finite, negative or non-numeric values.

    Process logic
    -------------
    Align the two tables by ID in coding order, ignoring extra IDs silently.
    Remove unassigned anchors, then multiply without normalizing either input.
    Thus categorical labels count anchors and wide annotations retain supplied
    abundances; no NT scores, niche-weight matrices or coordinates are used.
    Inputs are never modified.
    """

    for name, table in [("niche-cluster assignments", niche_cluster_assign_df), ("annotation coding", coding_df)]:
        if not isinstance(table, pd.DataFrame):
            raise ValueError(f"{name} must be a DataFrame.")
        if not table.index.is_unique or table.index.hasnans or not table.columns.is_unique or table.columns.hasnans:
            raise ValueError(f"{name} must have unique, non-missing IDs and column names.")
    ids = coding_df.index[coding_df.index.isin(niche_cluster_assign_df.index)]
    ids, weight_values = _prepare_cluster_weights(niche_cluster_assign_df, ids)
    coding_values = _coerced_float_matrix(_aligned_to_ids(coding_df, ids), "annotation coding")
    _check_non_negative_abundances(coding_values, "annotation coding")
    assigned = weight_values.sum(axis=1) > 0
    if not assigned.all():  # skip the copy when every anchor carries weight, as is usual
        weight_values, coding_values = weight_values[assigned], coding_values[assigned]
    if weight_values.shape[0] == 0 or weight_values.shape[1] == 0 or coding_values.shape[1] == 0:
        warning("No common assigned observations. Skip cell type enrichment visualization.")
        return None
    # Both operands stay C-contiguous this way, which keeps BLAS off its strided fallback path and
    # is several times faster than the literal `weights.T @ coding` for the same sums.
    values = (coding_values.T @ weight_values).T
    return _cluster_abundance_frame(values, niche_cluster_assign_df, coding_df.columns)


def _cell_type_distribution_from_labels(
    niche_cluster_assign_df: pd.DataFrame,
    labels: pd.Series,
    cell_types: List[str],
) -> Optional[pd.DataFrame]:
    """Aggregate hard or soft cluster weights per categorical cell type label.

    Parameters
    ----------
    niche_cluster_assign_df :
        pd.DataFrame, observation-ID-indexed non-negative membership weights,
        with one column per niche cluster. Entirely missing or zero-weight rows
        are unassigned and ignored. Partially missing/invalid weights raise.
    labels :
        pd.Series, categorical cell type label per anchor ID. IDs absent from
        the weights are unassigned and dropped, so the caller need not align them.
    cell_types :
        List[str], the cell types to count, in the wanted column order. Labels
        outside this list, and missing labels, count towards no cell type.

    Returns
    -------
    None or pd.DataFrame
        One-hot-equivalent ``membership.T @ coding`` with original cluster names
        and ``cell_types`` as columns. Warn and return None when no assigned
        anchor or no cell type remains.

    Raises
    ------
    ValueError
        For ambiguous IDs/columns or non-finite, negative or non-numeric weights.

    Process logic
    -------------
    This is the categorical equivalent of ``_cell_type_distribution_from_assignments``
    and returns the same abundances, but one ``np.bincount`` per niche cluster
    replaces the anchors-by-cell-types one-hot matrix and its matrix product.
    That drops the cost from O(anchors x clusters x cell types) to
    O(anchors x clusters) and never materializes the one-hot matrix, which on a
    large dataset with many cell types is the single largest allocation.
    Weights are not normalized, so each anchor contributes its membership to
    its own label only. Inputs are never modified.
    """

    if not isinstance(niche_cluster_assign_df, pd.DataFrame):
        raise ValueError("niche-cluster assignments must be a DataFrame.")
    if not niche_cluster_assign_df.index.is_unique or niche_cluster_assign_df.index.hasnans \
            or not niche_cluster_assign_df.columns.is_unique or niche_cluster_assign_df.columns.hasnans:
        raise ValueError("niche-cluster assignments must have unique, non-missing IDs and column names.")
    columns = pd.Index(cell_types)
    if not columns.is_unique or columns.hasnans:
        raise ValueError("annotation coding must have unique, non-missing IDs and column names.")

    ids, weight_values = _prepare_cluster_weights(niche_cluster_assign_df, labels.index)
    codes = pd.Categorical(labels.reindex(ids), categories=cell_types).codes.astype(np.intp, copy=False)
    assigned = weight_values.sum(axis=1) > 0
    if not assigned.all():  # skip the copy when every anchor carries weight, as is usual
        codes, weight_values = codes[assigned], weight_values[assigned]
    if weight_values.shape[0] == 0 or weight_values.shape[1] == 0 or len(columns) == 0:
        warning("No common assigned observations. Skip cell type enrichment visualization.")
        return None

    known = codes >= 0  # a label outside `cell_types` is an all-zero one-hot row, contributing nothing
    if not known.all():
        codes, weight_values = codes[known], weight_values[known]
    values = np.empty((weight_values.shape[1], len(columns)))
    for cluster in range(values.shape[0]):
        values[cluster] = np.bincount(codes, weights=weight_values[:, cluster], minlength=len(columns))
    return _cluster_abundance_frame(values, niche_cluster_assign_df, columns)


def _cal_cell_type_dis_in_niche_clusters(
    ana_data: AnaData,
    cell_ids: Optional[pd.Index] = None,
    *,
    niche_cluster_assign_df: Optional[pd.DataFrame] = None,
) -> Optional[pd.DataFrame]:
    """Calculate the cell type distribution in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_ids :
        Optional[pd.Index], only count these cells (spots). Defaults to all cells.
    niche_cluster_assign_df :
        Optional[pd.DataFrame], external anchor-level cluster weights. None
        loads ``ana_data.cell_level_niche_cluster_assign``.

    Returns
    -------
    None or pd.DataFrame
        Cell type distribution matrix with niche clusters as rows and cell types
        as columns. Returns None when niche-cluster assignments, cell-type codes
        or selected cells are unavailable.

    Raises
    ------
    ValueError
        For ambiguous IDs, missing coding columns or invalid coding/weights.

    Process logic
    -------------
    Select metadata anchors by ID, then encode cell labels using stored codes.
    Spot-level metadata (``Spot_ID``) or metadata without ``Cell_Type`` uses
    ``cell_type_coding_df`` instead. Multiply aligned cluster memberships by
    coding, preserving cluster names and raw annotation units. Unassigned
    anchors are ignored. Missing stored inputs warn and return None; ambiguous
    IDs or invalid coding/weights raise ValueError. Inputs are not modified.
    """

    assignments = ana_data.cell_level_niche_cluster_assign if niche_cluster_assign_df is None else niche_cluster_assign_df
    if assignments is None:
        warning("No niche cluster assign data found.")
        return None
    if not isinstance(assignments, pd.DataFrame):
        raise ValueError("Niche-cluster assignments must be a DataFrame.")
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found.")
        return None

    metadata = ana_data.meta_data_df
    if not metadata.index.is_unique or metadata.index.hasnans:
        raise ValueError("Metadata observation IDs must be unique and non-missing.")
    # Select IDs rather than rows: only the index and `Cell_Type` are used, so copying every
    # metadata column is wasted work on a large dataset.
    if metadata.index.equals(assignments.index):
        selected = metadata.index
    else:
        selected = metadata.index[metadata.index.isin(assignments.index)]
    if cell_ids is not None:
        selected = selected[selected.isin(cell_ids)]
    if len(selected) == 0:
        warning("No cell found.")
        return None

    cell_types = ana_data.cell_type_codes["Cell_Type"].tolist()
    if metadata.index.name == "Spot_ID" or "Cell_Type" not in metadata.columns:
        try:
            coding = getattr(ana_data, "cell_type_coding_df", None)
        except OSError:
            coding = None
        if coding is None:
            warning("No cell type coding found. Skip cell type distribution in niche clusters.")
            return None
        missing = [name for name in cell_types if name not in coding.columns]
        if missing:
            raise ValueError(f"Cell type coding is missing columns: {missing}.")
        if not coding.index.is_unique or not coding.columns.is_unique:
            raise ValueError("Cell type coding IDs and column names must be unique.")
        coding = coding.reindex(index=selected, columns=cell_types)
        return _cell_type_distribution_from_assignments(assignments, coding)
    labels = metadata["Cell_Type"] if len(selected) == len(metadata) else metadata["Cell_Type"].reindex(selected)
    return _cell_type_distribution_from_labels(assignments, labels, cell_types)


def _prepare_cell_type_enrichment_from_scratch(
    ana_data: AnaData,
    cell_type_annotation_df: Optional[pd.DataFrame],
    niche_cluster_assign_df: Optional[pd.DataFrame],
    annotation_col: Optional[str],
) -> Optional[pd.DataFrame]:
    """Prepare anchor-level enrichment abundances from independent custom inputs.

    Parameters
    ----------
    ana_data :
        AnaData, source of metadata and any omitted assignments/annotations.
    cell_type_annotation_df :
        Optional[pd.DataFrame], categorical annotations or wide counts/fractions
        indexed by observation ID. None warns and uses stored annotations.
    niche_cluster_assign_df :
        Optional[pd.DataFrame], hard/soft cluster weights indexed by observation
        ID. None uses ``ana_data.cell_level_niche_cluster_assign``.
    annotation_col :
        Optional[str], categorical column; None selects wide numeric coding.

    Returns
    -------
    None or pd.DataFrame
        Cluster-by-cell-type abundances. Warn and return None for missing
        assignments or when metadata, annotations and assigned IDs do not overlap.

    Raises
    ------
    ValueError
        For duplicate/missing IDs, invalid annotations or invalid membership weights.

    Process logic
    -------------
    Resolve the two optional inputs independently. Custom annotations use only
    IDs shared with metadata and assignments; extra IDs are ignored silently.
    Validate and encode those annotations, then aggregate anchor coding with
    membership weights. Do not compute neighborhood composition, load NT scores
    or require NN weights/coordinates. Caller tables are not modified.
    """

    assignments = ana_data.cell_level_niche_cluster_assign if niche_cluster_assign_df is None else niche_cluster_assign_df
    if assignments is None:
        warning("No niche cluster assign data found. Skip cell type enrichment from scratch.")
        return None
    if not isinstance(assignments, pd.DataFrame):
        raise ValueError("Niche-cluster assignments must be a DataFrame.")
    if cell_type_annotation_df is None:
        warning("`cell_type_annotation_df` is None. Using cell type annotations from AnaData.")
        return _cal_cell_type_dis_in_niche_clusters(ana_data, niche_cluster_assign_df=assignments)
    metadata = ana_data.meta_data_df
    for name, table in [("Metadata", metadata), ("Assignments", assignments), ("Annotations", cell_type_annotation_df)]:
        if not isinstance(table, pd.DataFrame):
            raise ValueError(f"{name} must be a DataFrame.")
        if not table.index.is_unique or table.index.hasnans or not table.columns.is_unique:
            raise ValueError(f"{name} IDs and columns must be unique; IDs must be non-missing.")
    ids = metadata.index[metadata.index.isin(assignments.index) & metadata.index.isin(cell_type_annotation_df.index)]
    if len(ids) == 0:
        warning("No common observations. Skip cell type enrichment from scratch.")
        return None
    coding = _prepare_scratch_cell_type_annotation_data(cell_type_annotation_df, ids, annotation_col, "Niche_NTScore")
    return _cell_type_distribution_from_assignments(assignments, coding)


def _merge_cell_type_enrichment_plot_data(
    cell_type_dis_df: pd.DataFrame,
    background_dis_df: Optional[pd.DataFrame],
    cell_type_merge_dict: Dict[str, List[str]],
    cell_type_order: Optional[List[str]],
) -> Optional[Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str]]]:
    """Merge abundances in foreground and background before enrichment normalization.

    Parameters
    ----------
    cell_type_dis_df :
        pd.DataFrame, cluster-by-original-cell-type abundances.
    background_dis_df :
        Optional[pd.DataFrame], background abundances in the same original
        cell-type schema. It must cover all foreground cell-type columns.
    cell_type_merge_dict :
        Dict[str, List[str]], disjoint new groups mapped to original names.
    cell_type_order :
        Optional[List[str]], displayed new groups in exact order. None follows
        mapping order. Unmapped original types cannot be selected for display.

    Returns
    -------
    None or Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str]]
        Merged foreground, optional merged background and display order. Hidden
        unmapped types remain in both tables to preserve denominators and sizes.
        Warn and return None when no usable groups/displayed groups remain.

    Raises
    ------
    ValueError
        For duplicate columns, invalid merge mappings or incomplete backgrounds.

    Process logic
    -------------
    Validate the mapping once against original columns. Coerce abundances to
    non-negative finite numbers, sum source columns before normalization in
    both tables and retain unmapped columns unchanged. Never sum log2 fold
    changes: the ratio must be recalculated from merged abundances. Zero groups
    in a sample remain eligible when positive in the dataset background.
    Inputs and mapping are not modified.
    """

    if not cell_type_dis_df.columns.is_unique:
        raise ValueError("Cell type distribution columns must be unique.")
    validated = _validate_cell_type_merge_dict(
        cell_type_dis_df.columns.tolist(), cell_type_merge_dict, "cell type enrichment visualization",
    )
    if validated is None:
        return None
    groups, unmapped = validated
    shown = select_and_order(list(groups), order=cell_type_order, item_name="merged cell type")
    if not shown:
        warning("No merged cell types to show. Skip cell type enrichment visualization.")
        return None
    merged_tables = []
    for table in [cell_type_dis_df, background_dis_df]:
        if table is None:
            merged_tables.append(None)
            continue
        if not table.columns.is_unique:
            raise ValueError("Cell type distribution columns must be unique.")
        missing = [name for name in cell_type_dis_df.columns if name not in table.columns]
        if missing:
            raise ValueError(f"Background distribution is missing source cell types: {missing}.")
        numeric = table.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], 0).fillna(0).clip(lower=0)
        merged = pd.DataFrame({group: numeric[members].sum(axis=1) for group, members in groups.items()}, index=table.index)
        merged_tables.append(pd.concat([merged, numeric[unmapped]], axis=1))
    return merged_tables[0], merged_tables[1], shown


def _cal_cell_type_enrichment(
    cell_type_dis_df: pd.DataFrame,
    background_dis_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    niche_cluster_order: Optional[List[str]] = None,
) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
    """Calculate the log2 cell type enrichment of each niche cluster against a background.

    The enrichment of a cell type in a niche cluster is its composition in that niche cluster
    divided by its composition in the background, so 0 (in log2) means as abundant as expected.
    The background always covers all cell types and all niche clusters, so selecting a subset for
    the figure does not change the enrichment values.

    Parameters
    ----------
    cell_type_dis_df :
        pd.DataFrame, the cell type distribution (niche clusters x cell types).
    background_dis_df :
        Optional[pd.DataFrame], the cell type distribution the background composition is
        calculated from. Defaults to ``cell_type_dis_df`` itself.
    cell_type_order :
        Optional[List[str]], cell types to keep, in the wanted order. Defaults to all cell types.
    niche_cluster_order :
        Optional[List[str]], niche clusters to keep, in the wanted order. Defaults to all niche clusters.
        Empty clusters outside this selection are dropped silently.

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.Series]. The log2 fold change against the background
    (niche clusters x cell types) and the fraction of the data assigned to each niche cluster.

    Process logic
    -------------
    Input distributions are coerced to non-negative numeric values. Empty niche
    clusters are dropped. The background composition is computed from
    ``background_dis_df`` when supplied, otherwise from the same distribution
    table. Niche-cluster compositions are divided by background composition and
    log2-transformed; cell types or clusters are then filtered and ordered for
    plotting."""

    data_df = cell_type_dis_df.apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    background_df = data_df if background_dis_df is None else \
        background_dis_df.apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    background_df = background_df[[cell_type for cell_type in data_df.columns if cell_type in background_df.columns]]
    if data_df.shape[1] == 0 or background_df.to_numpy().sum() <= 0:
        warning("No positive cell type distribution values found. Skip cell type enrichment visualization.")
        return None

    cluster_size = data_df.sum(axis=1)
    if (cluster_size <= 0).any():
        empty_clusters = cluster_size[cluster_size <= 0].index
        if niche_cluster_order is not None:
            empty_clusters = empty_clusters[empty_clusters.isin(niche_cluster_order)]
        if len(empty_clusters) > 0:
            warning(f"Empty niche cluster(s) detected: {list(empty_clusters)}. They are dropped.")
        data_df = data_df.loc[cluster_size > 0]
    if data_df.shape[0] == 0:
        warning("No niche cluster left. Skip cell type enrichment visualization.")
        return None

    background = background_df.sum(axis=0) / background_df.to_numpy().sum()  # background cell type composition
    valid_cell_types = background[background > 0].index.tolist()
    if len(valid_cell_types) == 0:
        warning("No positive cell type composition values found. Skip cell type enrichment visualization.")
        return None

    composition_df = data_df[valid_cell_types].div(data_df[valid_cell_types].sum(axis=1), axis=0)
    with np.errstate(divide="ignore"):  # cell types missing from a niche cluster give -inf
        log2_fold_change_df = np.log2(composition_df.div(background[valid_cell_types], axis=1))

    shown_cell_types = select_and_order(items=valid_cell_types, order=cell_type_order, item_name="cell type")
    shown_niche_clusters = select_and_order(
        items=log2_fold_change_df.index.tolist(), order=niche_cluster_order, item_name="niche cluster"
    )
    if len(shown_cell_types) == 0 or len(shown_niche_clusters) == 0:
        warning("Nothing to show. Skip cell type enrichment visualization.")
        return None

    return log2_fold_change_df.loc[shown_niche_clusters, shown_cell_types], cluster_size / cluster_size.sum()


def _format_cell_type_enrichment_log2fc(log2_fold_change: float) -> str:
    """Format a log2 fold change for heatmap cell annotations.

    Parameters
    ----------
    log2_fold_change :
        float, enrichment value for one niche-cluster/cell-type pair.

    Returns
    -------
    str
        One-decimal string for finite values, or ``"-inf"`` for non-finite
        values.

    Process logic
    -------------
    Non-finite values occur when a cell type has zero composition in a niche
    cluster after background normalization. These are displayed explicitly as
    ``-inf`` instead of being rounded."""

    if not np.isfinite(log2_fold_change):
        return "-inf"
    return f"{log2_fold_change:.1f}"


def _format_niche_cluster_enrichment_labels(
    niche_clusters: List[str],
    cluster_fraction: pd.Series,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    show_cluster_size: bool = True,
) -> List[str]:
    """Build displayed row labels for niche-cluster enrichment heatmaps.

    Parameters
    ----------
    niche_clusters :
        List[str], niche-cluster identifiers in display order.
    cluster_fraction :
        pd.Series, fraction of total abundance assigned to each niche cluster.
    niche_cluster_names :
        Optional[Dict[str, str]], optional user-facing aliases keyed by cluster
        identifier.
    show_cluster_size :
        bool, whether to append cluster fractions to labels.

    Returns
    -------
    List[str]
        Formatted labels aligned to ``niche_clusters``.

    Process logic
    -------------
    Numeric suffixes are shortened to ``NC{suffix}``. Optional aliases are
    appended after the short label. When requested, cluster fractions are shown
    as percentages in parentheses."""

    labels = []
    for niche_cluster in niche_clusters:
        suffix = str(niche_cluster).split("_")[-1]
        label = f"NC{suffix}" if suffix.isdigit() else str(niche_cluster)
        if niche_cluster_names is not None and niche_cluster in niche_cluster_names:
            label = f"{label} {niche_cluster_names[niche_cluster]}"
        if show_cluster_size:
            label = f"{label}  ({cluster_fraction[niche_cluster]:.0%})"
        labels.append(label)
    return labels


def _fit_cell_type_enrichment_figure(fig: plt.Figure) -> None:
    """Expand an automatically sized enrichment canvas to contain rendered text.

    Parameters
    ----------
    fig :
        matplotlib.figure.Figure, completed heatmap/colorbar figure with all
        titles, annotations and tick labels already attached.

    Returns
    -------
    None
        Update canvas size and axes positions in place; never shrink it.

    Process logic
    -------------
    Measure real font extents rather than estimated glyph widths, through the
    renderer ``get_tightbbox`` obtains itself; no separate full draw is needed.
    Add only missing outside margins and translate the axes in physical inches,
    retaining square heatmap cells and font sizes. This handles long headers
    and colorbars wider than a one-/two-column merged heatmap. Explicit caller
    figure sizes do not use this adjustment.
    """

    labels = [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label) if label.get_text()]
    # Matplotlib's layout-only axis bounds can omit the full horizontal label width.
    bounds = fig.get_tightbbox(bbox_extra_artists=fig.get_default_bbox_extra_artists() + labels)
    width, height = fig.get_size_inches()
    left, bottom = max(0, .05 - bounds.x0), max(0, .05 - bounds.y0)
    right, top = max(0, bounds.x1 + .05 - width), max(0, bounds.y1 + .05 - height)
    if left + bottom + right + top == 0:
        return
    positions = [ax.get_position().bounds for ax in fig.axes]
    new_width, new_height = width + left + right, height + bottom + top
    fig.set_size_inches(new_width, new_height)
    for ax, (x, y, w, h) in zip(fig.axes, positions):
        ax.set_position([(x * width + left) / new_width, (y * height + bottom) / new_height,
                         w * width / new_width, h * height / new_height])


def _relative_luminance(colors: np.ndarray) -> np.ndarray:
    """Calculate the W3C relative luminance of each of a sequence of colors.

    Parameters
    ----------
    colors :
        np.ndarray, RGB(A) colors as an (n, 3) or (n, 4) array, e.g. the face
        colors of a heatmap mesh.

    Returns
    -------
    np.ndarray
        One luminance in [0, 1] per color, in input order.

    Process logic
    -------------
    This is the W3C formula that seaborn applies when it decides whether a
    heatmap cell needs dark or light text. It is reimplemented here, rather
    than imported from ``seaborn.utils``, because that helper is not part of
    seaborn's public API and seaborn is an unpinned optional dependency, so
    importing it would risk breaking this whole module on a seaborn update.
    """

    rgb = mpl.colors.to_rgba_array(colors)[:, :3]
    rgb = np.where(rgb <= .03928, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return rgb.dot([.2126, .7152, .0722])


def _cell_type_enrichment_layout(
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    subtitle: str,
    cbar_label: str,
    title_fontsize: float,
    subtitle_fontsize: float,
    cell_size: Optional[float] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Place square heatmap cells, the tick labels and the header inside the figure.

    Tick labels, title and colorbar are laid out by matplotlib only after the figure size is
    fixed, so the room they need is reserved here instead of relying on ``tight_layout``. All
    header rows are as tall as the text they hold, hence they follow the seaborn context.

    Parameters
    ----------
    row_labels :
        List[str], the niche cluster labels shown along the y-axis.
    col_labels :
        List[str], the cell type labels shown along the x-axis.
    title :
        str, figure title.
    subtitle :
        str, explanatory line below the title.
    cbar_label :
        str, colorbar label.
    title_fontsize :
        float, title font size in points.
    subtitle_fontsize :
        float, font size in points of the subtitle and the colorbar texts.
    cell_size :
        Optional[float], edge length of a heatmap cell in inches. Defaults to a size following the
        tick font, so it grows with the seaborn context.
    figsize :
        Optional[Tuple[float, float]], figure size. If given, ``cell_size`` is shrunk to fit.

    Returns
    -------
    Dict[str, Any] with the figure size (``figsize``), the heatmap and colorbar axes rectangles
    (``heatmap_rect`` and ``cbar_rect``, as ``[left, bottom, width, height]`` in figure
    coordinates) and the title and subtitle paddings in points (``title_pad`` and ``subtitle_pad``).

    Process logic
    -------------
    Text extents are estimated in inches from the active matplotlib font sizes.
    The left margin reserves the widest row label, the bottom margin reserves
    rotated column labels and the header reserves title, subtitle and colorbar
    rows. When ``figsize`` is not provided, the figure grows from the requested
    cell size; when ``figsize`` is provided, cell size is reduced to fit inside
    the available rectangle."""

    n_rows, n_cols = len(row_labels), len(col_labels)
    subtitle_height, title_height = text_height(subtitle_fontsize), text_height(title_fontsize)
    cbar_height = text_height(subtitle_fontsize)  # thickness of the colorbar itself
    # from the heatmap upwards: subtitle, title, gap, colorbar tick labels, colorbar, colorbar label, pad
    header_height = subtitle_height + title_height + 4 * text_height(subtitle_fontsize) + cbar_height
    left = text_width(text=max(row_labels, key=len), fontsize=resolve_fontsize(key="ytick.labelsize")) + 0.15
    tick_fontsize = resolve_fontsize(key="xtick.labelsize")
    bottom = 0.5 * text_width(  # x tick labels are rotated by 30 degrees
        text=max(col_labels, key=len), fontsize=tick_fontsize
    ) + 1.2 * text_height(tick_fontsize)
    # 0.045 inch per point keeps the default 0.45 inch cell at the default 10 pt tick font
    cell_size = 0.045 * tick_fontsize if cell_size is None else cell_size
    title_width = text_width(text=title, fontsize=title_fontsize)
    subtitle_width = text_width(text=subtitle, fontsize=subtitle_fontsize)
    cbar_label_width = text_width(text=cbar_label, fontsize=subtitle_fontsize)

    if figsize is None:
        heatmap_width, heatmap_height = cell_size * n_cols, cell_size * n_rows
        cbar_width = max(min(heatmap_width, cbar_label_width), 1.8 * subtitle_fontsize / 10)
        right = max(
            0.15,
            title_width - heatmap_width,
            subtitle_width - heatmap_width,
            (cbar_label_width - cbar_width) / 2 + 0.15,
        )  # the header may be wider than the heatmap itself
        figsize = (left + heatmap_width + right, bottom + heatmap_height + header_height)
    else:
        cell_size = min((figsize[0] - left - 0.15) / n_cols, (figsize[1] - bottom - header_height) / n_rows)
        if cell_size <= 0:
            warning("The given `figsize` is too small for the labels and header. Labels may overlap.")
            cell_size = 0.05
        heatmap_width, heatmap_height = cell_size * n_cols, cell_size * n_rows
        cbar_width = max(min(heatmap_width, cbar_label_width), 1.8 * subtitle_fontsize / 10)

    # the colorbar sits above the title, right aligned with the heatmap
    cbar_bottom = bottom + heatmap_height + subtitle_height + title_height + 2 * text_height(subtitle_fontsize)
    return {
        "figsize": figsize,
        "heatmap_rect": [
            left / figsize[0],
            bottom / figsize[1],
            heatmap_width / figsize[0],
            heatmap_height / figsize[1],
        ],
        "cbar_rect": [
            (left + heatmap_width - cbar_width) / figsize[0],
            cbar_bottom / figsize[1],
            cbar_width / figsize[0],
            cbar_height / figsize[1],
        ],
        "subtitle_pad": 0.5 * subtitle_fontsize,
        "title_pad": 0.5 * subtitle_fontsize + subtitle_height * 72,
    }


def plot_cell_type_enrichment_in_niche_clusters(
    cell_type_dis_df: pd.DataFrame,
    background_dis_df: Optional[pd.DataFrame] = None,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    niche_cluster_order: Optional[List[str]] = None,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    annotate_threshold: float = 1.0,
    center: float = 0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdBu_r",
    title: str = "What each niche cluster is made of",
    subtitle: Optional[str] = None,
    cbar_name: str = "log2 enrichment vs background",
    background_name: str = "dataset-wide",
    show_cluster_size: bool = True,
    title_fontsize: Optional[Union[float, str]] = None,
    subtitle_fontsize: Optional[Union[float, str]] = None,
    annot_fontsize: Optional[Union[float, str]] = None,
    cell_size: Optional[float] = None,
    linewidths: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
    output_file_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot the log2 cell type enrichment of each niche cluster against a background.

    Each cell shows the cell type composition of one niche cluster divided by the composition of
    the background, in log2. 0 means the cell type is as abundant in this niche cluster as
    expected from the background composition, 1 means twice as abundant and -1 half as abundant. Colors are centered at
    0 and only clearly enriched or depleted cells are annotated, to keep the figure readable.
    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    cell_type_dis_df :
        pd.DataFrame, the cell type distribution in each niche cluster (niche clusters x cell types).
    background_dis_df :
        Optional[pd.DataFrame], the cell type distribution the background composition is calculated
        from, e.g. the whole dataset when ``cell_type_dis_df`` holds a single sample. Defaults to
        ``cell_type_dis_df`` itself.
    cell_type_order :
        Optional[List[str]], cell types to show, in the wanted order. Defaults to all cell types.
        The background always covers all cell types, so showing a subset does not change the values.
        With merging, select only new group names; None follows mapping order.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], new groups mapped to original cell types.
        None preserves unmerged behavior. Merge foreground and background
        abundances before calculating composition and log2 fold change. Unknown
        members warn and are ignored; within-group repeats count once. Reject
        overlapping groups, invalid/reserved names and collisions with unmapped
        originals. Unmapped types remain hidden denominator inputs, preserving
        cluster sizes; no ``others`` column is added. An explicit background
        must contain all original foreground columns before merging.
    niche_cluster_order :
        Optional[List[str]], niche clusters to show, in the wanted order. Defaults to all niche clusters.
    niche_cluster_names :
        Optional[Dict[str, str]], niche cluster index to a descriptive alias, e.g.
        ``{'NicheCluster_0': 'Luminal-plasma'}``. Aliases are appended to the row labels.
    annotate_threshold :
        float, annotate cells with an absolute log2 fold change >= this value. Use 0 to annotate
        every cell.
    center :
        float, the log2 fold change getting the neutral color. Defaults to 0, i.e. as abundant as
        the background. It only shifts the color scale, not the annotations.
    vmin :
        Optional[float], lower limit of the color scale, in log2 fold change. Must be < ``center``.
        Values below it keep the extreme color and their true annotation.
    vmax :
        Optional[float], upper limit of the color scale, in log2 fold change. Must be > ``center``.
        When neither ``vmin`` nor ``vmax`` is given, the scale is symmetric around ``center`` and
        reaches as far as the closer of the two data extremes, so a single extreme value on one
        side does not flatten the whole scale.
    cmap :
        str, diverging colormap name used for the log2 fold change.
    title :
        str, figure title.
    subtitle :
        Optional[str], explanatory line below the title. Defaults to a description of the
        background and the annotation threshold.
    cbar_name :
        str, colorbar label. It is shown together with the depleted/enriched directions.
    background_name :
        str, how the background is called in the default subtitle.
    show_cluster_size :
        bool, whether to append the fraction of the data assigned to each niche cluster to the row labels.
    title_fontsize :
        Optional[Union[float, str]], title font size. Defaults to ``rcParams['axes.titlesize']``,
        i.e. it follows ``sns.plotting_context``.
    subtitle_fontsize :
        Optional[Union[float, str]], font size of the subtitle and the colorbar texts. Defaults to
        80% of the title font size.
    annot_fontsize :
        Optional[Union[float, str]], font size of the in-cell log2 fold change annotations.
        Defaults to ``subtitle_fontsize``.
    cell_size :
        Optional[float], edge length of a heatmap cell in inches. Cells are always square. Defaults
        to 0.045 inch per point of the tick font size, i.e. it follows ``sns.plotting_context``.
    linewidths :
        float, width of the white lines separating cells.
    figsize :
        Optional[Tuple[float, float]], figure size. Defaults to a size holding square cells, the
        niche cluster and cell type labels and the header. If given, ``cell_size`` is shrunk to fit.
    output_file_path :
        Optional[Union[str, Path]], the output directory.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_heatmap, ax_colorbar]``. When output is set, save the
        transparent ``cell_type_enrichment_in_niche_clusters.pdf``, close the
        figure and return None. Unusable inputs/groups warn and return None.

    Raises
    ------
    ValueError
        For invalid plot controls, merge mappings or incomplete merge backgrounds.
    """

    if annotate_threshold < 0:
        raise ValueError("annotate_threshold must be a non-negative log2 fold change.")
    if vmin is not None and vmin >= center:
        raise ValueError("vmin must be a log2 fold change below `center`.")
    if vmax is not None and vmax <= center:
        raise ValueError("vmax must be a log2 fold change above `center`.")

    if cell_type_merge_dict is not None:
        merged = _merge_cell_type_enrichment_plot_data(
            cell_type_dis_df, background_dis_df, cell_type_merge_dict, cell_type_order,
        )
        if merged is None:
            return None
        cell_type_dis_df, background_dis_df, cell_type_order = merged

    enrichment = _cal_cell_type_enrichment(
        cell_type_dis_df=cell_type_dis_df,
        background_dis_df=background_dis_df,
        cell_type_order=cell_type_order,
        niche_cluster_order=niche_cluster_order,
    )
    if enrichment is None:
        return None
    log2_fold_change_df, cluster_fraction = enrichment

    log2_fold_change = log2_fold_change_df.to_numpy(dtype=float)
    finite_values = log2_fold_change[np.isfinite(log2_fold_change)]
    if finite_values.size == 0:
        warning("No finite log2 fold change found. Skip cell type enrichment visualization.")
        return None
    # Use finite values for scale selection; absent types get the depleted color below.
    color_values = np.where(np.isfinite(log2_fold_change), log2_fold_change, finite_values.min())

    if vmin is None and vmax is None:
        # A symmetric range around `center`, limited by the side closer to it, so that one extreme
        # value on the other side does not flatten the whole scale.
        limit = min(abs(color_values.min() - center), abs(color_values.max() - center))
        vmin, vmax = center - limit, center + limit
    else:
        vmin = float(color_values.min()) if vmin is None else vmin
        vmax = float(color_values.max()) if vmax is None else vmax
    vmin, vmax = min(vmin, center - 1e-6), max(vmax, center + 1e-6)  # keep `center` inside the color range
    norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)  # `center` gets the neutral color
    # Absence is depletion, even when all finite enrichment values are positive.
    color_values = np.where(np.isfinite(log2_fold_change), log2_fold_change, vmin)

    annot = np.array(
        [
            [_format_cell_type_enrichment_log2fc(value) if not abs(value) < annotate_threshold else ""
             for value in row]
            for row in log2_fold_change
        ]
    )
    row_labels = _format_niche_cluster_enrichment_labels(
        niche_clusters=log2_fold_change_df.index.tolist(),
        cluster_fraction=cluster_fraction,
        niche_cluster_names=niche_cluster_names,
        show_cluster_size=show_cluster_size,
    )
    plot_df = pd.DataFrame(color_values, index=row_labels, columns=log2_fold_change_df.columns)

    if subtitle is None:
        subtitle = (
            f"log2 enrichment vs. the {background_name} background; "
            f"labels shown where |log2| ≥ {annotate_threshold:g}."
        )
        if show_cluster_size:
            subtitle += "  Cluster size in brackets."
    cbar_label = f"depleted ←  {cbar_name}  → enriched"

    title_fontsize = resolve_fontsize(fontsize=title_fontsize, key="axes.titlesize")
    subtitle_fontsize = 0.8 * title_fontsize if subtitle_fontsize is None else resolve_fontsize(subtitle_fontsize)
    annot_fontsize = subtitle_fontsize if annot_fontsize is None else resolve_fontsize(annot_fontsize)
    layout = _cell_type_enrichment_layout(
        row_labels=row_labels,
        col_labels=[str(column) for column in plot_df.columns],
        title=title,
        subtitle=subtitle,
        cbar_label=cbar_label,
        title_fontsize=title_fontsize,
        subtitle_fontsize=subtitle_fontsize,
        cell_size=cell_size,
        figsize=figsize,
    )
    fig = plt.figure(figsize=layout["figsize"])
    ax = fig.add_axes(layout["heatmap_rect"])
    ax_cbar = fig.add_axes(layout["cbar_rect"])

    sns.heatmap(
        plot_df,
        ax=ax,
        cmap=cmap,
        norm=norm,
        annot=False,
        linewidths=linewidths,
        linecolor="white",
        square=True,
        cbar_ax=ax_cbar,
        cbar_kws={"orientation": "horizontal"},
    )
    # Seaborn adds one Text per cell, labelled or not, and every layout pass measures each of them.
    # Add only the labels that are shown (|log2| >= annotate_threshold, or -inf for absent types).
    # They sit inside the heatmap axes, so tight-bbox passes need not measure them.
    mesh = ax.collections[0]
    mesh.update_scalarmappable()
    luminance = _relative_luminance(mesh.get_facecolors())
    n_columns = annot.shape[1]
    for row, column in zip(*np.nonzero(annot != "")):
        ax.text(column + .5, row + .5, annot[row, column],
                color=".15" if luminance[row * n_columns + column] > .408 else "w",
                ha="center", va="center", fontsize=annot_fontsize).set_in_layout(False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", left=False, bottom=False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)

    ax.set_title(title, loc="left", fontsize=title_fontsize, pad=layout["title_pad"])
    ax.annotate(
        subtitle,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, layout["subtitle_pad"]),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=subtitle_fontsize,
        color="0.4",
    )

    # A narrow colorbar only fits a few tick labels, and neighboring ticks must stay apart.
    max_ticks = max(3, int(layout["cbar_rect"][2] * layout["figsize"][0] / 0.6))
    ticks: List[float] = []
    for tick in [vmin, vmax, center, (vmin + center) / 2, (vmax + center) / 2]:
        if len(ticks) < max_ticks and all(abs(tick - shown) > 0.12 * (vmax - vmin) for shown in ticks):
            ticks.append(tick)
    ticks.sort()
    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(
        [f"{tick:.2g}" if tick != center else f"{center:g} (neutral)" for tick in ticks]
    )
    colorbar.ax.tick_params(labelsize=subtitle_fontsize, length=0)
    # Keep the outermost tick labels inside the figure.
    colorbar_ticklabels = colorbar.ax.get_xticklabels()
    colorbar_ticklabels[0].set_ha("left")
    colorbar_ticklabels[-1].set_ha("right")
    colorbar.outline.set_visible(False)  # type: ignore
    colorbar.set_label(cbar_label, fontsize=subtitle_fontsize)
    colorbar.ax.xaxis.set_label_position("top")

    if figsize is None:
        _fit_cell_type_enrichment_figure(fig)
    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/cell_type_enrichment_in_niche_clusters.pdf", transparent=True)
        plt.close(fig)
        return None
    else:
        return fig, [ax, ax_cbar]


def plot_cell_type_enrichment_in_niche_clusters_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    niche_cluster_order: Optional[List[str]] = None,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    annotate_threshold: float = 1.0,
    center: float = 0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdBu_r",
    title: str = "What each niche cluster is made of",
    subtitle: Optional[str] = None,
    cbar_name: str = "log2 enrichment vs background",
    background_name: str = "dataset-wide",
    show_cluster_size: bool = True,
    title_fontsize: Optional[Union[float, str]] = None,
    subtitle_fontsize: Optional[Union[float, str]] = None,
    annot_fontsize: Optional[Union[float, str]] = None,
    cell_size: Optional[float] = None,
    linewidths: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot the log2 cell type enrichment of each niche cluster against the dataset-wide background.

    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_type_order :
        Optional[List[str]], cell types to show, in the wanted order. Defaults to all cell types.
        When merging, names refer to new groups and None follows mapping order.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], new groups mapped to original types.
        None preserves original types. Unknown members warn and are ignored;
        duplicates within a group count once. Sum abundances before enrichment;
        unmapped types remain hidden in denominators and cluster sizes. Invalid
        mappings, overlaps, reserved names and unmapped-name collisions raise
        ValueError. The exported distribution CSV retains original cell types.
    niche_cluster_order :
        Optional[List[str]], niche clusters to show, in the wanted order. Defaults to all niche
        clusters, ordered along the niche trajectory (NT score).
    niche_cluster_names :
        Optional[Dict[str, str]], niche cluster index to a descriptive alias, e.g.
        ``{'NicheCluster_0': 'Luminal-plasma'}``.
    annotate_threshold :
        float, annotate cells with an absolute log2 fold change >= this value.
    center :
        float, the log2 fold change getting the neutral color.
    vmin :
        Optional[float], lower limit of the color scale, in log2 fold change. Must be < ``center``.
    vmax :
        Optional[float], upper limit of the color scale, in log2 fold change. Must be > ``center``.
        When neither limit is given, the scale is symmetric around ``center`` and reaches as far as
        the closer of the two data extremes.
    cmap :
        str, diverging colormap name used for the log2 fold change.
    title :
        str, figure title.
    subtitle :
        Optional[str], explanatory line below the title.
    cbar_name :
        str, colorbar label.
    background_name :
        str, how the background is called in the default subtitle.
    show_cluster_size :
        bool, whether to append the fraction of the data assigned to each niche cluster to the row labels.
    title_fontsize :
        Optional[Union[float, str]], title font size.
    subtitle_fontsize :
        Optional[Union[float, str]], font size of the subtitle and the colorbar texts.
    annot_fontsize :
        Optional[Union[float, str]], font size of the in-cell log2 fold change annotations.
    cell_size :
        Optional[float], edge length of a heatmap cell in inches. Cells are always square.
    linewidths :
        float, width of the white lines separating cells.
    figsize :
        Optional[Tuple[float, float]], figure size.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_heatmap, ax_colorbar]``. With ``options.output``, save
        the transparent ``cell_type_enrichment_in_niche_clusters.pdf`` and the
        original ``cell_type_dis_in_niche_clusters.csv``, close the figure and
        return None. Missing/unusable inputs or groups warn and return None.

    Raises
    ------
    ValueError
        For ambiguous IDs, invalid coding/weights, merge mappings or plot controls.
    """

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type enrichment in niche clusters visualization.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)
    if niche_cluster_order is None:
        niche_cluster_order = cal_nc_order_from_anadata(ana_data=ana_data)

    return plot_cell_type_enrichment_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df,
        cell_type_order=cell_type_order,
        cell_type_merge_dict=cell_type_merge_dict,
        niche_cluster_order=niche_cluster_order,
        niche_cluster_names=niche_cluster_names,
        annotate_threshold=annotate_threshold,
        center=center,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        title=title,
        subtitle=subtitle,
        cbar_name=cbar_name,
        background_name=background_name,
        show_cluster_size=show_cluster_size,
        title_fontsize=title_fontsize,
        subtitle_fontsize=subtitle_fontsize,
        annot_fontsize=annot_fontsize,
        cell_size=cell_size,
        linewidths=linewidths,
        figsize=figsize,
        output_file_path=ana_data.options.output,
    )


def plot_cell_type_enrichment_in_niche_clusters_by_sample_from_anadata(
    ana_data: AnaData,
    dataset_background: bool = True,
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    niche_cluster_order: Optional[List[str]] = None,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    annotate_threshold: float = 1.0,
    center: float = 0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdBu_r",
    title: str = "What each niche cluster is made of",
    subtitle: Optional[str] = None,
    cbar_name: str = "log2 enrichment vs background",
    background_name: Optional[str] = None,
    show_cluster_size: bool = True,
    title_fontsize: Optional[Union[float, str]] = None,
    subtitle_fontsize: Optional[Union[float, str]] = None,
    annot_fontsize: Optional[Union[float, str]] = None,
    cell_size: Optional[float] = None,
    linewidths: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[List[Tuple[plt.Figure, List[plt.Axes]]]]:
    """Plot the log2 cell type enrichment of each niche cluster for each sample.

    All parameters after ``cell_type_order`` are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    dataset_background :
        bool, whether to compare each sample against the dataset-wide background. Enrichments are
        comparable across samples this way. Set it to False to compare each sample against its own
        composition instead.
    cell_type_order :
        Optional[List[str]], cell types to show, in the wanted order. Defaults to all cell types.
        When merging, names refer to new groups and None follows mapping order.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], new groups mapped to original types.
        Apply the same mapping to each sample and its dataset/sample background
        before normalization. Unknown members warn and are ignored; within-group
        repeats count once. Unmapped types stay hidden in denominators and
        cluster sizes, and sample-zero groups remain visible when positive in
        the dataset background. Invalid/overlapping mappings or name collisions
        raise ValueError. None preserves original types.
    niche_cluster_order :
        Optional[List[str]], niche clusters to show, in the wanted order. Defaults to all niche
        clusters, ordered along the niche trajectory (NT score).
    niche_cluster_names :
        Optional[Dict[str, str]], niche cluster index to a descriptive alias, e.g.
        ``{'NicheCluster_0': 'Luminal-plasma'}``.
    annotate_threshold :
        float, annotate cells with an absolute log2 fold change >= this value.
    center :
        float, the log2 fold change getting the neutral color.
    vmin :
        Optional[float], lower limit of the color scale, in log2 fold change. Must be < ``center``.
        Set it together with ``vmax`` to give every sample the same color scale, as the default
        limits follow each sample's own data.
    vmax :
        Optional[float], upper limit of the color scale, in log2 fold change. Must be > ``center``.
    cmap :
        str, diverging colormap name used for the log2 fold change.
    title :
        str, figure title. The sample name is appended to it.
    subtitle :
        Optional[str], explanatory line below the title.
    cbar_name :
        str, colorbar label.
    background_name :
        Optional[str], how the background is called in the default subtitle. Defaults to
        ``'dataset-wide'`` or ``'sample-wide'`` according to ``dataset_background``.
    show_cluster_size :
        bool, whether to append the fraction of the sample assigned to each niche cluster to the row labels.
    title_fontsize :
        Optional[Union[float, str]], title font size.
    subtitle_fontsize :
        Optional[Union[float, str]], font size of the subtitle and the colorbar texts.
    annot_fontsize :
        Optional[Union[float, str]], font size of the in-cell log2 fold change annotations.
    cell_size :
        Optional[float], edge length of a heatmap cell in inches. Cells are always square.
    linewidths :
        float, width of the white lines separating cells.
    figsize :
        Optional[Tuple[float, float]], figure size.

    Returns
    -------
    None or List[Tuple[plt.Figure, List[plt.Axes]]]. Figures are saved and closed, and None is
    returned, when an output directory is set. Each axes list is
    ``[ax_heatmap, ax_colorbar]``; saved filenames include the sample name.

    Raises
    ------
    ValueError
        For ambiguous IDs, invalid coding/weights, merge mappings or plot controls.
    """

    if "Sample" not in ana_data.meta_data_df.columns:
        warning("No `Sample` column found. Skip cell type enrichment in niche clusters visualization by sample.")
        return None

    background_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data) if dataset_background else None
    if dataset_background and background_dis_df is None:
        warning("Skip cell type enrichment in niche clusters visualization by sample.")
        return None
    if background_name is None:
        background_name = "dataset-wide" if dataset_background else "sample-wide"
    if niche_cluster_order is None:
        niche_cluster_order = cal_nc_order_from_anadata(ana_data=ana_data)

    output = []
    # Group the IDs once: selecting rows per sample copied the whole metadata on every iteration.
    samples = ana_data.meta_data_df["Sample"]
    sample_ids = samples.index.groupby(samples)
    no_ids = samples.index[:0]  # a missing sample label matches no cell, as a row comparison did
    for sample in samples.unique():

        cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(
            ana_data=ana_data,
            cell_ids=sample_ids.get(sample, no_ids),
        )
        if cell_type_dis_df is None:
            warning(f"Skip cell type enrichment in niche clusters visualization for sample {sample}.")
            continue

        result = plot_cell_type_enrichment_in_niche_clusters(
            cell_type_dis_df=cell_type_dis_df,
            background_dis_df=background_dis_df,
            cell_type_order=cell_type_order,
            cell_type_merge_dict=cell_type_merge_dict,
            niche_cluster_order=niche_cluster_order,
            niche_cluster_names=niche_cluster_names,
            annotate_threshold=annotate_threshold,
            center=center,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            title=f"{title} ({sample})",
            subtitle=subtitle,
            cbar_name=cbar_name,
            background_name=background_name,
            show_cluster_size=show_cluster_size,
            title_fontsize=title_fontsize,
            subtitle_fontsize=subtitle_fontsize,
            annot_fontsize=annot_fontsize,
            cell_size=cell_size,
            linewidths=linewidths,
            figsize=figsize,
        )
        if result is None:
            continue
        fig, axes = result
        if ana_data.options.output is not None:
            fig.savefig(
                f"{ana_data.options.output}/cell_type_enrichment_in_niche_clusters_{sample}.pdf", transparent=True
            )
            plt.close(fig)
        else:
            output.append((fig, axes))

    return None if ana_data.options.output is not None else output


def plot_cell_type_enrichment_in_niche_clusters_from_scratch(
    ana_data: AnaData,
    cell_type_annotation_df: Optional[pd.DataFrame] = None,
    niche_cluster_assign_df: Optional[pd.DataFrame] = None,
    annotation_col: Optional[str] = "Cell_Type",
    cell_type_order: Optional[List[str]] = None,
    *,
    cell_type_merge_dict: Optional[Dict[str, List[str]]] = None,
    background_dis_df: Optional[pd.DataFrame] = None,
    niche_cluster_order: Optional[List[str]] = None,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    annotate_threshold: float = 1.0,
    center: float = 0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdBu_r",
    title: str = "What each niche cluster is made of",
    subtitle: Optional[str] = None,
    cbar_name: str = "log2 enrichment vs background",
    background_name: str = "annotated anchors",
    show_cluster_size: bool = True,
    title_fontsize: Optional[Union[float, str]] = None,
    subtitle_fontsize: Optional[Union[float, str]] = None,
    annot_fontsize: Optional[Union[float, str]] = None,
    cell_size: Optional[float] = None,
    linewidths: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[Tuple[plt.Figure, List[plt.Axes]]]:
    """Plot enrichment from custom anchor annotations and cluster memberships.

    Calculate cluster abundance as ``membership.T @ annotation_coding`` and
    compare each cluster composition with the background composition in log2.
    This is an abundance ratio, not a significance test. It uses anchor coding,
    not neighborhood composition. NT scores, NN weights and coordinate files
    are neither required nor read. All parameters after ``cell_type_order``
    are keyword-only.

    Parameters
    ----------
    ana_data :
        AnaData, source of metadata IDs, output settings and omitted inputs.
    cell_type_annotation_df :
        Optional[pd.DataFrame], categorical annotations or wide counts/fractions
        indexed by observation ID. None warns and uses metadata cell labels or
        stored spot coding with ``cell_type_codes``. With custom annotations,
        use the intersection of metadata, annotation and assignment IDs in
        metadata order. Extra IDs are ignored silently. Selected annotations
        must be valid; duplicate/missing IDs and duplicate columns are rejected.
    niche_cluster_assign_df :
        Optional[pd.DataFrame], observation-by-cluster membership weights.
        None uses ``ana_data.cell_level_niche_cluster_assign``. One-hot and
        fractional non-negative finite weights are supported without further
        normalization. Entirely missing/zero-weight rows are ignored;
        partially missing, negative or invalid weights raise ValueError.
    annotation_col :
        Optional[str], categorical label column. Defaults to ``Cell_Type``.
        None treats all columns as finite non-negative cell-type counts or
        fractions with positive row totals. Wide values retain their original
        units rather than being normalized. Ignored for stored annotations.
    cell_type_order :
        Optional[List[str]], cell types to display in exact order. Defaults to
        annotation column order, or mapping order when merging. Hidden types
        remain in composition denominators and cluster sizes.
    cell_type_merge_dict :
        Optional[Dict[str, List[str]]], new groups mapped to original annotation
        types. Merge abundances in both foreground and background before
        normalization. Unknown members warn and are ignored; repeats within a
        group count once. Unmapped types stay hidden. Invalid mappings,
        overlaps, reserved names and unmapped-name collisions raise ValueError.
    background_dis_df :
        Optional[pd.DataFrame], cluster-by-original-cell-type background
        abundances. None uses all retained annotated anchors in the prepared
        distribution, before display filtering. When merging, provide every
        original foreground cell-type column; use original, not merged, names.
    niche_cluster_order :
        Optional[List[str]], displayed clusters in exact order. Defaults to
        membership column order; no trajectory scores are loaded for ordering.
    niche_cluster_names :
        Optional[Dict[str, str]], descriptive aliases keyed by cluster name.
    annotate_threshold :
        float, annotate absolute log2 fold changes at or above this threshold.
        Defaults to 1; 0 annotates every cell.
    center :
        float, neutral color-scale value. Defaults to 0 (background abundance).
    vmin :
        Optional[float], lower color limit below ``center``. Does not change
        true annotations. When both limits are omitted, use symmetric limits
        reaching the closer data extreme, as in the base function.
    vmax :
        Optional[float], upper color limit above ``center``.
    cmap :
        str, diverging colormap name. Defaults to ``RdBu_r``.
    title :
        str, figure title.
    subtitle :
        Optional[str], explanatory line; None describes background/threshold.
    cbar_name :
        str, colorbar label. Defaults to ``log2 enrichment vs background``.
    background_name :
        str, comparator label used in the default subtitle. Defaults to
        ``annotated anchors``; change it when supplying another background.
    show_cluster_size :
        bool, append each cluster's fraction of total retained abundance to row
        labels, including hidden cell types. Defaults to True.
    title_fontsize :
        Optional[float or str], title size; None follows matplotlib context.
    subtitle_fontsize :
        Optional[float or str], subtitle/colorbar size; None uses 80% of title size.
    annot_fontsize :
        Optional[float or str], in-cell annotation size; None uses subtitle size.
    cell_size :
        Optional[float], square heatmap cell edge length in inches. None follows
        the active tick font size.
    linewidths :
        float, white cell-boundary width. Defaults to 1.
    figsize :
        Optional[Tuple[float, float]], figure size. None automatically fits cells,
        labels and header; explicit sizes shrink cells to fit.

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]
        Figure and ``[ax_heatmap, ax_colorbar]``. With ``ana_data.options.output``,
        save the transparent ``cell_type_enrichment_in_niche_clusters.pdf``,
        close the figure and return None. Missing data, no common/assigned
        anchors, unusable groups or no finite enrichment warn and return None.

    Raises
    ------
    ValueError
        For ambiguous IDs, invalid annotations/memberships, invalid merge
        mappings, incomplete merge backgrounds or invalid plot controls.
    """

    distribution = _prepare_cell_type_enrichment_from_scratch(
        ana_data, cell_type_annotation_df, niche_cluster_assign_df, annotation_col,
    )
    if distribution is None:
        return None
    return plot_cell_type_enrichment_in_niche_clusters(
        cell_type_dis_df=distribution, background_dis_df=background_dis_df,
        cell_type_order=cell_type_order, cell_type_merge_dict=cell_type_merge_dict,
        niche_cluster_order=niche_cluster_order, niche_cluster_names=niche_cluster_names,
        annotate_threshold=annotate_threshold, center=center, vmin=vmin, vmax=vmax,
        cmap=cmap, title=title, subtitle=subtitle, cbar_name=cbar_name,
        background_name=background_name, show_cluster_size=show_cluster_size,
        title_fontsize=title_fontsize, subtitle_fontsize=subtitle_fontsize,
        annot_fontsize=annot_fontsize, cell_size=cell_size, linewidths=linewidths,
        figsize=figsize, output_file_path=ana_data.options.output,
    )


def plot_cell_type_with_niche_cluster(ana_data: AnaData) -> None:
    """Plot all visualization of cell type in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None."""

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type with niche cluster visualization.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    nc_order = cal_nc_order_from_anadata(ana_data=ana_data)
    cell_type_dis_df = cell_type_dis_df.loc[nc_order]

    plot_cell_type_loading_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )
    plot_cell_type_com_in_niche_clusters(cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output)
    plot_cell_type_dis_across_niche_cluster(cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output)
    plot_cell_type_enrichment_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )

    if getattr(ana_data.options, "sample", False):
        plot_cell_type_enrichment_in_niche_clusters_by_sample_from_anadata(ana_data=ana_data)


def cell_type_visualization(ana_data: AnaData) -> None:
    """Visualize cell type based output.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None."""

    # 1. cell type along NT score
    if getattr(ana_data.options, "suppress_niche_trajectory", False):
        warning("Skip cell type along NT score visualization due to `suppress_niche_trajectory` option.")
    else:
        plot_cell_type_along_NT_score(ana_data=ana_data)

    # 2. cell type X niche cluster
    plot_cell_type_with_niche_cluster(ana_data=ana_data)
