"""This module contains functions for cell type-based analysis."""

from .utils import saptial_figsize, validate_cell_type_palette
from .niche_cluster import cal_nc_order, cal_nc_order_index, cal_nc_scores
from .data import AnaData
from ..log import info, warning
import seaborn as sns
import matplotlib.pyplot as plt
from copy import deepcopy
from matplotlib.gridspec import GridSpec
from pathlib import Path
from scipy.stats import gaussian_kde
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib as mpl
import numpy as np
import pandas as pd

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
    """Return a count-weighted density on ``x_grid``."""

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


def _prepare_cell_type_composition_plot_data(
    data_df: pd.DataFrame,
    value_col: str = "Cell_NTScore",
    cell_types: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    default_order_by: str = "abundance",
    max_cell_types: int = 100,
    plot_name: str = "cell type composition plot",
) -> Optional[Tuple[pd.DataFrame, List[str], List[str]]]:
    """Validate wide cell-type composition data and choose plotted cell types."""

    if value_col not in data_df.columns:
        warning(f"No `{value_col}` column found. Skip {plot_name}.")
        return None

    candidate_cell_types = (
        [cell_type for cell_type in cell_types if cell_type != value_col]
        if cell_types is not None
        else [column for column in data_df.columns if column != value_col]
    )
    candidate_cell_types = [cell_type for cell_type in candidate_cell_types if cell_type in data_df.columns]
    if len(candidate_cell_types) == 0:
        warning(f"No cell type composition columns found. Skip {plot_name}.")
        return None

    composition_df = data_df[candidate_cell_types].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    data = composition_df.copy()
    data[value_col] = pd.to_numeric(data_df[value_col], errors="coerce")
    data = data.dropna(subset=[value_col])
    if data.empty:
        warning(f"No valid NT score data found. Skip {plot_name}.")
        return None

    valid_cell_types = [cell_type for cell_type in candidate_cell_types if data[cell_type].sum() > 0]
    if len(valid_cell_types) == 0:
        warning(f"No positive cell type composition values found. Skip {plot_name}.")
        return None

    if show_categories is None:
        shown_cell_types = valid_cell_types
    else:
        shown_cell_types = [cell_type for cell_type in show_categories if cell_type in valid_cell_types]

    if order is None and default_order_by == "mean_nt_score":
        shown_cell_types = sorted(
            shown_cell_types,
            key=lambda cell_type: np.average(data[value_col], weights=data[cell_type]),
        )
    elif order is None:
        shown_cell_types = sorted(shown_cell_types, key=lambda cell_type: data[cell_type].sum(), reverse=True)
    else:
        shown_cell_types = [cell_type for cell_type in order if cell_type in shown_cell_types]

    if len(shown_cell_types) == 0:
        warning(f"No cell types to show. Skip {plot_name}.")
        return None
    if len(shown_cell_types) > max_cell_types:
        warning(f"More than {max_cell_types} cell types detected; skipping {plot_name} to avoid long runtime.")
        return None

    return data[[value_col] + valid_cell_types], valid_cell_types, shown_cell_types


def _prepare_cell_type_composition_nt_score_data(
    ana_data: AnaData,
) -> Optional[Tuple[pd.DataFrame, List[str]]]:
    """Build all valid cell-type composition columns plus ``Niche_NTScore`` from ``AnaData``."""

    if ana_data.NT_score is None:
        warning("No NT score data found. Skip cell type composition along NT score visualization.")
        return None
    if "Cell_NTScore" not in ana_data.NT_score.columns:
        warning("No `Cell_NTScore` column found. Skip cell type composition along NT score visualization.")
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

    selected_cell_types = [
        cell_type for cell_type in cell_type_codes["Cell_Type"].tolist() if cell_type in raw_cell_type_composition
    ]
    if len(selected_cell_types) == 0:
        warning("No valid cell type composition columns found. Skip cell type composition along NT score visualization.")
        return None

    data_df = raw_cell_type_composition[selected_cell_types].copy()
    cell_nt_score = ana_data.NT_score["Cell_NTScore"]
    if getattr(ana_data.options, "reverse", False):
        cell_nt_score = 1 - cell_nt_score
    cell_nt_score = cell_nt_score.rename("Niche_NTScore")
    data_df = data_df.join(cell_nt_score)
    return data_df, selected_cell_types


def _add_others_to_cell_type_composition_plot_data(
    data: pd.DataFrame,
    all_cell_types: List[str],
    shown_cell_types: List[str],
    show_categories: Optional[List[str]] = None,
    others_name: str = "others",
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Group hidden cell types into ``others`` when plotting a selected subset."""

    if show_categories is None:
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
    """Validate a composition palette and force auto-generated ``others`` to neutral gray."""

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


def _calculate_cell_type_composition_density(
    data_df: pd.DataFrame,
    value_col: str,
    all_cell_types: List[str],
    shown_cell_types: List[str],
    bw_method: Any,
    grid_size: int,
    renormalize_shown: bool,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate weighted NT-score density and cell-type composition density."""

    values = data_df[value_col].to_numpy(dtype=float)
    x_min = data_df[value_col].min()
    x_max = data_df[value_col].max()
    x_padding = 0.03 * (x_max - x_min) if x_max > x_min else 1
    x_grid = np.linspace(x_min - x_padding, x_max + x_padding, grid_size)
    fallback_sigma = (x_grid.max() - x_grid.min()) / 100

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


def _cell_type_composition_legend_layout(
    n_cell_types: int,
    base_figsize: Tuple[float, float],
    figsize: Optional[Tuple[float, float]] = None,
    max_legend_rows: int = 12,
) -> Tuple[int, Tuple[float, float]]:
    """Return legend columns and a figure size large enough for the legend."""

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
    """Return top-density and count-axis labels for AnaData resolution."""

    if ana_data.meta_data_df.index.name == 'Cell_ID':
        return "All cells", "Number of cells"
    elif ana_data.meta_data_df.index.name == 'Spot_ID':
        return "All spots", "Number of spots"
    else:
        warning("Unrecognized metadata index name. Defaulting to 'All cells' and 'Number of cells' for cell type composition plot labels.")
        return "All cells", "Number of cells"


def _resolve_violin_width_scale(
    shown_cell_types: List[str],
    violin_width_scale: Optional[Union[float, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """Resolve per-cell-type violin width scale factors."""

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
    """Format the actual composition represented by one scale-bar half-height."""

    return f"{100 / scale:.2f}".rstrip("0").rstrip(".") + "%"


def plot_violin_cell_type_composition_along_NT_score(
    data_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_types: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: str = "Number of cells",
    top_density_name: str = "All cells",
    bw_method: Any = None,
    grid_size: int = 400,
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
    """Plot cell type composition along NT score as count-weighted composition violins.

    Parameters
    ----------
    data_df :
        pd.DataFrame, wide cell type composition data with an NT-score column.
    value_col :
        str, column storing spatial trajectory values (Niche_NTScore).
    cell_types :
        Optional[List[str]], cell type composition columns to use.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of cell types to show in the composition and count panels.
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
        int, number of NT-score grid points used for KDE evaluation.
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
    ``[ax_top, ax_violin, ax_scale, ax_bar]`` when scale bars are shown."""

    prepared_data = _prepare_cell_type_composition_plot_data(
        data_df=data_df,
        value_col=value_col,
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
        default_order_by="mean_nt_score",
        plot_name="cell type composition violin plot",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data

    n_categories = len(shown_cell_types)
    y_positions = np.arange(n_categories)
    x_grid, density_all, composition_matrix = _calculate_cell_type_composition_density(
        data_df=data,
        value_col=value_col,
        all_cell_types=all_cell_types,
        shown_cell_types=shown_cell_types,
        bw_method=bw_method,
        grid_size=grid_size,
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
        width = composition_matrix[i, :] * max_violin_width * width_scale[cell_type]
        y_lower = i - width
        y_upper = i + width
        ax_violin.hlines(
            y=i,
            xmin=x_grid.min(),
            xmax=x_grid.max(),
            color=color,
            linewidth=0.8,
            alpha=0.8,
        )
        if show_fill:
            ax_violin.fill_between(x_grid, y_lower, y_upper, color=color, alpha=fill_alpha, linewidth=0)
        ax_violin.plot(x_grid, y_upper, color=color, linewidth=linewidth)
        ax_violin.plot(x_grid, y_lower, color=color, linewidth=linewidth)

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

    count_values = data[shown_cell_types].sum(axis=0).to_numpy()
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
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    category_name: str = "Cell Type",
    value_name: str = "Niche-level NT score",
    count_name: Optional[str] = None,
    top_density_name: Optional[str] = None,
    bw_method: Any = None,
    grid_size: int = 400,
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
    """Plot cell type composition along NT score as count-weighted composition violins.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Cell_NTScore``.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of loaded cell types to show in the composition and count panels.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only. Defaults to False.
    palette :
        Optional[List[str] or Dict[str, str]], cell type color palette.
    category_name :
        str, y-axis label for cell type categories.
    value_name :
        str, x-axis label for NT score values.
    count_name :
        Optional[str], x-axis label for the count panel. If None, defaults to
        ``Number of spots`` for spot-level data and ``Number of cells`` otherwise.
    top_density_name :
        Optional[str], y-axis label for the aggregate density panel. If None,
        defaults to ``All spots`` for spot-level data and ``All cells`` otherwise.
    bw_method :
        Optional, bandwidth method passed to ``scipy.stats.gaussian_kde``.
    grid_size :
        int, number of NT-score grid points used for KDE evaluation.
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

    Returns
    -------
    None or Tuple[plt.Figure, List[plt.Axes]]. The axes list is
    ``[ax_top, ax_violin, ax_bar]`` by default, or
    ``[ax_top, ax_violin, ax_scale, ax_bar]`` when scale bars are shown."""

    prepared_data = _prepare_cell_type_composition_nt_score_data(ana_data=ana_data)
    if prepared_data is None:
        return None
    data_df, cell_types = prepared_data
    default_top_density_name, default_count_name = _cell_type_composition_entity_labels(ana_data=ana_data)
    if count_name is None:
        count_name = default_count_name
    if top_density_name is None:
        top_density_name = default_top_density_name

    return plot_violin_cell_type_composition_along_NT_score(
        data_df=data_df,
        value_col="Niche_NTScore",
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
        renormalize_shown=renormalize_shown,
        palette=palette,
        category_name=category_name,
        value_name=value_name,
        count_name=count_name,
        top_density_name=top_density_name,
        bw_method=bw_method,
        grid_size=grid_size,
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


def plot_kde_cell_type_composition_along_NT_score(
    data_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_types: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot weighted cell type composition KDE along NT score.

    Parameters
    ----------
    data_df :
        pd.DataFrame, wide cell type composition data with an NT-score column.
    value_col :
        str, column storing spatial trajectory values (Niche_NTScore).
    cell_types :
        Optional[List[str]], cell type composition columns to use.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of cell types to show individually. When set
        and ``renormalize_shown=False``, remaining cell types are grouped as
        ``others`` to preserve total composition.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When ``show_categories`` is set, False adds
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
    None or Tuple[plt.Figure, plt.Axes]."""

    prepared_data = _prepare_cell_type_composition_plot_data(
        data_df=data_df,
        value_col=value_col,
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
        default_order_by="mean_nt_score",
        plot_name="cell type composition KDE plot",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data
    has_hidden_cell_types = show_categories is not None and any(
        cell_type not in shown_cell_types for cell_type in all_cell_types
    )
    has_auto_others = has_hidden_cell_types and not renormalize_shown
    if has_auto_others:
        data, all_cell_types, shown_cell_types = _add_others_to_cell_type_composition_plot_data(
            data=data,
            all_cell_types=all_cell_types,
            shown_cell_types=shown_cell_types,
            show_categories=show_categories,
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
    ax.set_xlabel("Cell-level NT score")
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
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bw_method: Any = None,
    grid_size: int = 400,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot weighted cell type composition KDE along NT score.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Cell_NTScore``.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of loaded cell types to show individually.
        When set and ``renormalize_shown=False``, remaining cell types are
        grouped as ``others`` to preserve total composition.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When ``show_categories`` is set, False adds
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
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.stackplot``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    prepared_data = _prepare_cell_type_composition_nt_score_data(ana_data=ana_data)
    if prepared_data is None:
        return None
    data_df, cell_types = prepared_data

    return plot_kde_cell_type_composition_along_NT_score(
        data_df=data_df,
        value_col="Niche_NTScore",
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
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
    data_df: pd.DataFrame,
    value_col: str = "Niche_NTScore",
    cell_types: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bins: Any = 20,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    output_file_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot weighted cell type composition histogram along NT score.

    Parameters
    ----------
    data_df :
        pd.DataFrame, wide cell type composition data with an NT-score column.
    value_col :
        str, column storing spatial trajectories for each niche (Niche_NTScore).
    cell_types :
        Optional[List[str]], cell type composition columns to use.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of cell types to show individually. When set
        and ``renormalize_shown=False``, remaining cell types are grouped as
        ``others`` to preserve total composition.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When ``show_categories`` is set, False adds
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
    None or Tuple[plt.Figure, plt.Axes]."""

    prepared_data = _prepare_cell_type_composition_plot_data(
        data_df=data_df,
        value_col=value_col,
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
        default_order_by="mean_nt_score",
        plot_name="cell type composition histogram",
    )
    if prepared_data is None:
        return None
    data, all_cell_types, shown_cell_types = prepared_data
    has_hidden_cell_types = show_categories is not None and any(
        cell_type not in shown_cell_types for cell_type in all_cell_types
    )
    has_auto_others = has_hidden_cell_types and not renormalize_shown
    if has_auto_others:
        data, all_cell_types, shown_cell_types = _add_others_to_cell_type_composition_plot_data(
            data=data,
            all_cell_types=all_cell_types,
            shown_cell_types=shown_cell_types,
            show_categories=show_categories,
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
    ax.set_xlabel("Cell-level NT score")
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
    order: Optional[List[str]] = None,
    show_categories: Optional[List[str]] = None,
    renormalize_shown: bool = False,
    palette: Optional[Union[List[str], Dict[str, str]]] = None,
    bins: Any = 20,
    figsize: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
    **kwargs,
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """Plot weighted cell type composition histogram along NT score.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis. All valid cell type composition columns are read from
        ``raw_cell_type_composition`` and NT scores are read from ``Cell_NTScore``.
    order :
        Optional[List[str]], cell type order to show. Defaults to ascending
        weighted mean NT score.
    show_categories :
        Optional[List[str]], subset of loaded cell types to show individually.
        When set and ``renormalize_shown=False``, remaining cell types are
        grouped as ``others`` to preserve total composition.
    renormalize_shown :
        bool, whether to normalize composition among shown cell types only.
        Defaults to False. When ``show_categories`` is set, False adds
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
    kwargs :
        Optional, additional arguments passed to ``matplotlib.axes.Axes.bar``.

    Returns
    -------
    None or Tuple[plt.Figure, plt.Axes]."""

    prepared_data = _prepare_cell_type_composition_nt_score_data(ana_data=ana_data)
    if prepared_data is None:
        return None
    data_df, cell_types = prepared_data

    return plot_hist_cell_type_composition_along_NT_score(
        data_df=data_df,
        value_col="Niche_NTScore",
        cell_types=cell_types,
        order=order,
        show_categories=show_categories,
        renormalize_shown=renormalize_shown,
        palette=palette,
        bins=bins,
        figsize=figsize,
        eps=eps,
        output_file_path=ana_data.options.output,
        **kwargs,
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

    prepared_data = _prepare_cell_type_composition_nt_score_data(ana_data=ana_data)
    if prepared_data is None:
        return None
    data_df, cell_types = prepared_data
    top_density_name, count_name = _cell_type_composition_entity_labels(ana_data=ana_data)

    plot_violin_cell_type_composition_along_NT_score(
        data_df=data_df,
        cell_types=cell_types,
        count_name=count_name,
        top_density_name=top_density_name,
        output_file_path=ana_data.options.output,
    )
    plot_kde_cell_type_composition_along_NT_score(
        data_df=data_df,
        cell_types=cell_types,
        output_file_path=ana_data.options.output,
    )
    plot_hist_cell_type_composition_along_NT_score(
        data_df=data_df,
        cell_types=cell_types,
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

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found. Skip cell type loading in niche clusters.")
        return None
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found. Skip cell type loading in niche clusters.")
        return None

    # calculate cell type distribution in each niche cluster
    data_df = ana_data.meta_data_df.join(ana_data.cell_level_niche_cluster_assign)
    t = pd.CategoricalDtype(categories=ana_data.cell_type_codes["Cell_Type"], ordered=True)
    cell_type_one_hot = np.zeros(shape=(data_df.shape[0], ana_data.cell_type_codes.shape[0]))
    cell_type = data_df["Cell_Type"].astype(t)
    cell_type_one_hot[np.arange(data_df.shape[0]), cell_type.cat.codes] = 1  # N x n_cell_type
    cell_type_dis = np.matmul(
        data_df[ana_data.cell_level_niche_cluster_assign.columns].T, cell_type_one_hot
    )  # n_clusters x n_cell_types
    cell_type_dis_df = pd.DataFrame(cell_type_dis)
    cell_type_dis_df.columns = ana_data.cell_type_codes["Cell_Type"]
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    # nc_order
    nc_scores = cal_nc_scores(
        cell_level_niche_cluster_assign=ana_data.cell_level_niche_cluster_assign,
        reverse=ana_data.options.reverse,
        niche_cluster_score=ana_data.niche_cluster_score,
    )
    nc_order = [f"NicheCluster_{x}" for x in nc_scores.argsort()]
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

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found. Skip cell type composition in niche clusters visualization.")
        return None
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found. Skip cell type composition in niche clusters visualization.")
        return None

    # calculate cell type distribution in each niche cluster
    data_df = ana_data.meta_data_df.join(ana_data.cell_level_niche_cluster_assign)
    t = pd.CategoricalDtype(categories=ana_data.cell_type_codes["Cell_Type"], ordered=True)
    cell_type_one_hot = np.zeros(shape=(data_df.shape[0], ana_data.cell_type_codes.shape[0]))
    cell_type = data_df["Cell_Type"].astype(t)
    cell_type_one_hot[np.arange(data_df.shape[0]), cell_type.cat.codes] = 1  # N x n_cell_type
    cell_type_dis = np.matmul(
        data_df[ana_data.cell_level_niche_cluster_assign.columns].T, cell_type_one_hot
    )  # n_clusters x n_cell_types
    cell_type_dis_df = pd.DataFrame(cell_type_dis)
    cell_type_dis_df.columns = ana_data.cell_type_codes["Cell_Type"]
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    # nc_order
    nc_scores = cal_nc_scores(
        cell_level_niche_cluster_assign=ana_data.cell_level_niche_cluster_assign,
        reverse=ana_data.options.reverse,
        niche_cluster_score=ana_data.niche_cluster_score,
    )
    nc_order = [f"NicheCluster_{x.split()[-1]}" for x in cal_nc_order(cal_nc_order_index(nc_scores))]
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

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found. Skip cell type distribution across niche cluster.")
        return None
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found. Skip cell type distribution across niche cluster.")
        return None

    # calculate cell type distribution in each niche cluster
    data_df = ana_data.meta_data_df.join(ana_data.cell_level_niche_cluster_assign)
    t = pd.CategoricalDtype(categories=ana_data.cell_type_codes["Cell_Type"], ordered=True)
    cell_type_one_hot = np.zeros(shape=(data_df.shape[0], ana_data.cell_type_codes.shape[0]))
    cell_type = data_df["Cell_Type"].astype(t)
    cell_type_one_hot[np.arange(data_df.shape[0]), cell_type.cat.codes] = 1  # N x n_cell_type
    cell_type_dis = np.matmul(
        data_df[ana_data.cell_level_niche_cluster_assign.columns].T, cell_type_one_hot
    )  # n_clusters x n_cell_types
    cell_type_dis_df = pd.DataFrame(cell_type_dis)
    cell_type_dis_df.columns = ana_data.cell_type_codes["Cell_Type"]
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    # nc_order
    nc_scores = cal_nc_scores(
        cell_level_niche_cluster_assign=ana_data.cell_level_niche_cluster_assign,
        reverse=ana_data.options.reverse,
        niche_cluster_score=ana_data.niche_cluster_score,
    )
    nc_order = [f"NicheCluster_{x.split()[-1]}" for x in cal_nc_order(cal_nc_order_index(nc_scores))]
    # cell type distribution dataframe
    cell_type_dis_df = cell_type_dis_df.loc[nc_order]

    return plot_cell_type_dis_across_niche_cluster(
        cell_type_dis_df=cell_type_dis_df, output_file_path=ana_data.options.output
    )


def _resolve_fontsize(fontsize: Optional[Union[float, str]] = None, key: str = "font.size") -> float:
    """Resolve a font size to points.

    Relative sizes (``'large'``, ``'small'``, ...) and the ``matplotlib`` defaults are resolved
    against ``rcParams['font.size']``, so seaborn contexts (``sns.plotting_context``) are respected.

    Parameters
    ----------
    fontsize :
        Optional[Union[float, str]], the font size to resolve. Defaults to ``rcParams[key]``.
    key :
        str, the ``rcParams`` key holding the default font size.

    Returns
    -------
    float, the font size in points."""

    fontsize = mpl.rcParams[key] if fontsize is None else fontsize
    return mpl.font_manager.FontProperties(size=fontsize).get_size_in_points()


def _text_width(text: str, fontsize: Optional[float] = None) -> float:
    """Estimate the rendered width of ``text`` in inches.

    A rough average glyph width is enough here: it is only used to reserve figure margins for
    labels that matplotlib lays out after the figure size is fixed.

    Parameters
    ----------
    text :
        str, the text to measure.
    fontsize :
        Optional[float], font size in points. Defaults to ``rcParams['font.size']``.

    Returns
    -------
    float, the estimated width in inches."""

    return 0.5 * _resolve_fontsize(fontsize=fontsize) / 72 * len(text)


def _text_height(fontsize: float) -> float:
    """Return the vertical room in inches one line of text needs, leading included.

    Parameters
    ----------
    fontsize :
        float, font size in points.

    Returns
    -------
    float, the line height in inches."""

    return 1.6 * fontsize / 72


def _select_and_order(items: List[str], order: Optional[List[str]] = None, item_name: str = "item") -> List[str]:
    """Keep the entries listed in ``order``, in that order.

    Parameters
    ----------
    items :
        List[str], the available items.
    order :
        Optional[List[str]], the items to keep, in the wanted order. Defaults to all ``items`` in
        their original order.
    item_name :
        str, how the items are called in the warning about unknown entries.

    Returns
    -------
    List[str], the selected items."""

    if order is None:
        return items
    unknown = [item for item in order if item not in items]
    if len(unknown) > 0:
        warning(f"Unknown {item_name}(s) ignored: {unknown}.")
    return [item for item in order if item in items]


def _nc_order_from_anadata(ana_data: AnaData) -> Optional[List[str]]:
    """Return the niche clusters ordered along the niche trajectory (NT score).

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None or List[str], the ordered niche cluster names."""

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found. Niche clusters are kept in their original order.")
        return None

    nc_scores = cal_nc_scores(
        cell_level_niche_cluster_assign=ana_data.cell_level_niche_cluster_assign,
        reverse=ana_data.options.reverse,
        niche_cluster_score=ana_data.niche_cluster_score,
    )
    return [f"NicheCluster_{x.split()[-1]}" for x in cal_nc_order(cal_nc_order_index(nc_scores))]


def _cal_cell_type_dis_in_niche_clusters(
    ana_data: AnaData,
    cell_ids: Optional[pd.Index] = None,
) -> Optional[pd.DataFrame]:
    """Calculate the cell type distribution in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_ids :
        Optional[pd.Index], only count these cells (spots). Defaults to all cells.

    Returns
    -------
    None or pd.DataFrame, the cell type distribution (niche clusters x cell types)."""

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found.")
        return None
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found.")
        return None

    data_df = ana_data.meta_data_df.join(ana_data.cell_level_niche_cluster_assign)
    if cell_ids is not None:
        data_df = data_df.loc[cell_ids]
    if data_df.shape[0] == 0:
        warning("No cell found.")
        return None

    t = pd.CategoricalDtype(categories=ana_data.cell_type_codes["Cell_Type"], ordered=True)
    cell_type = data_df["Cell_Type"].astype(t)
    cell_type_one_hot = np.zeros(shape=(data_df.shape[0], ana_data.cell_type_codes.shape[0]))
    known = np.asarray(cell_type.cat.codes) >= 0  # cell types absent from the codes are not counted
    cell_type_one_hot[np.arange(data_df.shape[0])[known], np.asarray(cell_type.cat.codes)[known]] = 1
    cell_type_dis = np.matmul(
        data_df[ana_data.cell_level_niche_cluster_assign.columns].T, cell_type_one_hot
    )  # n_clusters x n_cell_types
    cell_type_dis_df = pd.DataFrame(cell_type_dis)
    cell_type_dis_df.columns = ana_data.cell_type_codes["Cell_Type"]
    return cell_type_dis_df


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

    Returns
    -------
    None or Tuple[pd.DataFrame, pd.Series]. The log2 fold change against the background
    (niche clusters x cell types) and the fraction of the data assigned to each niche cluster."""

    data_df = cell_type_dis_df.apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    background_df = data_df if background_dis_df is None else \
        background_dis_df.apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    background_df = background_df[[cell_type for cell_type in data_df.columns if cell_type in background_df.columns]]
    if data_df.shape[1] == 0 or background_df.to_numpy().sum() <= 0:
        warning("No positive cell type distribution values found. Skip cell type enrichment visualization.")
        return None

    cluster_size = data_df.sum(axis=1)
    if (cluster_size <= 0).any():
        warning(f"Empty niche cluster(s) detected: {list(cluster_size[cluster_size <= 0].index)}. They are dropped.")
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

    shown_cell_types = _select_and_order(items=valid_cell_types, order=cell_type_order, item_name="cell type")
    shown_niche_clusters = _select_and_order(
        items=log2_fold_change_df.index.tolist(), order=niche_cluster_order, item_name="niche cluster"
    )
    if len(shown_cell_types) == 0 or len(shown_niche_clusters) == 0:
        warning("Nothing to show. Skip cell type enrichment visualization.")
        return None

    return log2_fold_change_df.loc[shown_niche_clusters, shown_cell_types], cluster_size / cluster_size.sum()


def _format_cell_type_enrichment_log2fc(log2_fold_change: float) -> str:
    """Format a log2 fold change for the in-cell annotations."""

    if not np.isfinite(log2_fold_change):
        return "-inf"
    return f"{log2_fold_change:.1f}"


def _format_niche_cluster_enrichment_labels(
    niche_clusters: List[str],
    cluster_fraction: pd.Series,
    niche_cluster_names: Optional[Dict[str, str]] = None,
    show_cluster_size: bool = True,
) -> List[str]:
    """Build row labels combining the short niche cluster name, an optional alias and its size."""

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
    coordinates) and the title and subtitle paddings in points (``title_pad`` and ``subtitle_pad``)."""

    n_rows, n_cols = len(row_labels), len(col_labels)
    subtitle_height, title_height = _text_height(subtitle_fontsize), _text_height(title_fontsize)
    cbar_height = _text_height(subtitle_fontsize)  # thickness of the colorbar itself
    # from the heatmap upwards: subtitle, title, gap, colorbar tick labels, colorbar, colorbar label, pad
    header_height = subtitle_height + title_height + 4 * _text_height(subtitle_fontsize) + cbar_height
    left = _text_width(text=max(row_labels, key=len), fontsize=_resolve_fontsize(key="ytick.labelsize")) + 0.15
    tick_fontsize = _resolve_fontsize(key="xtick.labelsize")
    bottom = 0.5 * _text_width(  # x tick labels are rotated by 30 degrees
        text=max(col_labels, key=len), fontsize=tick_fontsize
    ) + 1.2 * _text_height(tick_fontsize)
    # 0.045 inch per point keeps the default 0.45 inch cell at the default 10 pt tick font
    cell_size = 0.045 * tick_fontsize if cell_size is None else cell_size
    title_width = _text_width(text=title, fontsize=title_fontsize)
    subtitle_width = _text_width(text=subtitle, fontsize=subtitle_fontsize)
    cbar_label_width = _text_width(text=cbar_label, fontsize=subtitle_fontsize)

    if figsize is None:
        heatmap_width, heatmap_height = cell_size * n_cols, cell_size * n_rows
        cbar_width = min(heatmap_width, max(cbar_label_width, 1.8))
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
        cbar_width = min(heatmap_width, max(cbar_label_width, 1.8))

    # the colorbar sits above the title, right aligned with the heatmap
    cbar_bottom = bottom + heatmap_height + subtitle_height + title_height + 2 * _text_height(subtitle_fontsize)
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
    expected by chance, 1 means twice as abundant and -1 half as abundant. Colors are centered at
    0 and only clearly enriched or depleted cells are annotated, to keep the figure readable.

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
    None or Tuple[plt.Figure, List[plt.Axes]]. The axes list is ``[ax_heatmap, ax_colorbar]``."""

    if annotate_threshold < 0:
        raise ValueError("annotate_threshold must be a non-negative log2 fold change.")
    if vmin is not None and vmin >= center:
        raise ValueError("vmin must be a log2 fold change below `center`.")
    if vmax is not None and vmax <= center:
        raise ValueError("vmax must be a log2 fold change above `center`.")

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
    # Niche clusters without any cell of a cell type have no finite log2; floor them at the lowest value.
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

    title_fontsize = _resolve_fontsize(fontsize=title_fontsize, key="axes.titlesize")
    subtitle_fontsize = 0.8 * title_fontsize if subtitle_fontsize is None else _resolve_fontsize(subtitle_fontsize)
    annot_fontsize = subtitle_fontsize if annot_fontsize is None else _resolve_fontsize(annot_fontsize)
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
        annot=annot,
        fmt="",
        annot_kws={"fontsize": annot_fontsize},
        linewidths=linewidths,
        linecolor="white",
        square=True,
        cbar_ax=ax_cbar,
        cbar_kws={"orientation": "horizontal"},
    )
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

    if output_file_path is not None:
        fig.savefig(f"{output_file_path}/cell_type_enrichment_in_niche_clusters.pdf", transparent=True)
        plt.close(fig)
        return None
    else:
        return fig, [ax, ax_cbar]


def plot_cell_type_enrichment_in_niche_clusters_from_anadata(
    ana_data: AnaData,
    cell_type_order: Optional[List[str]] = None,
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

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.
    cell_type_order :
        Optional[List[str]], cell types to show, in the wanted order. Defaults to all cell types.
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
    None or Tuple[plt.Figure, List[plt.Axes]]."""

    cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(ana_data=ana_data)
    if cell_type_dis_df is None:
        warning("Skip cell type enrichment in niche clusters visualization.")
        return None
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)
    if niche_cluster_order is None:
        niche_cluster_order = _nc_order_from_anadata(ana_data=ana_data)

    return plot_cell_type_enrichment_in_niche_clusters(
        cell_type_dis_df=cell_type_dis_df,
        cell_type_order=cell_type_order,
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
    returned, when an output directory is set."""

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
        niche_cluster_order = _nc_order_from_anadata(ana_data=ana_data)

    output = []
    for sample in ana_data.meta_data_df["Sample"].unique():

        cell_type_dis_df = _cal_cell_type_dis_in_niche_clusters(
            ana_data=ana_data,
            cell_ids=ana_data.meta_data_df[ana_data.meta_data_df["Sample"] == sample].index,
        )
        if cell_type_dis_df is None:
            warning(f"Skip cell type enrichment in niche clusters visualization for sample {sample}.")
            continue

        result = plot_cell_type_enrichment_in_niche_clusters(
            cell_type_dis_df=cell_type_dis_df,
            background_dis_df=background_dis_df,
            cell_type_order=cell_type_order,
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


def plot_cell_type_with_niche_cluster(ana_data: AnaData) -> None:
    """Plot all visualization of cell type in each niche cluster.

    Parameters
    ----------
    ana_data :
        AnaData, the data for analysis.

    Returns
    -------
    None."""

    if ana_data.cell_level_niche_cluster_assign is None:
        warning("No niche cluster assign data found. Skip cell type with niche cluster visualization.")
        return None
    if ana_data.cell_type_codes is None:
        warning("No cell type codes found. Skip cell type with niche cluster visualization.")
        return None

    # calculate cell type distribution in each niche cluster
    data_df = ana_data.meta_data_df.join(ana_data.cell_level_niche_cluster_assign)
    cell_type_dis = np.matmul(
        data_df[ana_data.cell_level_niche_cluster_assign.columns].T, ana_data.cell_type_coding
    )  # n_clusters x n_cell_types
    cell_type_dis_df = pd.DataFrame(cell_type_dis)
    cell_type_dis_df.columns = ana_data.cell_type_codes["Cell_Type"]
    if ana_data.options.output is not None:
        cell_type_dis_df.to_csv(f"{ana_data.options.output}/cell_type_dis_in_niche_clusters.csv", index=False)

    # nc_order
    nc_scores = cal_nc_scores(
        cell_level_niche_cluster_assign=ana_data.cell_level_niche_cluster_assign,
        reverse=ana_data.options.reverse,
        niche_cluster_score=ana_data.niche_cluster_score,
    )
    nc_order = [f"NicheCluster_{x.split()[-1]}" for x in cal_nc_order(cal_nc_order_index(nc_scores))]
    # cell type distribution dataframe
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
