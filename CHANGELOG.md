# Change log

## [2.1.3] - XXXX-XXXX-XX

Added:

- `plot_cell_type_enrichment_in_niche_clusters` to show the log2 cell type enrichment of each niche cluster against a background composition, and its `_from_anadata` and `_by_sample_from_anadata` variants
- `cell_type_merge_dict` in the base, AnaData and per-sample enrichment plots to sum original cell-type abundances in both foreground and background before calculating enrichment. Unmapped types remain hidden denominator inputs; `cell_type_order` selects merged group names
- `plot_cell_type_enrichment_in_niche_clusters_from_scratch` for custom categorical annotations or wide cell-type counts/fractions and hard/soft cluster memberships. Align inputs by observation ID, silently ignore extra IDs and independently fall back to stored assignments or annotations. No NT scores, NN weights or coordinate files are required
- `resolve_fontsize`, `text_width`, `text_height` and `select_and_order` helpers in `analysis.utils`, and `cal_nc_order_from_anadata` in `analysis.niche_cluster`
- `AnaData.cell_type_coding_df` to load and cache cell-type coding with observation IDs and cell-type names
- `cell_type_merge_dict` in the AnaData composition violin, KDE and histogram wrappers to combine original cell types into named groups, including anchor-cell/spot counts in the violin count panel. Unknown members warn and are ignored; invalid mappings, overlapping groups and conflicting names are rejected
- `plot_violin_cell_type_composition_along_NT_score_from_scratch` and matching KDE/histogram APIs to rebuild composition from saved NN niche weights with supplied NT scores and custom categorical annotations or wide cell-type counts/fractions. Select score and annotation columns with `value_col` and `annotation_col`; custom recomputation uses sample-filtered metadata IDs and does not require coordinate files. Metadata must retain the original within-sample NN observation order
- `cut` in the composition violin function and its AnaData/scratch wrappers. The default `cut=0` trims each type's outlines, fills and baseline to the NT-score range of retained observations with positive composition; positive values extend by that type's weighted KDE bandwidth. Exact endpoints and singleton/identical-score supports are handled without changing composition denominators or anchor counts
- Regression tests for cell- and spot-level composition plots, input preparation, ordering, merged groups, scratch plotting, independent AnaData fallbacks, artist keyword arguments and saved outputs; enrichment tests cover merged foreground/background abundances, custom inputs, sample backgrounds and figure layout
- Run manifests: `ONTraC_NN`, `ONTraC_GNN` and `ONTraC_NT` (and the combined commands) write `ontrac_<step>_manifest.yaml` into their output directory, recording the ONTraC version, command, parameters, upstream directories with their run ids, and every file the step wrote with its size. The status is `running` until the step ends as `completed` or `failed`
- `ONTraC_GNN`, `ONTraC_GT` and `ONTraC_NT` check `--NN-dir`/`--GNN-dir` before starting: the run must have completed, its outputs must be unchanged and every needed file must be present. Version differences and a GNN directory trained on another NN run are warnings; directories from older ONTraC without a manifest only get a file-existence check
- The step functions `gnn` and `niche_trajectory_construct` run the same check when called directly from Python and raise `StepDirError` (a `ValueError` subclass) before creating any output

Changed:

- Reuse the helpers above across the analysis plotting functions instead of repeating the cell type distribution and niche cluster ordering code in each of them
- Refactor the base composition violin, KDE and histogram functions to accept separate, prevalidated `ct_composition_df` and `NT_score_df` tables. The violin also takes a `cell_types_counts_df` table with a `count` column. Data validation, cleaning and alignment now belong to the AnaData wrappers and shared preparation helpers
- Use `cell_type_order` as the single display-subset and ordering control. Keep `order` and `show_categories` as keyword-only deprecated aliases in the AnaData wrappers, with priority `cell_type_order` > `order` > `show_categories`; remove these aliases and `cell_types` from the base composition plot signatures
- Use `Niche_NTScore` for AnaData composition plots and match KDE/histogram x-axis labels to the selected score column
- Expand private cell-type analysis helper docstrings with parameter, return-value and processing details
- Merged composition plots use new group names for `cell_type_order` and `palette`, and violin plots also use them for `violin_width_scale`. Unmapped original types stay hidden but contribute to denominators; KDE and histogram plots include them in gray `others` unless `renormalize_shown=True`. KDE/histogram merging does not require violin count data, and `cell_type_merge_dict=None` preserves existing behavior
- Place `cell_type_merge_dict` immediately after `cell_type_order` in the three AnaData composition plot wrappers. Only `ana_data` and `cell_type_order` accept positional arguments; all remaining plot controls are keyword-only
- The scratch APIs independently fall back to `ana_data.NT_score` when `NTScore_df=None` and warn before using stored composition when `cell_type_annotation_df=None`. Both parameters default to None. Align supplied data by observation ID, silently ignore extra IDs, and exclude invalid scores only as plotted centers while retaining annotated neighbors. Custom annotations must cover all NN observations; violin bars use retained-anchor counts, and stored-composition KDE/histogram plots do not require count data
- Place `cut` immediately after `grid_size` in all three composition violin APIs, and `x_grid` immediately after `grid_size` in the private composition-density helper. Subsequent base-function/helper controls are keyword-only; AnaData/scratch wrapper positional arguments remain unchanged. Update docstrings and regression tests for parameter ordering, support boundaries, bandwidth extensions, filtering, merges, scratch reconstruction and transparent outputs
- Place `cell_type_merge_dict` immediately after `cell_type_order` in the base, AnaData and per-sample enrichment APIs, with remaining plot controls keyword-only. Share merge validation with composition plotting and retain original cell-type columns in saved distribution tables
- Speed up the cell type distribution in niche clusters, the cost of which dominates the enrichment and distribution plots on large datasets. Aggregate categorical cell-type labels with one `np.bincount` per niche cluster instead of building an observations-by-cell-types one-hot matrix and multiplying it, select observation IDs instead of copying every metadata column, skip the per-column `pd.to_numeric` pass for tables that are already numeric, skip realignment and the ID lookup when the index already matches, validate weights and abundances with `min`/`max` reductions instead of full boolean temporaries, and group sample IDs once in the per-sample wrapper. `plot_cell_type_enrichment_in_niche_clusters_from_anadata` runs about 3x faster and its categorical aggregation about 8x faster at 500,000 cells, 10 niche clusters and 40 cell types, and the one-hot matrix is no longer allocated. Results, warnings and raised errors are unchanged
- Annotate only the enrichment heatmap cells that show a label, instead of letting seaborn attach one `Text` per cell and measure every one of them in each layout pass. Cell labels keep seaborn's own contrast rule through a local `_relative_luminance`, are excluded from tight-bounding-box passes because they sit inside the heatmap axes, and `_fit_cell_type_enrichment_figure` no longer forces an extra full draw before measuring. An 80 x 300 heatmap renders about 3x faster with the same figure size, axes positions and rendered output
- Report duplicate cell-type names in `cell_type_code.csv` as a `ValueError` naming unique, non-missing IDs and column names, instead of letting the underlying `pd.Categorical` category check surface its own message

Fixed:

- Respect `niche_cluster_order` when warning about empty niche clusters in enrichment plots. Drop unselected empty clusters silently while retaining warnings for requested empty clusters, the full enrichment background and cluster-size fractions
- handle None output path in `plot_niche_cluster_connectivity_bysample_from_anadata`
- Align composition and NT-score tables by observation ID and exclude missing, non-numeric and infinite NT scores before plotting or calculating count bars
- Calculate violin count bars from metadata cell-type counts for cell-level data and coding-table sums for spot-level data, using only observations with valid NT scores
- Preserve hidden cell types in composition denominators; KDE and histogram plots group them as gray `others` unless `renormalize_shown=True`
- Skip unusable composition inputs with warnings and keep the analysis pipeline working when violin count data are unavailable
- Preserve niche-cluster assignment names and align anchor annotations by ID when aggregating enrichment abundances; use stored cell-type coding for spot-level data instead of dominant labels
- Keep absent merged groups at the depleted end of the enrichment color scale and automatically fit headers, tick labels and colorbars when only one or two groups are displayed
- A mistyped required input directory (`--NN-dir`, `--GNN-dir`, `--NT-dir`) is rejected instead of being created as an empty directory, and a missing meta data file now names the likely wrong `--NN-dir`

## [2.1.2] - 2026-July-27

Changed:

- `torch` dependency to `~=2.9.1`
- Numerical results may differ slightly from v2.1.1 due to the `torch` upgrade. Seeded runs stay bitwise reproducible within a `torch` version, but not across versions.

Fixed:

- Security issue caused by pytorch

## [2.1.1] - 2026-July-1

Changed:

- Enhance seed setting for deterministic algorithms

## [2.1.0.post4] - 2026-Jun-12

Changed:

- Update default value of `renormalize_shown` to False in plotting functions.

## [2.1.0.post3] - 2026-Jun-11

Added:

- Per-cell-type scaling for violin plots of cell type composition along the trajectory through `violin_width_scale` parameter.

Fixed:

- `KDE` and `Hist` plots now include an `Others` cell type when show_categories is used, preserving the true cell type composition.

## [2.1.0.post2] - 2026-Jun-10

Removed:

- `cell_types` parameter in `cell type composition` funcs

## [2.1.0.post1] - 2026-Jun-8

Changed:

- Default order of cell type in KDE and hist form visualization of cell type composition to be same as violin form (by their weighted NT score)

Fixed:

- Wrong cell type order for `cell_type_code.csv` and following `cell type composition` and visualization part for spot-level data

## [2.1.0] - 2026-Jun-8

Added:

- Visualization of cell type composition for spot-level data
- `**kwagrs` for some visualization functions

Changed:

- Replace visualization tools "cell type along trajectory" with "cell type composition laong trajectory"

## [2.0.10] - 2026-Oct-25

Fixed:

- Raw gene-by-spot counts can be deconvolved without kernel adjustment; Python only reads the cell-type expression output when requested.
- Omitting the optional cell-type expression output no longer creates a file named `NA` in the R step.
- STdeconvolve failures now stop preprocessing immediately, and Rscript arguments preserve paths containing spaces.

## [2.0.9.post1] - 2026-Apr-22

Fixed:

- Dependency error caused by an outdated version of `umap-learn`

## [2.0.9] - 2026-Apr-6

Added:

- More options for NT score spatail visualization
- Automatically generate website ready API reference markdown files

Changed:

- More detail and structured docstrings for API refereces

## [2.0.8] - 2025-Dec-11

Changed:

- Fix random seed/state in functions handling expression input located in `expression.py` to solve reproducibility issue

## [2.0.7.post3] - 2025-Oct-21

Fixed:

- Unexpected cell type-based analysis for low resolution dataset

## [2.0.7.post2] - 2025-Oct-20

Fixed:

- Wrong deconvoluted input files validation logic introduced in `v2.0.7`

## [2.0.7.post1] - 2025-Oct-6

Changed:

- Optparser unit test

## [2.0.7] - 2025-Oct-6

Added:

- `cal_nc_feat_from_anadata` function
- Handle removed input options for `ONTraC_analysis`

## [2.0.6] - 2025-Aug-28

Fixed:

- Bugs in cell type composition loading

## [2.0.5] - 2025-Aug-27

Fixed:

- Mismatch default values in training parameters validation

## [2.0.4] - 2025-Aug-27

Fixed:

- Options validate process in interactive mode

## [2.0.3] - 2025-Aug-25

Change:

- Accelerate cell type composition loading via new methods

## [2.0.2] - 2025-July-24

Fixed:

- Bugs when handling spot-level dataset

## [2.0.1] - 2025-June-25

Removed:

- `equal_space` option

## [2.0.0] - 2025-June-24

Added:

- Flexible cell type coding module
  - gene expression, embeddings, low resolution expression, and deconvoluted cell_type X gene
- Support to low resolution dataset
- Support to deconvoluted results as input
- Visualization for adjusted cell type composition
- Weighted NT score assign for niche clusters
- Visualization of cell clustering results

Changed:

- Updated default values for train loss weights
- Modified purity loss calculation to be independent of cell type number
- Default value of `MODULARITY_LOSS_WEIGHT` changed to 1
- Default value of `PURITY_LOSS_WEIGHT` changed to 30
- Default value of `BETA` changed to 0.3

## [1.2.3.post1] - 2026-Mar-12

Fixed:

- typos

## [1.2.3] - 2025-Sep-23

Added:

- kwargs for `plot_cell_type_composition_along_trajectory_from_anadata` and `plot_cell_type_composition_along_trajectory`

Fixed:

- `cell_types` logic in `plot_cell_type_composition_along_trajectory_from_anadata`

## [1.2.2] - 2025-June-10

Changed:

- Tutorials to website

Fixed:

- Security issue caused by pytorch

## [1.2.1] - 2025-June-8

Added:

- Calculation of correlations between features and trajectory

## [1.2.0] - 2025-June-3

Added:

- Trajectory based plots
  - Cell type composition dynamic along niche trajectory
  - Gene expression (or other features) dynamic along niche trajectory
- Calculation of cell type counts within each niche

## [1.1.5.post2] - 2025-May-6

Fixed:

- Resolved bug in regularization loss calculation for multi-sample batch

## [1.1.5] - 2025-Apr-14

Added:

- Output file `niche_hidden_features.csv.gz` in `GNN_dir`, which is also available as the `niche_hidden_features` attribute in the `AnaData` class.
- Tests for IO options preparation
- Niche cluster similarity visualization
- `figscale` to control graph-based plots

Changed:

- Dir options for `ONTraC_analysis` become optional
- Automatically set suppression options in ONTraC_analysis when GNN_dir or NT_dir is not specified
- Limit k (niche cluster number) no more than 10.

Fixed:

- Security issue caused by pytorch

Removed:

- Output named `consolidate_s.csv.gz` in `GNN_dir` to avoid ambiguity. Please use `niche_level_niche_cluster.csv.gz` instead.
- Output named `cell_NTScore.csv.gz` and `niche_NTScore.csv.gz` in `NT_dir` to avoid ambiguity. Please use `NTScore.csv.gz` instead.
- Conda build workflow due to torch do not support it any more

## [1.1.4] - 2025-Mar-5

Changed:

- Update dependencies
- Refactor the I/O options module
- Refactor the I/O options validation in integrate to be based on optparser
- Uniform default colors of cell types for different cell type related visulization

Fixed:

- Niche cluster size calculation in `plot_niche_cluster_connectivity_bysample_from_anadata`
- Different color palette in `plot_spatial_cell_type_distribution_dataset` with multiple samples

## [1.1.3] - 2025-Jan-15

Changed:

- Make niche cluster visualization no longer dependent on NT score

## [1.1.2] - 2025-Jan-12

Added:

- Node size legend in niche cluster connectivities visualization

Changed:

- Make node color legend optional in niche cluster connectivities visualization

## [1.1.1] - 2025-Jan-6

Fixed:

- Wrong processing for sample name using int

## [1.1.0] - 2024-Nov-24

Changed:

- Make options and modules' name consistent
  - NN/niche network
  - GNN/graph neural network
  - NT/niche trajectory
  - Rename `createDataSet` to `ONTraC_NN`
  - Rename `NicheTrajectory` to `ONTraC_NT`
  - Rename `ONTraC_GP` to `ONTraC_GT`
- Refine the optparser structures
- Extract preprocessing modules

## [1.0.7] - 2024-Oct-23

Added:

- Niche cluster connectivity visualization for each sample
- Node colorbar for cluster connectivity visualization
- `scale factor` controlling the size of spatial-based plots
- `N_GCN_LAYERS` controlling the number of GCN layers in the model

Changed:

- Make `log` file optional for `ONTraC_analysis`

Fixed:

- Issues caused `ONTraC_GNN` still need dataset input

## [1.0.6] - 2024-Sep-20

Added:

- `ONTraC_GNN` for running GNN only
- GNN parameters group validation
- More functions descriptions under GNN part
- Transparent edges and colorbar for niche cluster connectivities visualization
- `TSP` method for Niche Trajectory construction

Changed:

- rename `GP` to `ONTraC_GP`

Fixed:

- Loading dataset error in `NicheTrajectory`
- Log printing error on Windows

## [1.0.5] - 2024-Sep-8

Added:

- Niche trajectory visualization suppression parameter

## [1.0.4] - 2024-Sep-3

Added:

- Integrate mudole with other workflow

## [1.0.3] - 2024-Aug-25

Added:

- GitHub conda building workflow

## [1.0.2] - 2024-Aug-21

Added:

- test module
- GitHub pytest workflow

## [1.0.1] - 2024-July-30

Added:

- `citation` info

## [1.0.0] - 2024-July-10

Added:

- `N_LOCAL` parameter
- Parameters validation for `niche_net_constr`

Changed:

- Support Python 3.10 and 3.12
- Refined Package structures
- Change the name of `NTScore` to `NicheTrajectory`
- Skip violinplot about cell type density along NT score in case of more than 100 cell types input

## [0.0.9] - 2024-Jun-20

Changed:

- Make the default value of beta consistent with our paper
- Update tutorials

Fixed:

- Input table handling: support int format for sample

## [0.0.8] - 2024-Jun-10

Added:

- Cell type composition visualization suppression parameter
- Niche cluster loadings visualization suppression parameter

Added:

- Cell type composition visualization suppression parameter
- Niche cluster loadings visualization suppression parameter

Changed:

- Instruction for `analysis` installation
- Make log file and train loss in `analysis` part optional
- Get `edge_index` directly in `niche_net_constr` module
- Make losses name consistent with the paper

Fixed:

- Incorrect version display

## [0.0.7] - 2024-May-13

Added:

- Citation information
- New parameter `sample` in `analysis` module for plotting by sample
- Multiple cell type check in input data
- More detailed log output

Changed:

- Flexible figure size for some visualization
- IO options validation and output directories creation logic
- Device validate and use logic
- dataset load logic

Fixed:

- Fixed cell type composition read in analysis
- SpatialOmicsDataset using old saved data

Removed:

- Moved example dataset to Zenodo

## [0.0.6] - 2024-May-5

Added:

- Added `ONTraC_analysis` and `analysis` module
- Added `niche cluster` part in `GP.py`
- Added version information at the top of the output

Changed:

- Update package structures
- Update imports in `createDataSet.py`, `GP.py`, and `NTScore.py`
- Update package buildup settings in `pyproject.toml` and `MANIFEST.in`

Fixed:

- Fixed bug in `createDataSet.py`

## [0.0.5] - 2024-Apr-25

Added:

- Added `installation` tutorial
- Added `reproducible codes` for paper

Changed:

- Refactored the `pyproject.toml` according to setuptools
- Rename losses name to make them consistent with paper

Removed:

- Removed Unused imports and files
- Removed `setup.py`

## [0.0.4] - 2024-Apr-16

Added:

- Added `simulation` data and tutorial
- Added `niche cluster` information output
- Added `niche cluster` tutorial
- Added duplicate `Cell_ID` handle

Changed:

- Make this repository public

Fixed:

- Fixed errors when there is only 1 sample for `post-analysis` tutorial

## [0.0.3] - 2024-Apr-2

Added

- Added `post-analysis` tutorial

Changed:

- Updated dependent packages information
- Updated installation tutorial
- Updated `stereo-seq` example

## [0.0.2] - 2024-Mar-12

Added

- Added package description
- Added `.gitignore` to remove unnecessary files
- Added `ONTraC` for running all steps together
- Added `NTScore` for generating NTScore from GNN output
- Added pip installation support

Changed:

- New environment constructions
- Running process
- Uniform parameters control
- Output directories
- `createDataSet` generate cell type composition and GNN input from raw input
- Input data format
