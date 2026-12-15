"""This module contains API to use R-based deconvolution method STdeconvolve for ONTraC."""

import subprocess
from importlib import resources
from pathlib import Path
from typing import Union

import pandas as pd


def apply_STdeconvolve(
    NN_dir: Union[str, Path], exp_df: pd.DataFrame, ct_num: int, gen_ct_embedding: bool = False
) -> pd.DataFrame:
    """Apply STdeconvolve to spot-level data.

    Parameters
    ----------
    NN_dir :
        Niche network directory.
    exp_df :
        Raw expression DataFrame.  #gene x #spot
    ct_num :
        Number of cell types.
    gen_ct_embedding :
        Generate the cell type expression file used for kernel adjustment.
        When False, only the spot-by-cell-type composition file is required.

    Returns
    -------
    Deconvoluted composition DataFrame.  #spot x #cell_type

    Raises
    ------
    subprocess.CalledProcessError
        If STdeconvolve exits unsuccessfully."""

    # save expression matrix in csv format
    exp_matrix_file = f"{NN_dir}/filtered_spot_exp.csv.gz"
    exp_df.to_csv(exp_matrix_file, index=True, header=True, compression="gzip")

    spot_x_cell_type_file = "spot_x_celltype_deconvolution.csv"
    ct_x_gene_file = "celltype_x_gene_deconvolution.csv"

    with resources.path("ONTraC.external", "STdeconvolve.R") as stdeconvolve_script_path:
        cmd = [
            "Rscript",
            str(stdeconvolve_script_path),
            exp_matrix_file,
            str(ct_num),
            str(NN_dir),
            spot_x_cell_type_file,
        ]
        if gen_ct_embedding:
            cmd.append(ct_x_gene_file)
        subprocess.run(cmd, check=True)

    # handle deconvoluted results
    # 1) The first output column from STdeconvolve is missing a header
    # 2) "-" in spot_id will be converted to "."
    # SECTION: Normalize spot_x_cell_type_file output
    spot_x_cell_type_df = pd.read_csv(Path(NN_dir).joinpath(spot_x_cell_type_file))
    spot_x_cell_type_df.index = exp_df.columns
    spot_x_cell_type_df.to_csv(
        Path(NN_dir).joinpath(spot_x_cell_type_file), index=True, header=True, index_label="Spot_ID"
    )
    # SECTION: Normalize the optional cell type expression output
    if gen_ct_embedding:
        ct_x_gene_df = pd.read_csv(Path(NN_dir).joinpath(ct_x_gene_file))
        ct_x_gene_df.to_csv(Path(NN_dir).joinpath(ct_x_gene_file), index=True, header=True, index_label="Cell_Type")

    # load deconvoluted cell type composition data
    ct_coding_df = pd.read_csv(Path(NN_dir).joinpath(spot_x_cell_type_file), index_col=0)

    return ct_coding_df
