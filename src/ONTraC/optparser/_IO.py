"""I/O argument parsing and validation for ONTraC."""

import os
import sys
from optparse import OptionGroup, OptionParser, Values
from typing import Dict, List, Optional, Sequence

from ..log import *
from ..manifest import check_input_dirs, describe_dir_problems, warn_once


class IOOption:
    """Descriptor for one logical CLI I/O option.

        Attributes
        ----------
    name
        str
            Canonical option key (for example ``NN_dir`` or ``meta_input``).
    attr
        str
            Requirement level, such as ``required``, ``optional``, or ``overwrite``.
    """

    def __init__(self, name: str, attr: str):
        """
                I/O option class.

                Parameters
                ----------
        name :
            str
                    Name of the I/O option.
        attr :
            str
                    Attribute of the I/O option.

                Returns
                -------
                None
        """
        self.name = name
        self.attr = attr


class IOOptionsCollection:
    """Container that tracks and validates available I/O option descriptors."""

    def __init__(self):
        """
        I/O options collection class.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._iooptions = {}  # Maps name to IOOption instance

    def add(self, io_option: IOOption) -> None:
        """
                Add an I/O option.

                Parameters
                ----------
        io_option :
            IOOption
                    I/O option instance.

                Returns
                -------
                None
        """
        if io_option.name in self._iooptions:
            raise ValueError(f"{io_option.name} already exists.")
        self._iooptions[io_option.name] = io_option

    def has_io_option(self, name: str) -> bool:
        """
                Check if an I/O option exists.

                Parameters
                ----------
        name :
            str
                    Name of the I/O option.

                Returns
                -------
                bool
                    True if the I/O option exists, False otherwise.
        """
        return name in self._iooptions

    def get_io_option_attr(self, name: str) -> str:
        """
                Get the attribute of an I/O option.

                Parameters
                ----------
        name :
            str
                    Name of the I/O option.

                Returns
                -------
                str
                    Attribute of the I/O option.
        """
        if name not in self._iooptions:
            raise ValueError(f"{name} does not exist.")
        return self._iooptions[name].attr


def io_dicts_to_io_options_collection(io_dicts: Dict[str, List[str]]) -> IOOptionsCollection:
    """
        Convert a dictionary of I/O options to an IOOptionsCollection instance.

        Parameters
        ----------
    io_dicts :
        Dict[str, List[str]]
            Dictionary of I/O options.

        Returns
        -------
        IOOptionsCollection
            I/O options collection instance.
    """
    ioc = IOOptionsCollection()
    for module, io_options in io_dicts.items():
        for io_option in io_options:
            ioc.add(IOOption(name=io_option, attr=module))
    return ioc


def add_IO_options_group(optparser: OptionParser, io_options: Optional[Dict[str, List[str]]]) -> None:
    """
        Add I/O options group to optparser.

        Parameters
        ----------
    optparser :
        OptionParser
            OptionParser object.
    io_options :
        Dict[str, List[str]]
            List of I/O options.

        Returns
        -------
        None
    """
    if io_options is None:
        return
    else:  # only list of I/O options needed
        ioc = io_dicts_to_io_options_collection(io_options)
    # I/O options group
    group_io = OptionGroup(optparser, "IO")

    # directories
    if ioc.has_io_option("NN_dir"):
        group_io.add_option("--NN-dir", dest="NN_dir", type="string", help="Directory for niche network outputs.")
    if ioc.has_io_option("GNN_dir"):
        group_io.add_option("--GNN-dir", dest="GNN_dir", type="string", help="Directory for the GNN output.")
    if ioc.has_io_option("NT_dir"):
        group_io.add_option("--NT-dir", dest="NT_dir", type="string", help="Directory for the niche trajectory output.")
    if ioc.has_io_option("output"):
        group_io.add_option("-o", "--output", dest="output", type="string", help="Directory for analysis output.")

    # input files
    if ioc.has_io_option("input"):
        if ioc.get_io_option_attr("input") == "required":  # ONTraC & ONTraC_NN
            group_io.add_option(
                "--meta-input",
                dest="meta_input",
                type="string",
                help=(
                    "Metadata CSV. Each row is a cell and the first column should be "
                    "Cell_ID. Coordinates x/y and Sample are required."
                ),
            )
            group_io.add_option(
                "--exp-input",
                dest="exp_input",
                type="string",
                default=None,
                help=(
                    "Normalized expression CSV (#cell x #gene) with Cell_ID in the first column. "
                    "If omitted, Cell_Type must exist in meta data."
                ),
            )
            group_io.add_option(
                "--embedding-input",
                dest="embedding_input",
                type="string",
                default=None,
                help="Embedding file in csv format. The first column should be the cell name with column name Cell_ID.",
            )
            group_io.add_option(
                "--low-res-exp-input",
                dest="low_res_exp_input",
                type="string",
                default=None,
                help="Gene X spot matrix in csv format for low-resolution dataset.",
            )
            group_io.add_option(
                "--deconvoluted-ct-composition",
                dest="deconvoluted_ct_composition",
                type="string",
                default=None,
                help=("Deconvoluted spot-by-cell-type composition CSV with Spot_ID in the first column."),
            )
            group_io.add_option(
                "--deconvoluted-exp-input",
                dest="deconvoluted_exp_input",
                type="string",
                default=None,
                help=(
                    "Deconvoluted cell-type expression CSV. First column should match the "
                    "cell-type names used in deconvoluted_ct_composition."
                ),
            )
        elif ioc.get_io_option_attr("input") == "removed":  # ONTraC_analysis only
            group_io.add_option(
                "--meta-input",
                dest="meta_input",
                type="string",
                help="This option is no longer required and will be removed in v3.0.",
            )

    if ioc.has_io_option("log"):
        group_io.add_option("-l", "--log", dest="log", type="string", help="Log file.")

    # deprecated options
    if ioc.has_io_option("NN_dir"):
        group_io.add_option(
            "--preprocessing-dir",
            dest="preprocessing_dir",
            type="string",
            help="This option will be deprecated from v3.0. Please use --NN-dir instead.",
        )
    if ioc.has_io_option("NT_dir"):
        group_io.add_option(
            "--NTScore-dir",
            dest="NTScore_dir",
            type="string",
            help="This option will be deprecated from v3.0. Please use --NT-dir instead.",
        )
    if ioc.has_io_option("input"):
        group_io.add_option(
            "-d",
            "--dataset",
            dest="dataset",
            type="string",
            help="This option will be deprecated from v3.0. Please use --meta-input instead.",
        )

    optparser.add_option_group(group_io)


def validate_io_options(
    options: Values, io_options: Optional[Dict[str, List[str]]] = None, optparser: Optional[OptionParser] = None
) -> None:
    """Validate IO options from a OptParser object.

        Parameters
        ----------
    options :
        Values
            Options object.
    io_options :
        Dict[str, List[str]]
            List of I/O options.
    optparser :
        OptionParser
            OptionParser object.

        Returns
        -------
        None
    """

    if io_options is None:
        return
    else:
        ioc = io_dicts_to_io_options_collection(io_options)

    if ioc.has_io_option("NN_dir"):
        # deprecated `preprocessing_dir` check
        if getattr(options, "preprocessing_dir", None) is not None and getattr(options, "NN_dir", None) is None:
            warning("The --preprocessing-dir option will be deprecated from v3.0. Please use --NN-dir instead.")
            options.NN_dir = options.preprocessing_dir
        # required check
        if ioc.get_io_option_attr("NN_dir") in ["required", "overwrite"] and getattr(options, "NN_dir", None) is None:
            error("Please provide a directory for niche network outputs.")
            if optparser is not None:
                optparser.print_help()
            sys.exit(1)
        # an input directory must already exist; creating it would hide a wrong path until a later,
        # less clear failure
        elif ioc.get_io_option_attr("NN_dir") == "required" and not os.path.isdir(options.NN_dir):
            error(f"The niche network directory ({options.NN_dir}) you given for --NN-dir does not exist.")
            sys.exit(1)
        # overwrite warning
        elif ioc.get_io_option_attr("NN_dir") == "overwrite" and (
            getattr(options, "NN_dir", None) is not None and os.path.isdir(options.NN_dir)
        ):
            warning(f"The directory ({options.NN_dir}) you given already exists. It will be overwritten.")
        # optional check
        elif ioc.get_io_option_attr("NN_dir") == "optional" and getattr(options, "NN_dir", None) is not None:
            if not os.path.isdir(options.NN_dir):  # directory does not exist
                warning(f"The directory ({options.NN_dir}) you given does not exist.")
                options.NN_dir = None
            elif not os.listdir(options.NN_dir):  # empty directory
                warning(f"The directory ({options.NN_dir}) you given is empty.")
                options.NN_dir = None
        # create directory
        elif ioc.get_io_option_attr("NN_dir") != "required":
            os.makedirs(options.NN_dir, exist_ok=True)

    if ioc.has_io_option("GNN_dir"):
        # required check
        if ioc.get_io_option_attr("GNN_dir") in ["required", "overwrite"] and getattr(options, "GNN_dir", None) is None:
            error("Please provide a directory for the GNN output.")
            if optparser is not None:
                optparser.print_help()
            sys.exit(1)
        # an input directory must already exist; creating it would hide a wrong path until a later,
        # less clear failure
        elif ioc.get_io_option_attr("GNN_dir") == "required" and not os.path.isdir(options.GNN_dir):
            error(f"The GNN directory ({options.GNN_dir}) you given for --GNN-dir does not exist.")
            sys.exit(1)
        # overwrite warning
        elif ioc.get_io_option_attr("GNN_dir") == "overwrite" and (
            getattr(options, "GNN_dir", None) is not None and os.path.isdir(options.GNN_dir)
        ):
            warning(f"The directory ({options.GNN_dir}) you given already exists. It will be overwritten.")
        # optional check
        elif ioc.get_io_option_attr("GNN_dir") == "optional" and getattr(options, "GNN_dir", None) is not None:
            if not os.path.isdir(options.GNN_dir):  # directory does not exist
                warning(f"The directory ({options.GNN_dir}) you given does not exist.")
                options.GNN_dir = None
            elif not os.listdir(options.GNN_dir):  # empty directory
                warning(f"The directory ({options.GNN_dir}) you given is empty.")
                options.GNN_dir = None
        # create directory
        elif ioc.get_io_option_attr("GNN_dir") != "required" and getattr(options, "GNN_dir", None) is not None:
            os.makedirs(options.GNN_dir, exist_ok=True)

    if ioc.has_io_option("NT_dir"):
        # deprecated `NTScore_dir` check
        if getattr(options, "NTScore_dir", None) is not None and getattr(options, "NT_dir", None) is None:
            warning("The --NTScore-dir option will be deprecated from v3.0. Please use --NT-dir instead.")
            options.NT_dir = options.NTScore_dir
        # required check
        if ioc.get_io_option_attr("NT_dir") in ["required", "overwrite"] and getattr(options, "NT_dir", None) is None:
            error("Please provide a directory for the NTScore output.")
            if optparser is not None:
                optparser.print_help()
            sys.exit(1)
        # an input directory must already exist; creating it would hide a wrong path until a later,
        # less clear failure
        elif ioc.get_io_option_attr("NT_dir") == "required" and not os.path.isdir(options.NT_dir):
            error(f"The niche trajectory directory ({options.NT_dir}) you given for --NT-dir does not exist.")
            sys.exit(1)
        # overwrite warning
        elif ioc.get_io_option_attr("NT_dir") == "overwrite" and (
            getattr(options, "NT_dir", None) is not None and os.path.isdir(options.NT_dir)
        ):
            warning(f"The directory ({options.NT_dir}) you given already exists. It will be overwritten.")
        # optional check
        elif ioc.get_io_option_attr("NT_dir") == "optional" and getattr(options, "NT_dir", None) is not None:
            if not os.path.isdir(options.NT_dir):  # directory does not exist
                warning(f"The directory ({options.NT_dir}) you given does not exist.")
                options.NT_dir = None
            elif not os.listdir(options.NT_dir):  # empty directory
                warning(f"The directory ({options.NT_dir}) you given is empty.")
                options.NT_dir = None
        # create directory
        elif ioc.get_io_option_attr("NT_dir") != "required" and getattr(options, "NT_dir", None) is not None:
            os.makedirs(options.NT_dir, exist_ok=True)

    if ioc.has_io_option("input"):
        if ioc.get_io_option_attr("input") == "required":  # ONTraC & ONTraC_NN
            # meta data
            # HINT[deprecated]: legacy --dataset support
            if getattr(options, "dataset", None) is not None and getattr(options, "meta_input", None) is None:
                warning("The --dataset option will be deprecated from v3.0. Please use --meta-input instead.")
                options.meta_input = options.dataset
            if getattr(options, "meta_input", None) is None:
                error("Please provide a meta data file in csv format.")
                if optparser is not None:
                    optparser.print_help()
                sys.exit(1)
            if not os.path.isfile(options.meta_input):
                error(f"The input file ({options.meta_input}) you given does not exist.")
                if optparser is not None:
                    optparser.print_help()
                sys.exit(1)
            # HINT[validation]: input format check
            if not options.meta_input.endswith(("csv", "csv.gz")):
                error(f"The input file ({options.meta_input}) should be in csv format.")
                if optparser is not None:
                    optparser.print_help()
                sys.exit(1)
            # embedding
            if getattr(options, "embedding_input", None) is None:  # set default None, for interactive mode
                options.embedding_input = None
            elif getattr(options, "embedding_input", None) is not None:
                if not os.path.isfile(options.embedding_input):
                    error(f"The embedding file ({options.embedding_input}) you given does not exist.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not options.embedding_input.endswith(("csv", "csv.gz")):
                    error(f"The embedding file ({options.embedding_input}) should be in csv format.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                # overwrite expression data
                if getattr(options, "exp_input", None) is not None:
                    warning("The --embedding-input option will overwrite the --exp-input option.")
                    options.exp_input = None
            # expression data
            if getattr(options, "exp_input", None) is None:  # set default None, for interactive mode
                options.exp_input = None
            elif getattr(options, "exp_input", None) is not None:
                if not os.path.isfile(options.exp_input):  # type: ignore
                    error(f"The expression data file ({options.exp_input}) you given does not exist.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not options.exp_input.endswith(("csv", "csv.gz")):  # type: ignore
                    error(f"The expression data file ({options.exp_input}) should be in csv format.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
            # low-res expression data
            if getattr(options, "low_res_exp_input", None) is None:  # set default None, for interactive mode
                options.low_res_exp_input = None
            elif getattr(options, "low_res_exp_input", None) is not None:
                if not os.path.isfile(options.low_res_exp_input):
                    error(f"Low-resolution expression file ({options.low_res_exp_input}) does not exist.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not options.low_res_exp_input.endswith(("csv", "csv.gz")):
                    error(f"Low-resolution expression file ({options.low_res_exp_input}) must be csv/csv.gz.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
            # deconvoluted results files
            if getattr(options, "deconvoluted_ct_composition", None) is None:  # set default None, for interactive mode
                options.deconvoluted_ct_composition = None
            elif getattr(options, "deconvoluted_ct_composition", None) is not None:
                if not os.path.isfile(options.deconvoluted_ct_composition):
                    error(
                        "Deconvoluted cell type composition file "
                        f"({options.deconvoluted_ct_composition}) does not exist."
                    )
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not options.deconvoluted_ct_composition.endswith(("csv", "csv.gz")):
                    error(
                        "Deconvoluted cell type composition file "
                        f"({options.decomposition_cell_type_composition_input}) must be csv/csv.gz."
                    )
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
            if getattr(options, "deconvoluted_exp_input", None) is None:  # set default None, for interactive mode
                options.deconvoluted_exp_input = None
            elif getattr(options, "deconvoluted_exp_input", None) is not None:
                if getattr(options, "deconvoluted_ct_composition", None) is None:
                    error(message=("To use deconvolution outputs as input, deconvoluted_ct_composition is required."))
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not os.path.isfile(options.deconvoluted_exp_input):
                    error(f"Deconvoluted expression file ({options.deconvoluted_exp_input}) does not exist.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
                if not options.deconvoluted_exp_input.endswith(("csv", "csv.gz")):
                    error(f"Deconvoluted expression file ({options.deconvoluted_exp_input}) must be csv/csv.gz.")
                    if optparser is not None:
                        optparser.print_help()
                    sys.exit(1)
        elif ioc.get_io_option_attr("input") == "removed":  # ONTraC_analysis only
            if getattr(options, "dataset", None) is not None:
                warning("The --dataset options are not required anymore and will be removed from v3.0.")
            if getattr(options, "meta_input", None) is not None:
                warning("The --meta-input options are not required anymore and will be removed from v3.0.")

    if ioc.has_io_option("output"):  # this is a optional-overwrite option (ONTraC_analysis only)
        if getattr(options, "output", None) is None:
            options.output = None
        elif os.path.isdir(options.output):  # overwrite warning
            warning(f"The directory ({options.output}) you given already exists. It will be overwritten.")
        else:
            info(f"Creating directory: {options.output}")
            os.makedirs(options.output, exist_ok=True)

    if ioc.has_io_option("log"):  # this is a optional option (ONTraC_analysis only)
        if getattr(options, "log", None) is None:
            options.log = None
        elif getattr(options, "log", None) is not None and not os.path.isfile(options.log):
            warning(f"Log file: {options.log} you given does not exist.")
            options.log = None


def write_io_options_memo(options: Values, io_options: Optional[Dict[str, List[str]]]) -> None:
    """Write IO options to stdout.

        Parameters
        ----------
    options :
        Values
            Options object.
    io_options :
        Dict[str, List[str]]
            List of I/O options.

        Returns
        -------
        None
    """
    if io_options is None:
        return
    else:
        ioc = io_dicts_to_io_options_collection(io_options)

    info("            -------- I/O options -------             ")
    if ioc.has_io_option("NN_dir") and getattr(options, "NN_dir", None) is not None:
        info(f"Niche network output directory:  {options.NN_dir}")
    if ioc.has_io_option("GNN_dir") and getattr(options, "GNN_dir", None) is not None:
        info(f"GNN output directory:  {options.GNN_dir}")
    if ioc.has_io_option("NT_dir") and getattr(options, "NT_dir", None) is not None:
        info(f"Niche trajectory output directory:  {options.NT_dir}")
    if ioc.has_io_option("output"):  # this is a optional-overwrite option (ONTraC_analysis only)
        info(f"Output directory:  {options.output}")
    if ioc.has_io_option(name="input"):  # this is a required option
        info(f"Meta data file:  {options.meta_input}")
        # TODO: refine logic here
        if getattr(options, "exp_input", None) is not None:
            info(f"expression data file:  {options.exp_input}")
        if getattr(options, "embedding_input", None) is not None:
            info(f"embedding file:  {options.embedding_input}")
        if getattr(options, "low_res_exp_input", None) is not None:
            info(f"low-resolution expression data file:  {options.low_res_exp_input}")
        if getattr(options, "deconvoluted_ct_composition", None) is not None:
            info(f"Deconvoluted cell type composition file:  {options.deconvoluted_ct_composition}")
        if getattr(options, "deconvoluted_exp_input", None) is not None:
            info(f"Deconvoluted expression file:  {options.deconvoluted_exp_input}")
    if (
        ioc.has_io_option(name="log") and getattr(options, "log", None) is not None
    ):  # this is a optional option (ONTraC_analysis only)
        info(f"Log file:  {options.log}")


def validate_step_dirs(options: Values, steps: Sequence[str], optparser: Optional[OptionParser] = None) -> None:
    """Check the upstream directories a command reads before it starts any work.

    Each directory is checked with :func:`ONTraC.manifest.check_step_dir`: its run manifest must
    show a completed run of the right step, and every file the command needs must have been written
    by that run and still be on disk. When both the NN and GNN directories are read, a GNN directory
    trained on a different NN run is reported as a warning.

    Without this check a wrong directory only fails once a step reads its inputs, and the error then
    names a single missing file instead of the wrong directory.

    Parameters
    ----------
    options : Values
        Options object holding ``NN_dir``/``GNN_dir``/``NT_dir``.
    steps : Sequence[str]
        Steps whose output directories are read, e.g. ``('NN',)`` for ONTraC_GNN or
        ``('NN', 'GNN')`` for ONTraC_NT.
    optparser : OptionParser, optional
        OptionParser object (unused; kept for a signature consistent with the other validators).

    Returns
    -------
    None
        Logs warnings; exits with status 1 and logs every problem if any directory is not usable.
    """

    dirs = {step: getattr(options, f"{step}_dir", None) for step in steps}
    results, warnings_found = check_input_dirs(dirs)
    for message in warnings_found:
        warn_once(message)

    failed = False
    for result in results.values():
        if result.ok:
            continue
        failed = True
        for line in describe_dir_problems(result):
            error(line)
    if failed:
        sys.exit(1)


__all__ = ["add_IO_options_group", "validate_io_options", "validate_step_dirs", "write_io_options_memo"]
