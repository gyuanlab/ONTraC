"""Run manifests for ONTraC output directories.

Each ONTraC step writes a manifest file into the directory it produces:

* ``NN``  -- ``ontrac_NN_manifest.yaml`` in the niche network directory (``--NN-dir``), written by
  ``niche_network_construct``;
* ``GNN`` -- ``ontrac_GNN_manifest.yaml`` in the GNN directory (``--GNN-dir``), written by ``gnn``;
* ``NT``  -- ``ontrac_NT_manifest.yaml`` in the niche trajectory directory (``--NT-dir``), written by
  ``niche_trajectory_construct``.

Each step has its own file name so that the three steps can share one output directory.

The manifest records the ONTraC version, the command line and parameters, the upstream directories
the step read (with their manifests' run ids), and every file the step wrote, with its size. It is
written with ``status: running`` when the step starts and replaced with ``status: completed`` (or
``failed``) when it ends, always atomically, so a crashed or still-running step is never mistaken
for a finished one.

A later step calls :func:`check_step_dir` on each directory it reads. The check combines the
manifest (what the earlier run says it wrote) with the files the reading step needs (see
:func:`nn_requirements` and :func:`gnn_requirements`): every needed file must have been recorded by
a completed run and still be on disk at the recorded size. Directories written before manifests
existed have no manifest; for those the check falls back to "needed files exist" and warns.

Example manifest::

    format: 1
    step: GNN
    status: completed
    run_id: 3f9c0b6e5d0a4c7e9a8b1f2d3c4e5f60
    ontrac_version: 2.1.3
    started: '2026-12-15T13:50:53-05:00'
    finished: '2026-12-15T15:12:04-05:00'
    command: ONTraC_GNN --NN-dir out/NN --GNN-dir out/GNN
    parameters: {epochs: 1000, lr: 0.03, ...}
    inputs:
      NN_dir: {path: out/NN, run_id: a12b..., step: NN, ontrac_version: ...}
    outputs:
    - {path: consolidate_out_adj.csv.gz, size: 1834221}
"""

import functools
import os
import platform
import shlex
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import yaml

from .log import info, warning
from .version import __version__

MANIFEST_FORMAT = 1

STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

STEP_LABELS = {"NN": "niche network", "GNN": "GNN", "NT": "niche trajectory"}
STEP_OPTIONS = {"NN": "--NN-dir", "GNN": "--GNN-dir", "NT": "--NT-dir"}
STEP_PROGRAMS = {"NN": "ONTraC_NN", "GNN": "ONTraC_GNN", "NT": "ONTraC_NT"}
STEP_OF_OPTION = {"NN_dir": "NN", "GNN_dir": "GNN", "NT_dir": "NT"}
MANIFEST_FILES = {step: f"ontrac_{step}_manifest.yaml" for step in STEP_LABELS}

# Per-sample files, named in samples.yaml, that GNN training and NT read from the NN directory.
NN_REQUIRED_SAMPLE_KEYS = ("EdgeIndex", "Features", "NicheWeightMatrix")

PathLike = Union[str, Path]
# One needed item: a tuple of alternatives, each alternative a tuple of files that must all be present.
Requirement = Tuple[Tuple[str, ...], ...]


# ------------------------------------
# Reading and writing
# ------------------------------------
def manifest_path(directory: PathLike, step: str) -> Path:
    """Return the path of ``step``'s manifest file inside ``directory``.

    Parameters
    ----------
    directory : str or Path
        An ONTraC output directory.
    step : str
        ``'NN'``, ``'GNN'`` or ``'NT'``.

    Returns
    -------
    Path
        e.g. ``directory / ontrac_GNN_manifest.yaml``.
    """
    return Path(directory) / MANIFEST_FILES[step]


def read_manifest(directory: PathLike, step: str) -> Optional[Dict[str, Any]]:
    """Read the manifest ``step`` wrote into an ONTraC output directory.

    Parameters
    ----------
    directory : str or Path
        An ONTraC output directory.
    step : str
        ``'NN'``, ``'GNN'`` or ``'NT'``.

    Returns
    -------
    dict or None
        The parsed manifest, or ``None`` if the directory has no manifest for ``step``.

    Raises
    ------
    ValueError
        If the manifest exists but cannot be parsed or is not a mapping.
    """
    path = manifest_path(directory, step)
    if not path.is_file():
        return None
    try:
        with open(path, "r") as fhd:
            data = yaml.safe_load(fhd)
    except yaml.YAMLError as err:
        raise ValueError(f"The run manifest ({path}) cannot be parsed: {err}") from err
    if not isinstance(data, dict):
        raise ValueError(f"The run manifest ({path}) is not a mapping.")
    return data


def _write_manifest(directory: PathLike, data: Dict[str, Any]) -> None:
    """Write a manifest atomically, so readers never see a half-written file.

    Parameters
    ----------
    directory : str or Path
        The output directory the manifest describes.
    data : dict
        The manifest content; ``data['step']`` selects the file name.
    """
    path = manifest_path(directory, data["step"])
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w") as fhd:
        yaml.safe_dump(data, fhd, sort_keys=False)
    os.replace(tmp_path, path)


def _is_manifest_file(filename: str) -> bool:
    """Return True for manifest files and their temporary files, which are not step outputs."""
    for name in MANIFEST_FILES.values():
        if filename == name or (filename.startswith(f".{name}.") and filename.endswith(".tmp")):
            return True
    return False


def _snapshot(directory: PathLike) -> Dict[str, Tuple[int, int]]:
    """Map every file under ``directory`` (recursively) to its ``(size, mtime_ns)``.

    Manifest files and their temporary files are left out.

    Parameters
    ----------
    directory : str or Path
        Directory to scan.

    Returns
    -------
    dict
        Relative POSIX path -> ``(size in bytes, modification time in ns)``.
    """
    snapshot: Dict[str, Tuple[int, int]] = {}
    root = Path(directory)
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            if _is_manifest_file(filename):
                continue
            full = Path(dirpath) / filename
            try:
                stat = full.stat()
            except FileNotFoundError:  # removed while scanning
                continue
            snapshot[full.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


def _yaml_safe(value: Any) -> Any:
    """Convert option values into plain types ``yaml.safe_dump`` accepts.

    Parameters
    ----------
    value : Any
        An option value (may be a Path, numpy scalar, tuple, ...).

    Returns
    -------
    Any
        ``None``, bool, int, float, str, or lists/dicts of these.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _yaml_safe(v) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        try:
            return _yaml_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _input_record(directory: PathLike, step: str) -> Dict[str, Any]:
    """Describe an upstream directory, including its manifest's run id when it has one.

    Parameters
    ----------
    directory : str or Path
        Upstream directory read by the step.
    step : str
        The step that wrote the upstream directory.

    Returns
    -------
    dict
        ``path``, ``abspath``, and ``run_id``/``step``/``ontrac_version`` from its manifest (``None`` if absent).
    """
    try:
        upstream = read_manifest(directory, step)
    except ValueError:
        upstream = None
    upstream = upstream or {}
    return {
        "path": str(directory),
        "abspath": os.path.abspath(directory),
        "run_id": upstream.get("run_id"),
        "step": upstream.get("step"),
        "ontrac_version": upstream.get("ontrac_version"),
    }


def _now() -> str:
    """Return the local time as an ISO 8601 string with time zone, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def run_manifest(
    step: str, out_dir: PathLike, options: Any = None, inputs: Optional[Dict[str, PathLike]] = None
) -> Iterator[str]:
    """Record a step's run in its manifest file inside ``out_dir``.

    On entry a ``running`` manifest replaces any earlier one, so a rerun that crashes cannot leave
    a stale ``completed`` manifest behind. On normal exit the manifest becomes ``completed`` and
    lists every file created or changed in ``out_dir`` during the step; on an exception (including
    KeyboardInterrupt) it becomes ``failed`` with the error, and the exception propagates.

    Parameters
    ----------
    step : str
        ``'NN'``, ``'GNN'`` or ``'NT'``.
    out_dir : str or Path
        The directory the step writes. Created if missing.
    options : optparse.Values or object, optional
        Run options; their attributes are stored under ``parameters``.
    inputs : dict, optional
        Upstream directories read by the step, keyed by option name, e.g. ``{'NN_dir': 'out/NN'}``.

    Yields
    ------
    str
        The run id of this run.

    Example
    -------
    >>> with run_manifest('GNN', 'out/GNN', options, inputs={'NN_dir': 'out/NN'}):
    ...     train_and_save()
    """
    if step not in STEP_LABELS:
        raise ValueError(f"Unknown ONTraC step: {step}. Choose one from {list(STEP_LABELS)}.")
    os.makedirs(out_dir, exist_ok=True)
    parameters = vars(options) if options is not None and hasattr(options, "__dict__") else {}
    record: Dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "step": step,
        "status": STATUS_RUNNING,
        "run_id": uuid.uuid4().hex,
        "ontrac_version": __version__,
        "started": _now(),
        "finished": None,
        "command": shlex.join([os.path.basename(sys.argv[0])] + sys.argv[1:]) if sys.argv else None,
        "working_directory": os.getcwd(),
        "host": platform.node(),
        "python_version": platform.python_version(),
        "parameters": _yaml_safe(dict(parameters)),
        "inputs": {name: _input_record(path, STEP_OF_OPTION.get(name, name)) for name, path in (inputs or {}).items()},
        "outputs": [],
    }
    before = _snapshot(out_dir)
    _write_manifest(out_dir, record)
    try:
        yield record["run_id"]
    except BaseException as err:
        record.update(status=STATUS_FAILED, finished=_now(), error=f"{type(err).__name__}: {err}")
        _write_manifest(out_dir, record)
        raise
    after = _snapshot(out_dir)
    record.update(
        status=STATUS_COMPLETED,
        finished=_now(),
        outputs=[
            {"path": path, "size": size}
            for path, (size, mtime) in sorted(after.items())
            if before.get(path) != (size, mtime)
        ],
    )
    _write_manifest(out_dir, record)
    info(f"Run manifest written: {manifest_path(out_dir, step)}")


def records_run(step: str, out_option: str, input_options: Sequence[str] = ()) -> Callable:
    """Decorate a process function ``func(options)`` so that its inputs are checked and its run is recorded.

    Before the step runs, the upstream directories named by ``input_options`` are checked with
    :func:`ensure_input_dirs`, which raises :class:`StepDirError` if any is unusable; no output
    directory or manifest is created in that case. The run itself is recorded by :func:`run_manifest`.

    Parameters
    ----------
    step : str
        ``'NN'``, ``'GNN'`` or ``'NT'``.
    out_option : str
        Name of the option holding the output directory, e.g. ``'GNN_dir'``.
    input_options : sequence of str
        Names of options holding upstream directories, e.g. ``('NN_dir',)``.

    Returns
    -------
    Callable
        The decorator.

    Example
    -------
    >>> @records_run('GNN', 'GNN_dir', input_options=('NN_dir',))
    ... def gnn(options): ...
    """

    def decorator(func: Callable) -> Callable:

        @functools.wraps(func)
        def wrapper(options: Any, *args: Any, **kwargs: Any) -> Any:
            inputs = {name: getattr(options, name) for name in input_options if getattr(options, name, None)}
            # Checked here as well as in the option validators so that API callers who skip
            # the validators still get the check, as an exception they can catch.
            ensure_input_dirs({STEP_OF_OPTION[name]: path for name, path in inputs.items()})
            with run_manifest(step, getattr(options, out_option), options=options, inputs=inputs):
                return func(options, *args, **kwargs)

        return wrapper

    return decorator


# ------------------------------------
# What reading steps need
# ------------------------------------
def nn_requirements(NN_dir: PathLike) -> Tuple[List[Requirement], List[str]]:
    """List the files a GNN or NT step needs from a niche network directory.

    These are the meta data, ``samples.yaml``, and each sample's EdgeIndex, Features and
    NicheWeightMatrix files as named in ``samples.yaml``.

    Parameters
    ----------
    NN_dir : str or Path
        The niche network directory.

    Returns
    -------
    tuple
        ``(requirements, problems)``: the needed files, and problems that stop them from being
        listed fully (e.g. ``samples.yaml`` unreadable).
    """
    requirements: List[Requirement] = [(("meta_data.csv.gz",), ("meta_data.csv",)), (("samples.yaml",),)]
    problems: List[str] = []
    samples_yaml = Path(NN_dir) / "samples.yaml"
    if not samples_yaml.is_file():
        return requirements, problems  # reported as a missing requirement
    try:
        with open(samples_yaml, "r") as fhd:
            params = yaml.safe_load(fhd)
    except yaml.YAMLError as err:
        return requirements, [f"samples.yaml cannot be parsed: {err}"]
    samples = params.get("Data") if isinstance(params, dict) else None
    if not samples:
        return requirements, ['samples.yaml does not list any sample under "Data".']
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            problems.append(f"Sample #{i + 1} in samples.yaml is not a mapping.")
            continue
        name = sample.get("Name", f"#{i + 1}")
        for key in NN_REQUIRED_SAMPLE_KEYS:
            if key not in sample:
                problems.append(f'Sample {name} in samples.yaml has no "{key}" entry.')
            else:
                requirements.append(((str(sample[key]),),))
    return requirements, problems


def gnn_requirements(GNN_dir: PathLike) -> Tuple[List[Requirement], List[str]]:
    """List the files the NT step needs from a GNN directory.

    Parameters
    ----------
    GNN_dir : str or Path
        The GNN directory (unused: the needed files do not depend on its content).

    Returns
    -------
    tuple
        ``(requirements, problems)``; ``problems`` is always empty.
    """
    return [(("consolidate_out_adj.csv.gz",),), (("niche_level_niche_cluster.csv.gz",),)], []


STEP_REQUIREMENTS: Dict[str, Callable[[PathLike], Tuple[List[Requirement], List[str]]]] = {
    "NN": nn_requirements,
    "GNN": gnn_requirements,
}


def _describe(requirement: Requirement) -> str:
    """Render a requirement as text, e.g. ``meta_data.csv.gz or meta_data.csv``."""
    return " or ".join(" + ".join(group) for group in requirement)


# ------------------------------------
# Checking
# ------------------------------------
@dataclass
class DirCheck:
    """Result of :func:`check_step_dir`.

    Attributes
    ----------
    directory : str
        The directory checked.
    step : str
        The step expected to have written it.
    problems : list of str
        Problems that make the directory unusable. Empty means it can be read.
    warnings : list of str
        Issues worth reporting that do not stop the run.
    manifest : dict or None
        The directory's manifest for ``step``, if it has a readable one.
    """

    directory: str
    step: str
    problems: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    manifest: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        """True when no problem was found."""
        return not self.problems


def check_step_dir(directory: PathLike, step: str) -> DirCheck:
    """Check that ``directory`` holds a finished, intact output of ``step`` that a later step can read.

    With a manifest: the manifest must be ``completed``; every recorded output must still exist at
    its recorded size; and every file the reading step needs must be among the recorded outputs. An
    ONTraC version different from the current one is a warning. Without a manifest for ``step`` but
    with another step's manifest, the directory is reported as the wrong step's output. Without any
    manifest (older ONTraC): the needed files must exist, and a warning says the manifest is missing.

    Parameters
    ----------
    directory : str or Path
        Directory given by ``--NN-dir``, ``--GNN-dir`` or ``--NT-dir``.
    step : str
        ``'NN'``, ``'GNN'`` or ``'NT'``.

    Returns
    -------
    DirCheck
        Problems, warnings and the manifest.

    Example
    -------
    >>> result = check_step_dir('ONTraC_output/typo_NN', 'NN')
    >>> result.problems
    ['The niche network directory (ONTraC_output/typo_NN) does not exist.']
    """
    label = STEP_LABELS[step]
    result = DirCheck(directory=str(directory), step=step)
    if not os.path.isdir(directory):
        result.problems.append(f"The {label} directory ({directory}) does not exist.")
        return result
    if not os.listdir(directory):
        result.problems.append(f"The {label} directory ({directory}) is empty.")
        return result

    try:
        manifest = read_manifest(directory, step)
    except ValueError as err:
        result.problems.append(str(err))
        return result
    result.manifest = manifest

    if manifest is None:
        others = [other for other in STEP_LABELS if other != step and manifest_path(directory, other).is_file()]
        if others:
            held = " and ".join(f"a {STEP_LABELS[other]} output" for other in others)
            result.problems.append(f"The directory ({directory}) holds {held}, not a {label} output.")
            return result

    requirements, req_problems = STEP_REQUIREMENTS.get(step, lambda _: ([], []))(directory)

    if manifest is None:
        result.warnings.append(
            f"The {label} directory ({directory}) has no {MANIFEST_FILES[step]}; it was probably written "
            f"by an older ONTraC. Only checking that the needed files exist."
        )
        for requirement in requirements:
            if not any(all((Path(directory) / f).is_file() for f in group) for group in requirement):
                result.problems.append(f"{_describe(requirement)} is missing.")
        result.problems.extend(req_problems)
        return result

    status = manifest.get("status")
    if status == STATUS_RUNNING:
        result.problems.append(
            f"The {STEP_PROGRAMS[step]} run that writes this directory (started "
            f'{manifest.get("started")}) has not finished: it is still running, or it was killed.'
        )
        return result
    if status == STATUS_FAILED:
        result.problems.append(
            f'The {STEP_PROGRAMS[step]} run that wrote this directory failed: {manifest.get("error")}'
        )
        return result
    if status != STATUS_COMPLETED:
        result.problems.append(f"The run manifest has an unknown status: {status}.")
        return result

    version = manifest.get("ontrac_version")
    if version != __version__:
        result.warnings.append(
            f"The {label} directory ({directory}) was written by ONTraC {version}; this is ONTraC {__version__}."
        )

    outputs: Dict[str, Any] = {}
    for entry in manifest.get("outputs") or []:
        if isinstance(entry, dict) and "path" in entry:
            outputs[str(entry["path"])] = entry.get("size")
    for path, size in outputs.items():
        full = Path(directory) / path
        if not full.is_file():
            result.problems.append(f"{path} is listed in the run manifest but missing.")
        elif size is not None and full.stat().st_size != size:
            result.problems.append(
                f"{path} has changed since the run that wrote it (size {full.stat().st_size}, recorded {size})."
            )

    for requirement in requirements:
        if any(all(f in outputs for f in group) for group in requirement):
            continue
        on_disk = any(all((Path(directory) / f).is_file() for f in group) for group in requirement)
        if on_disk:
            result.problems.append(
                f"{_describe(requirement)} exists but was not written by the recorded run "
                f"(left over from an earlier run?)."
            )
        else:
            result.problems.append(f"{_describe(requirement)} is missing.")
    result.problems.extend(req_problems)
    return result


def check_lineage(downstream: DirCheck, upstream: DirCheck, input_name: str) -> List[str]:
    """Warn when a downstream output was built from a different run of an upstream directory.

    For example, NT reads both ``--NN-dir`` and ``--GNN-dir``: if the GNN manifest says it was
    trained on a NN run other than the one now in ``--NN-dir``, the two do not belong together.

    Parameters
    ----------
    downstream : DirCheck
        Check result of the directory that consumed ``upstream`` (e.g. the GNN directory).
    upstream : DirCheck
        Check result of the upstream directory (e.g. the NN directory).
    input_name : str
        Key under the downstream manifest's ``inputs``, e.g. ``'NN_dir'``.

    Returns
    -------
    list of str
        Warning messages; empty if the lineage matches or cannot be told.
    """
    if not downstream.manifest or not upstream.manifest:
        return []
    recorded = (downstream.manifest.get("inputs") or {}).get(input_name)
    if not isinstance(recorded, dict) or not recorded.get("run_id"):
        return []
    if recorded["run_id"] == upstream.manifest.get("run_id"):
        return []
    return [
        f"The {STEP_LABELS[downstream.step]} directory ({downstream.directory}) was built from a "
        f'{STEP_LABELS[upstream.step]} directory at {recorded.get("path")} (run {recorded["run_id"][:8]}), '
        f"but the {STEP_LABELS[upstream.step]} directory given ({upstream.directory}) is from run "
        f'{str(upstream.manifest.get("run_id"))[:8]}. Their results may not match.'
    ]


class StepDirError(ValueError):
    """Raised when a step is given an upstream directory it cannot use.

    Subclasses ValueError so that existing ``except ValueError`` handlers still catch it. The
    message names each bad directory and lists its problems.
    """


_reported_warnings: set = set()


def warn_once(message: str) -> None:
    """Log a warning unless the same message was already logged in this process.

    The option validators and the step functions run the same checks; this keeps a CLI run from
    printing each warning twice.

    Parameters
    ----------
    message : str
        The warning text.
    """
    if message in _reported_warnings:
        return
    _reported_warnings.add(message)
    warning(message)


def check_input_dirs(dirs: Dict[str, Optional[PathLike]]) -> Tuple[Dict[str, DirCheck], List[str]]:
    """Check every upstream directory a step reads, and whether they belong together.

    Parameters
    ----------
    dirs : dict
        Step -> directory, e.g. ``{'NN': 'out/NN', 'GNN': 'out/GNN'}``. ``None`` values are skipped.

    Returns
    -------
    tuple
        ``(results, warnings)``: a :class:`DirCheck` per step, and all warnings, including a
        lineage warning when a GNN directory was trained on another NN run than the one given.
    """
    results = {step: check_step_dir(path, step) for step, path in dirs.items() if path is not None}
    warnings = [w for result in results.values() for w in result.warnings]
    if "NN" in results and "GNN" in results:
        warnings += check_lineage(downstream=results["GNN"], upstream=results["NN"], input_name="NN_dir")
    return results, warnings


def describe_dir_problems(result: DirCheck) -> List[str]:
    """Render a failed :class:`DirCheck` as message lines: a header, one line per problem, and a hint.

    Parameters
    ----------
    result : DirCheck
        A check result with at least one problem.

    Returns
    -------
    list of str
        Lines ready to log or join into an exception message.
    """
    step, option, program = result.step, STEP_OPTIONS[result.step], STEP_PROGRAMS[result.step]
    return (
        [f"The {STEP_LABELS[step]} directory ({result.directory}) given by {option} is not a valid {program} output:"]
        + [f"  - {problem}" for problem in result.problems]
        + [
            f"Please check that {option} points to the output directory of {program}, "
            f"and that {program} finished successfully."
        ]
    )


def ensure_input_dirs(dirs: Dict[str, Optional[PathLike]]) -> Dict[str, DirCheck]:
    """Check upstream directories, log their warnings once, and raise if any is unusable.

    Parameters
    ----------
    dirs : dict
        Step -> directory, as for :func:`check_input_dirs`.

    Returns
    -------
    dict
        The :class:`DirCheck` per step (all without problems).

    Raises
    ------
    StepDirError
        If any directory has a problem; the message lists them all.

    Example
    -------
    >>> ensure_input_dirs({'NN': 'ONTraC_output/typo_NN'})
    Traceback (most recent call last):
    StepDirError: The niche network directory (ONTraC_output/typo_NN) given by --NN-dir is not a valid ...
    """
    results, warnings = check_input_dirs(dirs)
    for message in warnings:
        warn_once(message)
    lines = [line for result in results.values() if not result.ok for line in describe_dir_problems(result)]
    if lines:
        raise StepDirError("\n".join(lines))
    return results
