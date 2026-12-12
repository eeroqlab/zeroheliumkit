"""
runner.py

Running FreeFEM scripts (synchronously or from a notebook) and the FreeFEM class, which
generates, runs and gathers a whole run folder.
"""

import os
import sys
import asyncio
import psutil
import shutil
import subprocess
import ipywidgets as widgets

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional
from IPython.display import display

import yaml

from .edp import EDPpreparer
from .._workdir import check_overwrite
from ..provenance import tool_versions
from .results import ResultGatherer


class FreeFemError(Exception):
    pass


# ============================================================
# Automatic Discovery of FreeFem Installation
# ============================================================


def detect_freefem() -> Optional[str]:
    """
    Returns the directory containing FreeFem++ or None.
    Works on Windows, macOS, Linux.
    """

    candidates = []

    if sys.platform.startswith("win"):
        # standard Windows installs
        candidates += [
            r"C:\Program Files\FreeFem++",
            r"C:\Program Files (x86)\FreeFem++",
        ]
    elif sys.platform == "darwin":
        # macOS standard locations
        candidates += [
            "/Applications/FreeFem++.app/Contents/MacOS",
            "/usr/local/bin",
            "/opt/homebrew/bin",
        ]
    else:
        # Linux
        candidates += [
            "/usr/bin",
            "/usr/local/bin",
            "/snap/bin",
        ]

    exe_names = ["FreeFem++", "FreeFem++.exe"]

    for d in candidates:
        d = Path(d)
        for exe in exe_names:
            if (d / exe).exists():
                return str(d)

    # Try PATH
    for exe in exe_names:
        if shutil.which(exe):
            return str(Path(shutil.which(exe)).parent)

    return None


# ============================================================
# FreeFEM Runner
# ============================================================

def available_cores() -> int:
    """
    Number of CPU cores this process may use.

    Uses the SLURM allocation (``SLURM_CPUS_PER_TASK``) when running under SLURM, then the
    process CPU affinity where the OS provides it (Linux), and otherwise the machine's
    physical core count.
    """
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return int(slurm)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1


def _log_tail(log_path: Path, n: int = 20) -> str:
    """Last ``n`` lines of a log file, or an empty string if it does not exist."""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    return "\n".join(lines[-n:])


def run_edp(
        edp_file: str | Path,
        exe: str,
        workdir: str | Path,
        log_path: str | Path,
        timeout: Optional[float] = None,
        retry: int = 0
    ) -> None:
    """
    Runs one FreeFEM script and streams its output to a log file.

    The script runs with ``workdir`` as its current directory, so the relative paths written
    into it resolve inside the run folder. The calling process's current directory is not
    changed.

    Args:
        edp_file (str | Path): The FreeFEM script to run.
        exe (str): Full path to the FreeFem++ executable.
        workdir (str | Path): The run folder; the script's current directory.
        log_path (str | Path): File that receives FreeFEM's stdout and stderr (overwritten).
        timeout (float, optional): Seconds before the run is stopped. Default is no limit.
        retry (int): How many times to rerun the script after a timeout. Default is 0.

    Raises:
        FreeFemError: on timeout, a non-zero exit code, or output that does not end with
            FreeFEM's ``Ok: Normal End``. The message includes the log path and its last lines.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-ns", str(Path(edp_file).resolve())]

    for attempt in range(retry + 1):
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=workdir, timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            if attempt == retry:
                raise FreeFemError(
                    f"Timeout after {timeout} s (attempt {attempt + 1}/{retry + 1}) running {edp_file}\n"
                    f"log: {log_path}\n{_log_tail(log_path)}"
                ) from None

    lines = [line for line in _log_tail(log_path).splitlines() if line.strip()]
    if proc.returncode != 0 or not lines or lines[-1].strip() != "Ok: Normal End":
        raise FreeFemError(
            f"FreeFEM failed (exit code {proc.returncode}) running {edp_file}\n"
            f"log: {log_path}\n{_log_tail(log_path)}"
        )


class FreeFEMrunner:
    """
    Runs FreeFEM scripts of one run folder in parallel.

    Each script runs with ``workdir`` as its current directory and writes its output to
    ``workdir/logs/<script name>.log``.

    Args:
        edp_files (list[str]): The scripts to run.
        workdir (str | Path): The run folder.
    """
    def __init__(self, edp_files: List[str], workdir: str | Path):
        self.edp_files = edp_files
        self.workdir = Path(workdir)

    def log_path(self, edp_file: str | Path) -> Path:
        return self.workdir / "logs" / f"{Path(edp_file).stem}.log"

    # ---------------------------------------------------------
    # Build correct FreeFem executable path
    # ---------------------------------------------------------

    def _resolve_freefem_exe(self, freefem_path: Optional[str]) -> str:
        """Return full path to FreeFem executable based on OS. Auto-detects it if not given."""

        if freefem_path is None:
            freefem_path = detect_freefem()
            if not freefem_path:
                raise FileNotFoundError(
                    "FreeFem++ not found automatically. "
                    "Specify freefem_path manually."
                )

        d = Path(freefem_path)

        if d.is_file():
            return str(d)

        exe = d / ("FreeFem++.exe" if sys.platform.startswith("win") else "FreeFem++")
        if exe.exists():
            return str(exe)

        raise FileNotFoundError(
            f"FreeFem++ not found in {freefem_path}. "
            "Provide the directory OR full path to executable."
        )

    def _check_cores(self, cores: int):
        sys_cores = available_cores()
        if cores > sys_cores:
            raise ValueError(f"Input core count ({cores}) is greater than the cores available to this process ({sys_cores}).")

    def _print_log(self, edp_file: str):
        print(self.log_path(edp_file).read_text(encoding="utf-8", errors="replace"))

    @staticmethod
    def _raise_failures(failures: list[Exception]):
        if failures:
            raise FreeFemError(f"{len(failures)} FreeFEM run(s) failed:\n\n" + "\n\n".join(str(e) for e in failures))

    # ---------------------------------------------------------
    # Synchronous execution (scripts, SLURM jobs, simflow stages)
    # ---------------------------------------------------------

    def run_sync(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0
    ):
        """
        Runs all FreeFEM scripts in parallel and blocks until they finish.

        All scripts run to completion even if some fail; the failures are then raised together.

        Raises:
            FreeFemError: if any script failed or timed out.
        """
        exe = self._resolve_freefem_exe(freefem_path)
        self._check_cores(cores)

        failures = []
        with ThreadPoolExecutor(max_workers=cores) as pool:
            futures = {
                pool.submit(run_edp, f, exe, self.workdir, self.log_path(f), timeout, retry): f
                for f in self.edp_files
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except FreeFemError as e:
                    failures.append(e)
                if print_log:
                    self._print_log(futures[future])

        self._raise_failures(failures)

    # ---------------------------------------------------------
    # Asynchronous execution with progress widgets (Jupyter)
    # ---------------------------------------------------------

    async def run(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0
    ):
        """
        Runs all FreeFEM scripts in parallel, showing one progress line per script.

        Same behaviour as :meth:`run_sync`, for use with ``await`` in a notebook.

        Raises:
            FreeFemError: if any script failed or timed out.
        """
        exe = self._resolve_freefem_exe(freefem_path)
        self._check_cores(cores)
        semaphore = asyncio.Semaphore(cores)

        async def run_one(edp_file: str):
            progress = widgets.HTML(f"<b>⏳ Running:</b> {edp_file}", layout=widgets.Layout(margin="4px 0"))
            display(progress)
            async with semaphore:
                try:
                    await asyncio.to_thread(
                        run_edp, edp_file, exe, self.workdir, self.log_path(edp_file), timeout, retry
                    )
                    progress.value = f"<b>✅ Done:</b> {edp_file}"
                except FreeFemError:
                    progress.value = f"<b>❌ Error:</b> {edp_file} (log: {self.log_path(edp_file)})"
                    raise
                finally:
                    if print_log:
                        self._print_log(edp_file)

        results = await asyncio.gather(*(run_one(f) for f in self.edp_files), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException) and not isinstance(r, FreeFemError):
                raise r
        self._raise_failures([r for r in results if isinstance(r, FreeFemError)])


class FreeFEM():
    """
    Generates the FreeFEM scripts for a run folder, runs them, and gathers their results.

    Args:
        config_file (str): The config YAML written by FFconfigurator (its ``output_file``). Its
            folder is the run folder: ``edp/``, ``logs/``, ``results/`` and ``metadata.yaml`` go
            there.
        overwrite (bool, optional): Write over the outputs of an earlier run in that folder. If
            False, they raise FileExistsError. Defaults to False, or True for a config that
            FFconfigurator merged in place (the pre-0.6.2 single-folder flow).
    """
    def __init__(self, config_file: str, overwrite: Optional[bool] = None):

        workdir = Path(config_file).parent
        if overwrite is None:
            with open(config_file, 'r') as file:
                overwrite = 'savedir' in yaml.safe_load(file)
        # only FreeFEM's own logs: a shared folder may also hold GMSHmaker's logs/gmsh_<name>.log
        check_overwrite([workdir / "edp", workdir / "results", workdir / "metadata.yaml",
                         workdir / "logs" / "convergence_matrix.log",
                         *(workdir / "logs").glob("ff_*.log")], overwrite)
        self.config_file = Path(config_file)

        edps = EDPpreparer(config_file)
        self.workdir = edps.workdir
        self.savedir = self.workdir / "results"
        self.savedir.mkdir(exist_ok=True)
        self.result_files = edps.result_files
        self.extract_opt = edps.config['extract_opt']
        self.ffrunner = FreeFEMrunner(edps.edp_files, self.workdir)


    async def run(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0,
        remove: bool=True
        ):
        """
        Runs all scripts with a progress line per script (use with ``await`` in a notebook),
        then gathers the results into ``results/`` and ``metadata.yaml``.

        Raises:
            FreeFemError: if any script failed or timed out. No results are gathered then.
        """
        await self.ffrunner.run(cores, print_log, freefem_path, timeout, retry)
        self._gather(remove, freefem_path)

    def run_sync(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0,
        remove: bool=True
        ):
        """
        Blocking version of :meth:`run`, for scripts, SLURM jobs and simflow stages.

        Raises:
            FreeFemError: if any script failed or timed out. No results are gathered then.
        """
        self.ffrunner.run_sync(cores, print_log, freefem_path, timeout, retry)
        self._gather(remove, freefem_path)

    def _gather(self, remove: bool, freefem_path: Optional[str]):
        record = {
            "Config File": self.config_file.name,  # next to metadata.yaml
            "Versions": tool_versions("freefem",
                                      freefem_path=self.ffrunner._resolve_freefem_exe(freefem_path)),
        }
        ResultGatherer(self.savedir, self.result_files, self.extract_opt, remove_files=remove,
                       record=record)
        self.extract_and_save_convergence()

    def extract_and_save_convergence(self):
        """
        Parses the log files for each electrode and extracts energy convergence data.
        Saves a summary to convergence_matrix.log in the logs directory.
        """
        log_dir = self.savedir.parent / "logs"
        output_path = log_dir / "convergence_matrix.log"

        data = {}

        for electrode in self.result_files["cm"]:
            electrode_name = electrode[0]
            log_file = log_dir / f"ff_{electrode_name}.log"

            if not log_file.exists():
                continue

            data[electrode_name] = {"energy": [], "change": []}
            with open(log_file, "r") as f:
                for line in f:
                    if "Energy =" in line:
                        parts = line.strip().split("Energy =")[1]
                        energy_part = parts.split("(change =")[0].strip()
                        change_part = parts.split("(change =")[1].replace("%)", "").strip()
                        data[electrode_name]["energy"].append(float(energy_part))
                        data[electrode_name]["change"].append(float(change_part))

        electrodes = list(data.keys())
        n_iterations = max((len(data[e]["energy"]) for e in electrodes), default=0)
        if n_iterations == 0:
            return

        with open(output_path, "w") as f:
            
            f.write("ENERGY MATRIX\n")
            f.write(f"{'Iteration':<12}" + "".join(f"{e:<16}" for e in electrodes) + "\n")
            f.write("-" * (12 + 16 * len(electrodes)) + "\n")
            for i in range(n_iterations):
                f.write(f"{i+1:<12}")
                for e in electrodes:
                    val = data[e]["energy"][i] if i < len(data[e]["energy"]) else ""
                    f.write(f"{val:<16}")
                f.write("\n")

            f.write("\n")

            f.write("CHANGE MATRIX (%)\n")
            f.write(f"{'Iteration':<12}" + "".join(f"{e:<16}" for e in electrodes) + "\n")
            f.write("-" * (12 + 16 * len(electrodes)) + "\n")
            for i in range(n_iterations):
                f.write(f"{i+1:<12}")
                for e in electrodes:
                    val = data[e]["change"][i] if i < len(data[e]["change"]) else ""
                    f.write(f"{val:<16}")
                f.write("\n")

        print(f"Convergence matrix saved to {output_path}")
