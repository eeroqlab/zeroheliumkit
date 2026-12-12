"""
runner.py

Finding the Palace installation and running Palace on a config file: a blocking run through
Palace's ``palace`` launcher script, with its output streamed to a log file (and the screen),
an exit-code check and an optional timeout.
"""

import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .._steps import available_cores


class PalaceError(RuntimeError):
    """A Palace run failed; the message names the log file and quotes Palace's error (or the log's
    last lines)."""


def detect_palace() -> str | None:
    """
    The ``palace`` launcher script, or None if none is found.

    Looks at, in order: the ``PALACE_PATH`` environment variable (the script or its folder),
    ``palace`` on the PATH, and Spack installs under ``~/spack/opt/spack`` (the newest).
    """
    env = os.environ.get("PALACE_PATH")
    if env:
        path = Path(env).expanduser()
        path = path / "palace" if path.is_dir() else path
        if path.exists():
            return str(path)
    found = shutil.which("palace")
    if found:
        return found
    spack = sorted(Path.home().glob("spack/opt/spack/*/palace-*/bin/palace"),
                   key=lambda p: p.stat().st_mtime)
    return str(spack[-1]) if spack else None


def palace_executable(executable: str | Path = None) -> Path:
    """``executable`` (the ``palace`` script or its folder) or the detected one, as a Path."""
    if executable is None:
        executable = detect_palace()
        if executable is None:
            raise FileNotFoundError(
                "Palace not found: pass executable= (the 'palace' script in Palace's bin folder) "
                "or set the PALACE_PATH environment variable")
    path = Path(executable).expanduser()
    if path.is_dir():
        path = path / "palace"
    if not path.exists():
        raise FileNotFoundError(f"Palace executable not found: {path}")
    return path


def palace_binary(executable: str | Path = None) -> Path | None:
    """The ``palace-<arch>.bin`` program next to the launcher script (None if not found)."""
    path = palace_executable(executable).resolve()
    if path.name.endswith(".bin"):
        return path
    found = sorted(path.parent.glob("palace-*.bin"))
    return found[0] if len(found) == 1 else None


def default_np() -> int:
    """MPI processes used when ``np`` is not given: the available cores minus two, at least one."""
    return max(1, available_cores() - 2)


def _log_excerpt(log_path: Path, n: int = 25) -> str:
    """Palace's own error message from a log (``Verification failed: ...``), else the last lines."""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    for i, line in enumerate(lines):
        if line.startswith("Verification failed"):
            message = [line]
            for more in lines[i + 1:]:
                if not more.strip() or more.lstrip().startswith("..."):
                    break
                message.append(more)
            return "\n".join(message)
    return "\n".join(lines[-n:])


def _stop(proc: subprocess.Popen):
    """Stops Palace and the MPI processes it started (they share its process group)."""
    try:
        if sys.platform.startswith("win"):
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_palace(config_file: str | Path, *, log_file: str | Path, np: int = None, nt: int = None,
               launcher: str = None, launcher_args: str = None, executable: str | Path = None,
               timeout: float = None, quiet: bool = False, dry_run: bool = False,
               workdir: str | Path = None) -> None:
    """
    Runs Palace on a config file and waits for it to finish.

    Palace runs in ``workdir`` (default: the config file's folder), so relative paths in the
    config (``Model.Mesh``, ``Problem.Output``) are relative to it. The calling process's current
    folder is not changed.
    Execution settings are passed to Palace's ``palace`` launcher script as they are.

    Args:
        config_file (str | Path): The Palace JSON config.
        log_file (str | Path): Receives Palace's output (overwritten).
        np (int): MPI processes. Defaults to the available cores minus two (at least one).
        nt (int): OpenMP threads per process (OpenMP builds only). Defaults to Palace's default.
        launcher (str): MPI launcher, e.g. ``"mpirun"`` or ``"srun"``. Defaults to Palace's
            default (``mpirun``).
        launcher_args (str): Extra launcher arguments, e.g. ``"--bind-to core"``.
        executable (str | Path): The ``palace`` script or its folder. Defaults to detect_palace().
        timeout (float): Seconds before Palace is stopped. Defaults to no limit.
        quiet (bool): Do not print Palace's output while it runs (it is always logged).
        dry_run (bool): Only let Palace check the config file.
        workdir (str | Path): Palace's current folder. Defaults to the config file's folder.

    Raises:
        PalaceError: on a non-zero exit code or a timeout, with the log path and its last lines.
    """
    config_file = Path(config_file).resolve()
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(palace_executable(executable)), "-np", str(np or default_np())]
    if nt is not None:
        cmd += ["-nt", str(nt)]
    if launcher is not None:
        cmd += ["-launcher", launcher]
    if launcher_args:
        cmd += ["-launcher-args", launcher_args]
    if dry_run:
        cmd.append("--dry-run")
    cmd.append(str(config_file))

    with open(log_file, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=workdir or config_file.parent, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                errors="replace", start_new_session=True)

        def copy_output():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if not quiet:
                    print(line, end="", flush=True)

        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(proc)
            reader.join(timeout=10)
            raise PalaceError(f"Palace stopped after the {timeout} s timeout; log: {log_file}\n"
                              f"{_log_excerpt(log_file)}") from None
        except KeyboardInterrupt:
            _stop(proc)
            raise
        reader.join()

    if proc.returncode != 0:
        what = "config check" if dry_run else "run"
        raise PalaceError(f"Palace {what} failed (exit code {proc.returncode}); log: {log_file}\n"
                          f"{_log_excerpt(log_file)}")
