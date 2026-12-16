import asyncio
import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pytest
import yaml

from zeroheliumkit.freefem.edp import EDPpreparer, freefem_relpath
from zeroheliumkit.freefem.results import FreeFemResultParser
from zeroheliumkit.freefem.runner import (FreeFEM, FreeFEMrunner, FreeFemError, available_cores,
                                         run_edp)


def fake_freefem(tmp_path: Path, body: str) -> str:
    """An executable standing in for FreeFem++: a shell script with the given body."""
    exe = tmp_path / "fake_freefem"
    exe.write_text("#!/bin/sh\n" + body + "\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


@pytest.fixture
def edp(tmp_path) -> Path:
    path = tmp_path / "run" / "edp" / "ff_a.edp"
    path.parent.mkdir(parents=True)
    path.write_text("// dummy\n")
    return path


# ---------------------------------------------------------
# paths written into scripts
# ---------------------------------------------------------

def test_relpath_is_relative_with_forward_slashes(tmp_path):
    assert freefem_relpath(tmp_path / "geo" / "m.msh", tmp_path) == "geo/m.msh"
    assert freefem_relpath(tmp_path / "mesh.msh", tmp_path / "run") == "../mesh.msh"


def test_relpath_accepts_cwd_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert freefem_relpath("dump/geo/m.msh", "dump") == "geo/m.msh"


def test_edp_contains_only_workdir_relative_paths(box_config):
    workdir = box_config.parent
    edps = EDPpreparer(str(box_config))

    code = Path(edps.edp_files[0]).read_text()
    assert 'gmshload3("../mesh/geo/box.msh")' in code  # the mesh folder is next to the run folder
    assert 'ofstream phi("edp/phi_bottom.npy", binary)' in code
    assert 'ofstream cmextract("edp/cm_bottom.txt")' in code
    assert str(workdir) not in code
    assert str(workdir.resolve()) not in code


def test_adapted_mesh_path_is_relative(box_config):
    config = yaml.safe_load(box_config.read_text())
    config["adaptation_config"] = {"n_adapt": 2, "err_target": 0.01, "hmin": 500.0, "hmax": 5.0,
                                   "anisotropy": False, "save_mesh": True}
    box_config.write_text(yaml.safe_dump(config))

    code = Path(EDPpreparer(str(box_config)).edp_files[0]).read_text()
    assert 'savemesh(Th, "geo/bottom_adapted.mesh")' in code


# ---------------------------------------------------------
# runner (fake FreeFem++)
# ---------------------------------------------------------

def test_run_edp_runs_in_workdir_and_logs(tmp_path, edp):
    exe = fake_freefem(tmp_path, 'pwd\necho "Ok: Normal End"')
    workdir = edp.parent.parent
    log = workdir / "logs" / "ff_a.log"
    cwd_before = os.getcwd()

    run_edp(edp, exe, workdir, log)

    assert Path(log.read_text().splitlines()[0]).resolve() == workdir.resolve()
    assert os.getcwd() == cwd_before


def test_run_edp_raises_on_nonzero_exit_with_log_tail(tmp_path, edp):
    exe = fake_freefem(tmp_path, 'echo "syntax error on line 3"\nexit 1')
    log = tmp_path / "logs" / "ff_a.log"

    with pytest.raises(FreeFemError) as err:
        run_edp(edp, exe, edp.parent.parent, log)

    assert str(log) in str(err.value)
    assert "syntax error on line 3" in str(err.value)
    assert "exit code 1" in str(err.value)


def test_run_edp_raises_without_normal_end(tmp_path, edp):
    exe = fake_freefem(tmp_path, 'echo "half done"')
    with pytest.raises(FreeFemError, match="half done"):
        run_edp(edp, exe, edp.parent.parent, tmp_path / "x.log")


def test_run_edp_raises_on_empty_output(tmp_path, edp):
    exe = fake_freefem(tmp_path, "true")
    with pytest.raises(FreeFemError):
        run_edp(edp, exe, edp.parent.parent, tmp_path / "x.log")


def test_run_edp_timeout_retries_then_raises(tmp_path, edp):
    counter = tmp_path / "attempts"
    exe = fake_freefem(tmp_path, f'echo x >> "{counter}"\nsleep 5')

    with pytest.raises(FreeFemError, match="Timeout"):
        # 1 s per attempt: with less, a busy machine may stop the fake before its first line
        run_edp(edp, exe, edp.parent.parent, tmp_path / "x.log", timeout=1.0, retry=1)

    assert len(counter.read_text().splitlines()) == 2


def test_runner_runs_all_scripts_then_reports_every_failure(tmp_path):
    workdir = tmp_path / "run"
    (workdir / "edp").mkdir(parents=True)
    files = []
    for name in ["ok", "bad1", "bad2"]:
        f = workdir / "edp" / f"ff_{name}.edp"
        f.write_text(name)
        files.append(str(f))
    # fails for scripts whose content starts with "bad"
    exe = fake_freefem(tmp_path, 'if grep -q bad "$2"; then echo "broken $2"; exit 1; fi\necho "Ok: Normal End"')

    with pytest.raises(FreeFemError) as err:
        FreeFEMrunner(files, workdir).run_sync(cores=1, freefem_path=exe)

    assert "2 FreeFEM run(s) failed" in str(err.value)
    assert "ff_bad1.edp" in str(err.value) and "ff_bad2.edp" in str(err.value)
    for name in ["ok", "bad1", "bad2"]:
        assert (workdir / "logs" / f"ff_{name}.log").exists()


def test_async_runner_raises_like_sync(tmp_path, edp):
    exe = fake_freefem(tmp_path, "exit 1")
    runner = FreeFEMrunner([str(edp)], edp.parent.parent)
    with pytest.raises(FreeFemError):
        asyncio.run(runner.run(cores=1, freefem_path=exe))


def test_cores_over_limit_raises(tmp_path, edp, monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    exe = fake_freefem(tmp_path, 'echo "Ok: Normal End"')
    with pytest.raises(ValueError, match="available"):
        FreeFEMrunner([str(edp)], edp.parent.parent).run_sync(cores=3, freefem_path=exe)


def test_available_cores_uses_slurm_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "7")
    assert available_cores() == 7
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert available_cores() >= 1


# ---------------------------------------------------------
# end to end with real FreeFem++
# ---------------------------------------------------------

def check_parallel_plate_results(workdir: Path):
    meta = yaml.safe_load((workdir / "metadata.yaml").read_text())
    assert meta["Control Electrodes"] == ["bottom", "top"]
    # parallel plate, area 10x10 um, gap 2 um: C = eps0 * A / d = 50 (units of eps0 * um).
    # Only magnitudes are checked: here the electrodes are outer boundary faces, so the
    # normal-based charge integral (written for electrodes inside the mesh) flips the sign.
    cm = np.array(meta["Capacitance Matrix"])
    np.testing.assert_allclose(np.abs(cm), 50, rtol=0.02)
    np.testing.assert_allclose(cm, cm.T, rtol=0.02)
    assert np.sign(cm[0, 0]) == -np.sign(cm[0, 1])
    assert (workdir / "results" / "phi.parquet").exists()
    assert not list((workdir / "edp").glob("*.npy"))  # raw files removed
    assert meta["Config File"] == "freefem.yaml"
    assert meta["Versions"]["freefem"].startswith("FreeFem++ v")
    FreeFemResultParser(workdir / "metadata.yaml")  # its table skips the record entries


@pytest.mark.freefem
def test_run_sync_end_to_end(box_config, freefem_path, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # results must not depend on the caller's cwd

    FreeFEM(str(box_config)).run_sync(cores=2, freefem_path=freefem_path)

    check_parallel_plate_results(box_config.parent)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.freefem
def test_async_run_end_to_end(box_config, freefem_path):
    asyncio.run(FreeFEM(str(box_config)).run(cores=2, freefem_path=freefem_path))
    check_parallel_plate_results(box_config.parent)


@pytest.mark.freefem
def test_moved_run_folder_still_runs(box_config, freefem_path, tmp_path):
    # the run folder and the mesh folder it uses, moved together (e.g. a whole study)
    edps = EDPpreparer(str(box_config))
    study = tmp_path / "study"
    study.mkdir()
    shutil.move(str(tmp_path / "mesh"), study / "mesh")
    shutil.move(str(box_config.parent), study / "run")
    moved = study / "run"

    edp_files = [str(moved / "edp" / Path(f).name) for f in edps.edp_files]
    FreeFEMrunner(edp_files, moved).run_sync(cores=2, freefem_path=freefem_path)

    assert (moved / "edp" / "cm_bottom.txt").exists()
    assert (moved / "edp" / "phi_top.npy").exists()
