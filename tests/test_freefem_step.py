"""The FreeFEM steps: mesh folder + plain config -> run folder + scalars; reading a run back."""

import shutil

import numpy as np
import pytest
import yaml

from zeroheliumkit.freefem import FreeFemResultParser, read_freefem, solve_freefem
from zeroheliumkit.freefem.config import ExtractConfig, MeshAdaptationConfig
from zeroheliumkit.freefem.step import find_mesh_config, solver_settings

# what a simflow stage would get from its YAML config section
SOLVER_YAML = """
dielectric_constants: {VACUUM: 1.0}
ff_polynomial: 1
extract_opt:
  - {name: phi, quantity: phi, plane: xy, coordinate1: [1, 9, 5], coordinate2: [1, 9, 4],
     coordinate3: [0.5, 1.0]}
_np: 2            # execution detail: ignored by the step
"""


def test_solver_settings_from_yaml():
    s = solver_settings(yaml.safe_load(SOLVER_YAML))
    assert "_np" not in s
    (e,) = s["extract_opt"]
    assert isinstance(e, ExtractConfig) and e.coordinate1 == (1, 9, 5) and e.coordinate3 == [0.5, 1.0]

    s = solver_settings({"dielectric_constants": {}, "ff_polynomial": 1,
                         "extract_opt": {"name": "a", "quantity": "Ez", "plane": "yz",
                                         "coordinate1": [0, 1, 2], "coordinate2": [0, 1, 2],
                                         "coordinate3": 0.0},
                         "adaptation_config": {"n_adapt": 2, "hmin": 500, "hmax": 5}})
    assert len(s["extract_opt"]) == 1
    assert s["adaptation_config"] == MeshAdaptationConfig(n_adapt=2, hmin=500.0, hmax=5.0)


def test_find_mesh_config(tmp_path, box_mesh_dir):
    assert find_mesh_config(box_mesh_dir.parent) == box_mesh_dir
    assert find_mesh_config(box_mesh_dir) == box_mesh_dir
    (box_mesh_dir.parent / "notes.yaml").write_text("a: 1\n")  # other YAMLs are fine
    assert find_mesh_config(box_mesh_dir.parent) == box_mesh_dir

    shutil.copy(box_mesh_dir, box_mesh_dir.parent / "box2.yaml")
    with pytest.raises(ValueError, match="box2.yaml"):
        find_mesh_config(box_mesh_dir.parent)
    with pytest.raises(FileNotFoundError):
        find_mesh_config(tmp_path / "nope")


def test_read_freefem_needs_a_finished_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata.yaml"):
        read_freefem(tmp_path)


@pytest.mark.freefem
def test_solve_freefem_end_to_end(tmp_path, box_mesh_dir, freefem_path, monkeypatch):
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    mesh_yaml = box_mesh_dir.read_bytes()
    run = tmp_path / "run"

    result = solve_freefem(box_mesh_dir.parent, yaml.safe_load(SOLVER_YAML), run,
                           freefem_path=freefem_path)

    # parallel plate 10x10 um, gap 2 um: |C| = eps0 * A / d = 50 (sign: see test_freefem_runner)
    assert result["n_electrodes"] == 2
    c = np.array([[result["C_bottom_bottom"], result["C_bottom_top"]],
                  [result["C_top_bottom"], result["C_top_top"]]])
    np.testing.assert_allclose(np.abs(c), 50, rtol=0.02)
    assert all(isinstance(v, (int, float)) for v in result.values())  # scalars for a results table

    assert read_freefem(run) == result  # re-parsing needs no rerun
    assert box_mesh_dir.read_bytes() == mesh_yaml and list(cwd.iterdir()) == []
    assert "_np" not in yaml.safe_load((run / "freefem.yaml").read_text())

    parser = FreeFemResultParser(run, show=False)  # a run folder works as well as metadata.yaml
    parser.load_data("phi")                        # from <run>/results/
    assert set(parser.data) == {"bottom", "top", "xlist", "ylist"}

    with pytest.raises(FileExistsError):
        solve_freefem(box_mesh_dir.parent, yaml.safe_load(SOLVER_YAML), run, freefem_path=freefem_path)
