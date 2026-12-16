"""The FreeFEM steps: mesh folder + plain config -> run folder + scalars; reading a run back."""

import shutil
from pathlib import Path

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


# ---------------------------------------------------------------- extract names

def extract(name, **kwargs):
    return ExtractConfig(name, "phi", "xy", (1, 9, 5), (1, 9, 4), 0.5, **kwargs)


def test_extract_names_must_be_freefem_identifiers():
    for name in ("phi", "phi2", "result1", "Ezxz"):
        assert extract(name).name == name
    with pytest.raises(ValueError, match=r"'phi_xy': use letters and digits only.*e.g. 'phixy'"):
        extract("phi_xy")
    for name in ("2phi", "phi-xy", "phi xy", "", "φ"):
        with pytest.raises(ValueError, match="letters and digits only"):
            extract(name)
    for name in ("u", "x", "eps", "Th", "zcoords", "real"):  # names the scripts or FreeFEM use
        with pytest.raises(ValueError, match="already a name"):
            extract(name)


def test_ffconfigurator_checks_dict_entries_and_repeats_before_writing(tmp_path, box_mesh_dir):
    from zeroheliumkit.freefem.config import FFconfigurator
    entry = {"name": "phi_xy", "quantity": "phi", "plane": "xy", "coordinate1": (1, 9, 5),
             "coordinate2": (1, 9, 4), "coordinate3": [0.5]}
    with pytest.raises(ValueError, match="'phi_xy'"):  # a dict entry skips ExtractConfig itself
        FFconfigurator(config_file=str(box_mesh_dir), dielectric_constants={"VACUUM": 1.0},
                       ff_polynomial=1, extract_opt=[entry], workdir=tmp_path / "a")
    with pytest.raises(ValueError, match="repeated: phi"):
        FFconfigurator(config_file=str(box_mesh_dir), dielectric_constants={"VACUUM": 1.0},
                       ff_polynomial=1, extract_opt=[extract("phi"), entry | {"name": "phi"}],
                       workdir=tmp_path / "b")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_solve_freefem_reports_a_bad_name_before_running(tmp_path, box_mesh_dir):
    cfg = yaml.safe_load(SOLVER_YAML)
    cfg["extract_opt"][0]["name"] = "phi_xy"
    with pytest.raises(ValueError, match="'phi_xy'"):
        solve_freefem(box_mesh_dir.parent, cfg, tmp_path / "run")
    assert not (tmp_path / "run").exists()


# ---------------------------------------------------------------- electrode names

def test_capacitance_keys_allow_underscores_but_not_clashing_keys():
    from zeroheliumkit.freefem.step import capacitance_keys
    keys = capacitance_keys(["gate_1", "res", "port1+"])
    assert keys[("gate_1", "res")] == "C_gate_1_res" and len(set(keys.values())) == 9
    with pytest.raises(ValueError, match=r"\('a_b', 'c'\) and \('a', 'b_c'\) both give the result key 'C_a_b_c'"):
        capacitance_keys(["a_b", "c", "a", "b_c"])


def with_electrodes(mesh_yaml, names):
    config = yaml.safe_load(mesh_yaml.read_text())
    config["physicalSurfaces"] = dict(zip(names, config["physicalSurfaces"].values()))
    mesh_yaml.write_text(yaml.safe_dump(config))


def test_solve_freefem_finds_clashing_electrode_names_before_running(tmp_path, box_mesh_dir):
    config = yaml.safe_load(box_mesh_dir.read_text())
    config["physicalSurfaces"] = {"a_b": 2, "c": 3, "a": 4, "b_c": 5}
    box_mesh_dir.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="C_a_b_c"):
        solve_freefem(box_mesh_dir.parent, yaml.safe_load(SOLVER_YAML), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_read_freefem_refuses_clashing_keys(tmp_path):
    (tmp_path / "metadata.yaml").write_text(yaml.safe_dump({
        "Control Electrodes": ["a_b", "c", "a", "b_c"],
        "Capacitance Matrix": [[1.0] * 4] * 4}))
    with pytest.raises(ValueError, match="C_a_b_c"):
        read_freefem(tmp_path)


@pytest.mark.freefem
def test_electrode_names_with_underscores_and_signs_run(tmp_path, box_mesh_dir, freefem_path):
    with_electrodes(box_mesh_dir, ["bottom_plate", "top+"])
    result = solve_freefem(box_mesh_dir.parent, yaml.safe_load(SOLVER_YAML), tmp_path / "run",
                           cores=2, freefem_path=freefem_path)
    assert set(result) == {"n_electrodes", "C_bottom_plate_bottom_plate", "C_bottom_plate_top+",
                           "C_top+_bottom_plate", "C_top+_top+"}
    parser = FreeFemResultParser(tmp_path / "run", show=False)
    parser.load_data(tmp_path / "run" / "results", "phi")
    assert set(parser.get_coupling_constants(0.5).data) == {"bottom_plate", "top+"}


# ---------------------------------------------------------------- dielectric constants

def configure(box_mesh_dir, workdir, constants):
    from zeroheliumkit.freefem.config import FFconfigurator
    config = yaml.safe_load(box_mesh_dir.read_text())
    config["physicalVolumes"] = {"DIELECTRIC": 1, "METAL": 2, "VACUUM": 3}
    box_mesh_dir.write_text(yaml.safe_dump(config))
    return FFconfigurator(config_file=str(box_mesh_dir), dielectric_constants=constants,
                          ff_polynomial=1, extract_opt=[extract("phi")], workdir=workdir)


def test_missing_dielectric_constant_is_named_before_writing(tmp_path, box_mesh_dir):
    with pytest.raises(ValueError, match=r"no value for METAL \(the mesh's physical volumes: "
                                         r"DIELECTRIC, METAL, VACUUM"):
        configure(box_mesh_dir, tmp_path / "run", {"DIELECTRIC": 11.7, "VACUUM": 1.0})
    assert not (tmp_path / "run").exists()


def test_misspelled_volume_is_pointed_out(tmp_path, box_mesh_dir):
    with pytest.raises(ValueError, match="no value for VACUUM.*not volumes of the mesh: Vacuum"):
        configure(box_mesh_dir, tmp_path / "run", {"DIELECTRIC": 11.7, "METAL": 1, "Vacuum": 1.0})


def test_dielectric_constants_must_be_numbers(tmp_path, box_mesh_dir):
    with pytest.raises(ValueError, match="must be numbers"):
        configure(box_mesh_dir, tmp_path / "run", {"DIELECTRIC": "11.7", "METAL": 1, "VACUUM": 1})


def test_extra_dielectric_constants_only_warn(tmp_path, box_mesh_dir):
    with pytest.warns(UserWarning, match="HELIUM, which the mesh does not have"):
        ffc = configure(box_mesh_dir, tmp_path / "run",
                        {"DIELECTRIC": 11.7, "METAL": 1, "VACUUM": 1.0, "HELIUM": 1.057})
    assert ffc.output_file.is_file()


# ---------------------------------------------------------------- symlinked upstream

@pytest.mark.freefem
def test_symlinked_mesh_is_referenced_through_the_link(tmp_path, box_mesh_dir, freefem_path):
    """A cached upstream stage reached through a relative symlink: the run's YAML and its
    .edp scripts both go through the link, never into the other run's folder."""
    cache = tmp_path / "cache"
    cache.mkdir()
    box_mesh_dir.parent.rename(cache / "mesh")
    run = tmp_path / "r1"
    run.mkdir()
    (run / "mesh").symlink_to(Path("..") / "cache" / "mesh", target_is_directory=True)

    solve_freefem(run / "mesh", yaml.safe_load(SOLVER_YAML), run / "freefem", cores=2,
                  freefem_path=freefem_path)
    assert yaml.safe_load((run / "freefem" / "freefem.yaml").read_text())["meshfile"] == "../mesh/geo/box.msh"
    for edp in (run / "freefem" / "edp").glob("*.edp"):
        text = edp.read_text()
        assert '"../mesh/geo/box.msh"' in text and "cache" not in text
    assert read_freefem(run / "freefem")["n_electrodes"] == 2
