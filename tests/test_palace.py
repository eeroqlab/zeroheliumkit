"""Palace: configs with group names, checks, the runner, result tables, and solve_palace."""

import json
import math
import os
import stat
import warnings

import gmsh
import pytest
import yaml

from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session
from zeroheliumkit.palace import (PalaceConfigError, PalaceError, check_palace, detect_palace,
                                  load_table, palace_groups, palace_template, read_palace,
                                  run_palace, solve_palace, write_palace_schema)
from zeroheliumkit.palace import runner as palace_runner
from zeroheliumkit.palace.config import extra_problems, resolve_attributes, schema_problems
from zeroheliumkit._steps import plain

CAVITY = (20.0, 10.0, 15.0)  # mm; PEC box
PLATES = (10.0, 10.0, 2.0)   # mm; PEC bottom and top, lumped port on the x = 0 side


def make_box(path, size, groups, h):
    """A box meshed with volume VACUUM = 1 and surface groups selected by face centre."""
    start_gmsh_session()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(path.stem)
        vol = gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        faces = [t for _, t in gmsh.model.getBoundary([(3, vol)], oriented=False)]
        centre = {f: gmsh.model.occ.getCenterOfMass(2, f) for f in faces}
        gmsh.model.addPhysicalGroup(3, [vol], 1, name="VACUUM")
        for i, (name, selected) in enumerate(groups.items()):
            gmsh.model.addPhysicalGroup(2, [f for f in faces if selected(centre[f])], i + 2, name=name)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(path))
    finally:
        end_gmsh_session()


@pytest.fixture(scope="session")
def meshes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("palace_mesh")
    make_box(folder / "cavity.msh", CAVITY, {"walls": lambda c: True}, h=3.0)
    d = PLATES[2]
    make_box(folder / "plates.msh", PLATES, {"bottom": lambda c: abs(c[2]) < 1e-9,
                                             "top": lambda c: abs(c[2] - d) < 1e-9,
                                             "port": lambda c: abs(c[0]) < 1e-9}, h=1.5)
    return folder


@pytest.fixture(scope="session")
def palace_path():
    path = detect_palace()
    if path is None:
        pytest.skip("Palace not installed")
    return path


@pytest.fixture
def fake_palace(tmp_path, monkeypatch):
    """A stand-in for the 'palace' script: prints its arguments and folder, then exits."""
    exe = tmp_path / "bin" / "palace"
    exe.parent.mkdir()
    exe.write_text('#!/bin/bash\necho "ARGS $@"\necho "CWD $(pwd -P)"\n'
                   '[ -n "$FAKE_SLEEP" ] && sleep "$FAKE_SLEEP"\n'
                   'echo "last line"\nexit "${FAKE_EXIT:-0}"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def eigen_config():
    return {
        "Problem": {"Type": "Eigenmode"},
        "Model": {"L0": 1.0e-3},
        "Domains": {"Materials": [{"Attributes": ["VACUUM"], "Permittivity": 1.0}],
                    "Postprocessing": {"Energy": [{"Index": 1, "Attributes": ["VACUUM"]}]}},
        "Boundaries": {"PEC": {"Attributes": ["walls"]}},
        "Solver": {"Order": 2, "Eigenmode": {"N": 2, "Tol": 1e-8, "Target": 10.0, "Save": 0},
                   "Linear": {"Type": "Default", "Tol": 1e-8, "MaxIts": 200}},
        "_np": 3,  # execution detail: ignored
    }


def driven_config():
    return {
        "Problem": {"Type": "Driven"},
        "Model": {"L0": 1.0e-3},
        "Domains": {"Materials": [{"Attributes": ["VACUUM"], "Permittivity": 1.0}]},
        "Boundaries": {"PEC": {"Attributes": ["bottom", "top"]},
                       "LumpedPort": [{"Index": 1, "R": 50.0, "Excitation": True,
                                       "Elements": [{"Attributes": ["port"], "Direction": "+Z"}]}]},
        "Solver": {"Order": 2, "Driven": {"MinFreq": 0.5, "MaxFreq": 1.0, "FreqStep": 0.5, "SaveStep": 0},
                   "Linear": {"Type": "Default", "Tol": 1e-8, "MaxIts": 200}},
    }


# ---------------------------------------------------------------- groups and names

def test_palace_groups_from_msh_and_mesh_folder(meshes, tmp_path):
    groups = {"volumes": {"VACUUM": 1}, "surfaces": {"bottom": 2, "top": 3, "port": 4}}
    assert palace_groups(meshes / "plates.msh") == groups

    folder = tmp_path / "mesh"  # laid out like build_mesh leaves it
    (folder / "geo").mkdir(parents=True)
    (folder / "geo" / "plates.msh").write_bytes((meshes / "plates.msh").read_bytes())
    (folder / "plates.yaml").write_text(yaml.safe_dump({"meshfile": "geo/plates.msh"}))
    assert palace_groups(folder) == groups


def test_names_are_replaced_by_numbers_and_checked():
    groups = {"volumes": {"VACUUM": 1, "DIELECTRIC": 2}, "surfaces": {"gnd": 3, "port1+": 4}}
    config = {"Domains": {"Materials": [{"Attributes": ["VACUUM", 2]}]},
              "Boundaries": {"PEC": {"Attributes": ["gnd"]},
                             "LumpedPort": [{"Index": 1, "Elements": [{"Attributes": ["port1+"]}]}],
                             "Periodic": {"BoundaryPairs": [{"DonorAttributes": ["gnd"],
                                                             "ReceiverAttributes": [4]}]}}}
    resolved, problems = resolve_attributes(config, groups)
    assert problems == []
    assert resolved["Domains"]["Materials"][0]["Attributes"] == [1, 2]
    assert resolved["Boundaries"]["PEC"]["Attributes"] == [3]
    assert resolved["Boundaries"]["LumpedPort"][0]["Elements"][0]["Attributes"] == [4]
    assert resolved["Boundaries"]["Periodic"]["BoundaryPairs"][0]["DonorAttributes"] == [3]
    assert config["Boundaries"]["PEC"]["Attributes"] == ["gnd"]  # input left as it was

    bad = {"Domains": {"Materials": [{"Attributes": ["gnd"]}]},
           "Boundaries": {"PEC": {"Attributes": ["gdn", 9, True]}}}
    _, problems = resolve_attributes(bad, groups)
    assert problems[0].startswith("Domains.Materials[0].Attributes[0]: 'gnd' is not a volume")
    assert "'gnd' is a surface" in problems[0]
    assert problems[1].startswith("Boundaries.PEC.Attributes[0]: 'gdn' is not a surface")
    assert "surfaces: gnd, port1+" in problems[1]
    assert problems[2].startswith("Boundaries.PEC.Attributes[1]: no surface with number 9")
    assert "True is not a group name or number" in problems[3]


def test_solver_block_must_match_problem_type():
    assert extra_problems({"Problem": {"Type": "Eigenmode"}, "Solver": {"Eigenmode": {}}}) == []
    (problem,) = extra_problems({"Problem": {"Type": "Eigenmode"}, "Solver": {"Driven": {}}})
    assert "needs the 'Eigenmode' block (found: Driven)" in problem


def test_check_without_schema_warns_and_still_checks_names(meshes, fake_palace):
    with pytest.warns(UserWarning, match="not checked against Palace's schema"):
        ready = check_palace(driven_config(), meshes / "plates.msh", executable=fake_palace)
    assert ready["Boundaries"]["PEC"]["Attributes"] == [2, 3]
    assert ready["Model"]["Mesh"] == str((meshes / "plates.msh").resolve())
    assert ready["Problem"]["Output"] == "postpro"

    config = driven_config()
    config["Boundaries"]["PEC"]["Attributes"] = ["botom", "top"]
    with pytest.warns(UserWarning), pytest.raises(PalaceConfigError, match="'botom' is not a surface"):
        check_palace(config, meshes / "plates.msh", executable=fake_palace)


def test_plain_turns_omegaconf_into_dicts():
    omegaconf = pytest.importorskip("omegaconf")
    cfg = omegaconf.OmegaConf.create({"f0": 6.5, "Solver": {"Eigenmode": {"Target": "${f0}"}},
                                      "Attributes": ["a", 1]})
    assert plain(cfg) == {"f0": 6.5, "Solver": {"Eigenmode": {"Target": 6.5}}, "Attributes": ["a", 1]}


# ---------------------------------------------------------------- templates

def test_templates(tmp_path):
    for kind in ("eigenmode", "driven"):
        config = palace_template(kind)
        assert config["Problem"]["Type"].lower() == kind
        assert "Mesh" not in config["Model"] and "Output" not in config["Problem"]
    path = tmp_path / "eig.yaml"
    assert palace_template("eigenmode", path) == yaml.safe_load(path.read_text())
    assert "# " in path.read_text()  # the comments are kept in the file
    with pytest.raises(FileExistsError):
        palace_template("eigenmode", path)
    with pytest.raises(ValueError, match="driven"):
        palace_template("transient")


# ---------------------------------------------------------------- runner (fake Palace)

def test_run_passes_launch_options_and_logs(tmp_path, fake_palace, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "palace.json").write_text("{}")
    log = run_dir / "logs" / "palace.log"
    run_palace(run_dir / "palace.json", log_file=log, np=4, nt=2, launcher="srun",
               launcher_args="--cpu-bind=cores", executable=fake_palace)
    text = log.read_text()
    assert (f"ARGS -np 4 -nt 2 -launcher srun -launcher-args --cpu-bind=cores "
            f"{(run_dir / 'palace.json').resolve()}") in text
    assert f"CWD {run_dir.resolve()}" in text  # runs in the config's folder
    assert "last line" in capsys.readouterr().out  # streamed to the screen

    run_palace(run_dir / "palace.json", log_file=log, np=1, executable=fake_palace.parent,
               quiet=True, dry_run=True)
    assert "--dry-run" in log.read_text()
    assert capsys.readouterr().out == ""


def test_default_np_leaves_two_cores(monkeypatch):
    monkeypatch.setattr(palace_runner, "available_cores", lambda: 12)
    assert palace_runner.default_np() == 10
    monkeypatch.setattr(palace_runner, "available_cores", lambda: 2)
    assert palace_runner.default_np() == 1


def test_failed_run_raises_with_log_tail(tmp_path, fake_palace, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "3")
    (tmp_path / "palace.json").write_text("{}")
    with pytest.raises(PalaceError, match="exit code 3") as err:
        run_palace(tmp_path / "palace.json", log_file=tmp_path / "palace.log", np=1,
                   executable=fake_palace, quiet=True)
    assert "last line" in str(err.value) and "palace.log" in str(err.value)


def test_timeout_stops_palace(tmp_path, fake_palace, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "30")
    (tmp_path / "palace.json").write_text("{}")
    with pytest.raises(PalaceError, match="timeout"):
        run_palace(tmp_path / "palace.json", log_file=tmp_path / "palace.log", np=1,
                   executable=fake_palace, quiet=True, timeout=1)


def test_deprecated_runner_runs_in_cwd(tmp_path, fake_palace, monkeypatch):
    from zeroheliumkit.palace import (PalaceRunner, PalaceConfig, ProblemConfig, ModelConfig,
                                      DomainConfig, BoundaryConfig, SolverConfig, EigenConfig)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "postpro").mkdir()
    with pytest.warns(FutureWarning, match="removed in ZeroHeliumKit 0.8.0"):
        config = PalaceConfig(Problem=ProblemConfig(Type="Eigenmode", Output="postpro/"),
                              Model=ModelConfig(Refinement={}), Domains=DomainConfig([], {}),
                              Boundaries=BoundaryConfig(PEC={"Attributes": [3]}),
                              Solver=SolverConfig(Eigenmode=EigenConfig()))
        runner = PalaceRunner("eigen", config, exec_path=str(fake_palace))
    runner.run(multicore=2)
    log = (tmp_path / "postpro" / "eigen.log").read_text()
    assert "ARGS -np 2" in log and f"CWD {tmp_path.resolve()}" in log


# ---------------------------------------------------------------- result tables

def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(f"{h:>27}" for h in header)]
    lines += [",".join(f"{v:+27.12e}" for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_eigenmode_scalars(tmp_path):
    post = tmp_path / "postpro"
    write_csv(post / "eig.csv", ["m", "Re{f} (GHz)", "Im{f} (GHz)", "Q", "Error (Bkwd.)", "Error (Abs.)"],
              [[1, 6.5, 1e-4, 3.2e4, 0, 0], [2, 7.1, 1e-3, 3.5e3, 0, 0], [3, 9.0, 0, 1e9, 0, 0]])
    write_csv(post / "port-Q.csv", ["m", "Q_ext[1]", "κ_ext[1] (GHz)"], [[1, 4e4, 1.6e-4], [2, 5e3, 1.4e-3], [3, 1, 1]])
    write_csv(post / "domain-E.csv", ["m", "E_elec (J)", "E_elec[1] (J)", "p_elec[1]", "p_elec[2]", "p_mag[1]"],
              [[1, 1, 0.9, 0.9, 0.1, 0.5], [2, 1, 0.8, 0.8, 0.2, 0.4], [3, 1, 1, 1, 0, 1]])
    (tmp_path / "metadata.yaml").write_text(yaml.safe_dump(
        {"problem": "Eigenmode", "n_modes": 2, "energy_labels": {1: "DIELECTRIC", 2: 2}}))
    assert read_palace(tmp_path) == {
        "n_modes": 2, "f_1": 6.5, "Q_1": 3.2e4, "f_2": 7.1, "Q_2": 3.5e3,
        "Q_ext_1_1": 4e4, "kappa_ext_1_1": 1.6e-4, "Q_ext_1_2": 5e3, "kappa_ext_1_2": 1.4e-3,
        "p_elec_DIELECTRIC_1": 0.9, "p_elec_DIELECTRIC_2": 0.8, "p_elec_2_1": 0.1, "p_elec_2_2": 0.2,
        "p_mag_DIELECTRIC_1": 0.5, "p_mag_DIELECTRIC_2": 0.4}


def test_read_driven_scalars_and_tables(tmp_path):
    write_csv(tmp_path / "postpro" / "port-S.csv", ["f (GHz)", "|S[1][1]| (dB)", "arg(S[1][1]) (deg.)"],
              [[5.0, -0.1, -10], [6.0, -3.0, -20], [7.0, -0.2, -30]])
    (tmp_path / "metadata.yaml").write_text(yaml.safe_dump({"problem": "Driven"}))
    assert read_palace(tmp_path) == {"n_freq": 3, "f_min": 5.0, "f_max": 7.0}

    table = load_table(tmp_path, "port-S")
    assert table.columns == ["f (GHz)", "|S[1][1]| (dB)", "arg(S[1][1]) (deg.)"]
    assert table["|S[1][1]| (dB)"].to_list() == [-0.1, -3.0, -0.2]
    assert load_table(tmp_path / "postpro", "port-S.csv").equals(table)
    with pytest.raises(FileNotFoundError, match="tables: port-S"):
        load_table(tmp_path, "eig")


def test_read_unfinished_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata.yaml"):
        read_palace(tmp_path)


# ---------------------------------------------------------------- with Palace

@pytest.mark.palace
def test_schema_check_finds_mistakes(meshes, palace_path):
    config = driven_config()
    config["Solver"]["Driven"]["MinFrq"] = 1.0
    config["Solver"]["Order"] = 0
    config["Boundaries"]["LumpedPort"][0]["Elements"][0]["Direction"] = "+Q"
    config["Boundaries"]["PEC"]["Attributes"] = ["botom"]
    with pytest.raises(PalaceConfigError) as err:
        check_palace(config, meshes / "plates.msh", executable=palace_path)
    problems = err.value.problems
    assert len(problems) == 4  # the unknown name is reported once
    assert any(p.startswith("Solver.Driven.MinFrq: unknown field (Solver.Driven fields: MinFreq,")
               for p in problems)
    assert any(p.startswith("Solver.Order:") for p in problems)
    assert any(p.startswith("Boundaries.LumpedPort[0].Elements[0].Direction:") for p in problems)


@pytest.mark.palace
def test_schema_copy_accepts_names_and_templates(tmp_path, palace_path):
    schema = write_palace_schema(tmp_path, executable=palace_path)
    assert schema == tmp_path / "palace-schema" / "config-schema.json"
    for kind in ("eigenmode", "driven"):
        config = palace_template(kind)
        config["Problem"]["Output"] = "postpro"
        assert schema_problems(config, schema.parent) == []  # names allowed, Mesh optional


@pytest.mark.palace
def test_eigenmode_of_a_cavity(meshes, palace_path, tmp_path, monkeypatch):
    """TE101 of a PEC box: f = c/2 * sqrt(1/a^2 + 1/c^2)."""
    scratch = tmp_path / "cwd"
    scratch.mkdir()
    monkeypatch.chdir(scratch)
    mesh_bytes = (meshes / "cavity.msh").read_bytes()
    run = tmp_path / "eig"

    result = solve_palace(meshes / "cavity.msh", eigen_config(), run, np=2, quiet=True,
                          executable=palace_path)
    a, _, c = (x * 1e-3 for x in CAVITY)
    f101 = 299792458 / 2 * math.sqrt(1 / a**2 + 1 / c**2) / 1e9
    assert result["n_modes"] == 2 and set(result) >= {"f_1", "Q_1", "f_2", "p_elec_VACUUM_1"}
    assert result["f_1"] == pytest.approx(f101, rel=2e-3)
    assert result["p_elec_VACUUM_1"] == pytest.approx(1.0)
    assert read_palace(run) == result

    palace_json = json.loads((run / "palace.json").read_text())
    assert palace_json["Boundaries"]["PEC"]["Attributes"] == [2]
    assert not os.path.isabs(palace_json["Model"]["Mesh"])
    metadata = yaml.safe_load((run / "metadata.yaml").read_text())
    assert metadata["config"]["Boundaries"]["PEC"]["Attributes"] == ["walls"]  # as given
    assert "_np" not in metadata["config"] and metadata["versions"]["palace"].startswith("v")
    assert (run / "logs" / "palace.log").is_file()
    assert (meshes / "cavity.msh").read_bytes() == mesh_bytes
    assert list(scratch.iterdir()) == []

    with pytest.raises(FileExistsError):
        solve_palace(meshes / "cavity.msh", eigen_config(), run, np=2, quiet=True,
                     executable=palace_path)


@pytest.mark.palace
def test_driven_parallel_plates(meshes, palace_path, tmp_path):
    """A parallel-plate capacitor on a 50 ohm port: S11 = (1 - jwRC) / (1 + jwRC)."""
    run = tmp_path / "drv"
    result = solve_palace(meshes / "plates.msh", driven_config(), run, np=2, quiet=True,
                          executable=palace_path)
    assert result == {"n_freq": 2, "f_min": 0.5, "f_max": 1.0}
    s11 = load_table(run, "port-S")
    w, l, d = (x * 1e-3 for x in PLATES)
    capacitance = 8.8541878128e-12 * w * l / d
    phase = -2 * math.degrees(math.atan(2 * math.pi * 0.5e9 * 50 * capacitance))
    assert s11["arg(S[1][1]) (deg.)"][0] == pytest.approx(phase, rel=0.02)
    assert abs(s11["|S[1][1]| (dB)"][0]) < 1e-3

    # rerun with overwrite: the old run's tables are removed first
    (run / "postpro" / "stale.csv").write_text("x\n1\n")
    solve_palace(meshes / "plates.msh", driven_config(), run, np=2, quiet=True,
                 executable=palace_path, overwrite=True)
    assert not (run / "postpro" / "stale.csv").exists()


@pytest.mark.palace
def test_failed_palace_run_raises(meshes, palace_path, tmp_path):
    config = driven_config()
    config["Boundaries"]["LumpedPort"][0]["Excitation"] = False  # valid config, nothing driven
    with pytest.raises(PalaceError, match="must specify at least one excitation"):
        solve_palace(meshes / "plates.msh", config, tmp_path / "bad", np=1, quiet=True,
                     executable=palace_path)
    assert (tmp_path / "bad" / "logs" / "palace.log").is_file()
    assert not (tmp_path / "bad" / "metadata.yaml").exists()
