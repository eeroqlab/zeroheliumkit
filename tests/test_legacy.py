"""Pre-0.6.2 module paths and names keep working for one release, with a FutureWarning."""

import inspect
import pickle
import subprocess
import sys
import textwrap

import pytest

from zeroheliumkit._legacy import new_module_name, renamed_kwargs
from zeroheliumkit.mesh.surface2d import GMSHmaker2D


def run_fresh(code: str):
    """Runs ``code`` in a new interpreter, so no module is imported (or warned about) yet."""
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc.stdout


CHECK = """
    import warnings

    def legacy(code, old_name):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exec(code, globals())
        msgs = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        assert any(old_name in m for m in msgs), (code, msgs)
        # attributed to the user's line, not to importlib or zeroheliumkit internals
        assert all(w.filename == "<string>" for w in caught if issubclass(w.category, FutureWarning)), \\
            [(w.filename, w.lineno) for w in caught]
"""


def test_old_module_paths_import_the_new_modules_with_a_warning():
    run_fresh(CHECK + """
    import zeroheliumkit.design.core, zeroheliumkit.design.settings
    import zeroheliumkit.mesh, zeroheliumkit.freefem, zeroheliumkit.palace, zeroheliumkit.physics.constants

    legacy("from zeroheliumkit.src.settings import BLUE", "zeroheliumkit.src")
    assert BLUE == zeroheliumkit.design.settings.BLUE

    legacy("import zeroheliumkit.src.core as core", "zeroheliumkit.src.core")
    assert core is zeroheliumkit.design.core

    legacy("from zeroheliumkit.fem import GMSHmaker, FreeFEM, FieldAnalyzer", "zeroheliumkit.fem")
    assert GMSHmaker is zeroheliumkit.mesh.GMSHmaker and FreeFEM is zeroheliumkit.freefem.FreeFEM

    legacy("from zeroheliumkit.fem.freefemer import FreeFEM as F2", "zeroheliumkit.fem.freefemer")
    assert F2 is FreeFEM
    legacy("from zeroheliumkit.fem.gmsh_session import start_gmsh_session", "zeroheliumkit.fem.gmsh_session")
    legacy("from zeroheliumkit.fem.palacer import PalaceConfig", "zeroheliumkit.fem.palacer")
    assert PalaceConfig is zeroheliumkit.palace.PalaceConfig

    import zeroheliumkit.analysis
    legacy("from zeroheliumkit.fem.fieldreader import FieldAnalyzer as FA, FreeFemResultParser as FP, make_smooth",
           "zeroheliumkit.fem.fieldreader")
    assert FA is zeroheliumkit.analysis.FieldAnalyzer and FP is zeroheliumkit.freefem.FreeFemResultParser
    legacy("from zeroheliumkit.fem.heliumsurface import GMSHmaker2D as G2, HeliumSurfaceFreeFEM as H2",
           "zeroheliumkit.fem.heliumsurface")
    assert G2 is zeroheliumkit.mesh.GMSHmaker2D and H2 is zeroheliumkit.freefem.HeliumSurfaceFreeFEM
    from zeroheliumkit.fem.freefemer import EDPpreparer, ResultGatherer, run_edp, headerFrame, axis_ordering
    from zeroheliumkit.fem import CouplingConstants

    legacy("from zeroheliumkit.helpers.constants import rho", "zeroheliumkit.helpers")
    assert rho == zeroheliumkit.physics.constants.rho
    print("ok")
    """)


def test_old_names_of_renamed_classes_warn():
    run_fresh(CHECK + """
    import zeroheliumkit
    from zeroheliumkit.mesh import PMCSettings

    legacy("from zeroheliumkit.mesh import PMCSetting", "PMCSetting")
    assert PMCSetting is PMCSettings
    legacy("x = zeroheliumkit.PMCSetting", "PMCSetting")
    assert x is PMCSettings
    legacy("from zeroheliumkit.fem.gmsher import PMCSetting as y", "PMCSetting")
    assert y is PMCSettings
    legacy("from zeroheliumkit.fem import PMCSetting as z", "zeroheliumkit.fem.PMCSetting")
    assert z is PMCSettings
    print("ok")
    """)


def test_new_paths_do_not_warn():
    proc = subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c",
         "import zeroheliumkit, zeroheliumkit.mesh, zeroheliumkit.freefem, zeroheliumkit.palace, "
         "zeroheliumkit.physics; from zeroheliumkit import *; zeroheliumkit.GMSHmaker"],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]


def make_structure():
    import zeroheliumkit as zhk
    from zeroheliumkit.design.plotting import ColorHandler
    s = zhk.Structure()
    s.add(zhk.Layer("gnd", zhk.Square(10)))
    s.anchors.add([zhk.Anchor((0, 0), 0, "a"), zhk.Anchor((5, 0), 90, "b")])
    s.colors = ColorHandler({"gnd": "#6699cc"})
    zhkdict = s.as_dict()
    zhkdict["colors"] = s.colors
    return zhkdict


def test_pickle_saved_before_restructure_loads(tmp_path):
    # Protocol 2 writes class paths as plain text, so the module path can be swapped for the
    # pre-0.6.2 one. Newer protocols store the same path and are resolved the same way on load.
    data = pickle.dumps(make_structure(), protocol=2)
    assert b"zeroheliumkit.design." in data
    old = data.replace(b"zeroheliumkit.design.", b"zeroheliumkit.src.")
    assert b"zeroheliumkit.design." not in old
    path = tmp_path / "old_design.pickle"
    path.write_bytes(old)

    out = run_fresh(f"""
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from zeroheliumkit.design.importing import Reader_Pickle
        layers = Reader_Pickle({str(path)!r}).geometries
    assert any("zeroheliumkit.src" in str(w.message) for w in caught)

    from zeroheliumkit.design.anchors import MultiAnchor
    from zeroheliumkit.design.plotting import ColorHandler
    assert type(layers["colors"]) is ColorHandler, type(layers["colors"])
    assert any(type(v) is MultiAnchor for v in layers.values()), {{k: type(v) for k, v in layers.items()}}
    assert layers["gnd"].area == 100
    print("ok")
    """)
    assert out.strip() == "ok"


def test_renamed_kwargs():
    @renamed_kwargs(old="new")
    def f(new=None):
        return new

    with pytest.warns(FutureWarning, match="old=.*renamed.*new="):
        assert f(old=1) == 1
    assert f(new=2) == 2
    with pytest.raises(TypeError, match="both"):
        f(old=1, new=2)


def test_gmshmaker2d_accepts_old_electrode_keyword():
    assert "electrode_config" in inspect.signature(GMSHmaker2D.__init__).parameters
    assert GMSHmaker2D.__init__.__wrapped__  # renamed_kwargs maps electode_config= to it


def test_module_mapping():
    assert new_module_name("zeroheliumkit.src") == "zeroheliumkit.design"
    assert new_module_name("zeroheliumkit.src.anchors") == "zeroheliumkit.design.anchors"
    assert new_module_name("zeroheliumkit.fem.gmsher") == "zeroheliumkit.mesh.builder"
    assert new_module_name("zeroheliumkit.helpers.resonator_calc") == "zeroheliumkit.physics.resonator_calc"
    assert new_module_name("zeroheliumkit.design.core") is None
