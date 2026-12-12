import importlib
import subprocess
import sys
import textwrap

import zeroheliumkit


def test_every_lazy_name_resolves_to_its_subpackage():
    for name, subpackage in zeroheliumkit._LAZY.items():
        module = importlib.import_module(subpackage, "zeroheliumkit")
        assert name in module.__all__
        assert getattr(zeroheliumkit, name) is getattr(module, name)


def test_version_comes_from_package_metadata():
    from importlib.metadata import version
    assert zeroheliumkit.__version__ == version("zeroheliumkit")


CORE_ONLY = textwrap.dedent("""
    import sys
    BLOCKED = {"gmsh", "polars", "psutil", "ipywidgets", "IPython", "yaml", "alive_progress"}

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    sys.meta_path.insert(0, Blocker())

    import zeroheliumkit as zhk
    s = zhk.Structure()
    s.add(zhk.Layer("a", zhk.Square(2)))
    assert s.a.polygons.area == 4
    assert not any(m.startswith(("zeroheliumkit.mesh", "zeroheliumkit.freefem")) for m in sys.modules)
    assert not hasattr(zhk, "not_a_name")

    try:
        zhk.GMSHmaker
    except ModuleNotFoundError as e:
        assert "pip install 'zeroheliumkit[mesh]'" in str(e), e
    else:
        raise AssertionError("GMSHmaker imported without gmsh")

    from zeroheliumkit.analysis import FieldAnalyzer  # needs only core dependencies
    assert zhk.tool_versions("gmsh")["gmsh"] is None
    print("ok")
""")


def test_core_install_works_without_extras():
    # in a subprocess, so blocking the optional packages does not affect other tests
    proc = subprocess.run([sys.executable, "-c", CORE_ONLY], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "ok"


def test_freefem_does_not_need_gmsh():
    code = CORE_ONLY.split("import zeroheliumkit as zhk")[0].replace(
        'BLOCKED = {"gmsh", "polars", "psutil", "ipywidgets", "IPython", "yaml", "alive_progress"}',
        'BLOCKED = {"gmsh", "alive_progress"}')
    code += "from zeroheliumkit.freefem import FreeFEM, HeliumSurfaceFreeFEM\nprint('ok')\n"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "ok"
