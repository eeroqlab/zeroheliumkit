"""
Runs the code blocks of docs/docs.md, in order, in one namespace and a scratch folder.

Fence info strings:
    python             run
    python freefem     run if FreeFem++ is found (later blocks must not depend on it)
    <lang> file=NAME   written to NAME in the scratch folder (e.g. a builder module), not run
Other blocks (text, bash, yaml without file=) are not run.
"""
import re
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs" / "docs.md"
FENCE = re.compile(r"^```([^\n`]*)\n(.*?)^```\s*$", re.S | re.M)


def blocks():
    text = DOCS.read_text()
    for m in FENCE.finditer(text):
        info = m.group(1).split()
        line = text[:m.start()].count("\n") + 1
        yield line, info, m.group(2)


def test_docs_blocks_parse():
    names = [info for _, info, _ in blocks()]
    assert any(info[:1] == ["python"] for info in names)
    for line, info, code in blocks():
        if info[:1] == ["python"] and not any(i.startswith("file=") for i in info):
            compile(code, f"docs.md:{line}", "exec")


def test_docs_code_runs(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from zeroheliumkit.freefem.runner import detect_freefem

    have_freefem = detect_freefem() is not None
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    namespace = {"__name__": "docs"}
    ran = skipped = 0
    for line, info, code in blocks():
        files = [i.removeprefix("file=") for i in info if i.startswith("file=")]
        if files:
            (tmp_path / files[0]).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / files[0]).write_text(code)
            sys.modules.pop(Path(files[0]).stem, None)
            continue
        if info[:1] != ["python"]:
            continue
        if "freefem" in info[1:] and not have_freefem:
            skipped += 1
            continue
        try:
            exec(compile(code, f"docs.md:{line}", "exec"), namespace)
        except Exception as e:
            raise AssertionError(f"docs.md block at line {line} failed: {type(e).__name__}: {e}") from e
        finally:
            plt.close("all")
        ran += 1
    assert ran > 0
    if skipped:
        pytest.skip(f"{skipped} FreeFem++ blocks not run (FreeFem++ not found); {ran} ran")
