"""
results.py

Reading the results of a Palace run folder (written by solve_palace):

- ``load_table``: any CSV file Palace wrote to ``postpro/`` as a polars DataFrame, with the
  padding removed from column names (e.g. ``"f (GHz)"``, ``"|S[2][1]| (dB)"``).
- ``read_palace``: the run's scalar results, for tables of many runs (e.g. simflow).
"""

import csv
import re
from pathlib import Path

import yaml

INDEXED = re.compile(r"^(Q_ext|κ_ext|p_elec|p_mag)\[(\d+)\]")
SCALAR_NAMES = {"Q_ext": "Q_ext", "κ_ext": "kappa_ext", "p_elec": "p_elec", "p_mag": "p_mag"}


def _read_csv(path: Path) -> dict[str, list[float]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [[cell.strip() for cell in row] for row in csv.reader(f) if row]
    header, values = rows[0], rows[1:]
    return {name: [float(row[i]) for row in values] for i, name in enumerate(header)}


def _postpro(run_dir: str | Path) -> Path:
    folder = Path(run_dir) / "postpro"
    return folder if folder.is_dir() else Path(run_dir)


def load_table(run_dir: str | Path, name: str):
    """
    One of the CSV tables Palace wrote, e.g. ``"port-S"``, ``"eig"``, ``"domain-E"``,
    ``"port-V"``, ``"probe-E"``.

    Args:
        run_dir (str | Path): The run folder (or its ``postpro`` folder).
        name (str): The table's file name, with or without ``.csv``.

    Returns:
        polars.DataFrame: One column per CSV column, names without padding.
    """
    import polars as pl

    folder = _postpro(run_dir)
    path = folder / (name if name.endswith(".csv") else f"{name}.csv")
    if not path.is_file():
        available = sorted(p.stem for p in folder.glob("*.csv"))
        raise FileNotFoundError(f"no table '{name}' in {folder} (tables: {', '.join(available)})")
    return pl.DataFrame(_read_csv(path))


def read_palace(run_dir: str | Path) -> dict:
    """
    The scalar results of a finished Palace run folder.

    Eigenmode runs give, for the first ``Solver.Eigenmode.N`` modes ``m`` (frequencies in GHz):

    - ``n_modes``; ``f_<m>`` (real part of the frequency) and ``Q_<m>``
    - with lumped ports: ``Q_ext_<port>_<m>`` and ``kappa_ext_<port>_<m>`` (GHz), by port Index
    - with ``Domains.Postprocessing.Energy``: ``p_elec_<label>_<m>`` and ``p_mag_<label>_<m>``,
      the electric and magnetic energy participation, where ``<label>`` is the group name if
      the Energy entry has a single name in ``Attributes``, else its Index

    Driven runs give ``n_freq``, ``f_min`` and ``f_max`` (GHz); the S-parameters and other
    tables are read with ``load_table`` (e.g. ``load_table(run, "port-S")``). Other problem
    types give no scalars yet.
    """
    metadata_file = Path(run_dir) / "metadata.yaml"
    if not metadata_file.is_file():
        raise FileNotFoundError(f"no finished Palace run in {run_dir} (metadata.yaml is missing)")
    metadata = yaml.safe_load(metadata_file.read_text())
    folder = _postpro(run_dir)
    kind = metadata["problem"]

    if kind == "Eigenmode":
        eig = _read_csv(folder / "eig.csv")
        n = min(len(eig["m"]), metadata.get("n_modes") or len(eig["m"]))
        scalars = {"n_modes": n}
        for i in range(n):
            m = int(eig["m"][i])
            scalars[f"f_{m}"] = eig["Re{f} (GHz)"][i]
            scalars[f"Q_{m}"] = eig["Q"][i]
        labels = {int(k): v for k, v in (metadata.get("energy_labels") or {}).items()}
        for table in ("port-Q", "domain-E"):
            path = folder / f"{table}.csv"
            if not path.is_file():
                continue
            data = _read_csv(path)
            for column, values in data.items():
                match = INDEXED.match(column)
                if not match:
                    continue
                name, index = SCALAR_NAMES[match[1]], int(match[2])
                label = labels.get(index, index) if table == "domain-E" else index
                for i in range(n):
                    scalars[f"{name}_{label}_{int(data['m'][i])}"] = values[i]
        return scalars

    if kind == "Driven":
        table = next(t for t in ("port-S", "domain-E") if (folder / f"{t}.csv").is_file())
        freq = _read_csv(folder / f"{table}.csv")["f (GHz)"]
        return {"n_freq": len(freq), "f_min": min(freq), "f_max": max(freq)}

    return {}
