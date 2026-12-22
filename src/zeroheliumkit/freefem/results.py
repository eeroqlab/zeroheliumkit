"""
results.py

Gathering the raw outputs of a FreeFEM run into results/*.parquet and metadata.yaml
(ResultGatherer), and loading them back (FreeFemResultParser).
"""

import os
import yaml
import polars as pl
import numpy as np

from pathlib import Path
from tabulate import tabulate

from ..analysis.fields import CouplingConstants


def get_dict_by_name(items: list[dict], name: str) -> dict | None:
    """
    Return the first dictionary from the list where dict['name'] == name.
    If not found, return None.
    """
    return next((item for item in items if item.get("name") == name), None)


class ResultGatherer():

    def __init__(
            self,
            savedir: str | Path,
            result_files: dict,
            extract_opt: list[dict],
            remove_files: bool=False,
            record: dict=None
            ):
        self.savedir = savedir
        self.result_files = result_files   
        self.extract_opt = extract_opt             
        self.record = record or {}  # added to metadata.yaml as is, e.g. versions
        self.gather_results(remove_files)


    def __make_header(self, result_name: str) -> dict:
        opt = get_dict_by_name(self.extract_opt, result_name)
        data = {}
        data['Quantity'] = opt['quantity']
        data['Plane'] = opt['plane']
        data['X Min'] = opt['coordinate1'][0]
        data['X Max'] = opt['coordinate1'][1]
        data['X Num'] = opt['coordinate1'][2]
        data['Y Min'] = opt['coordinate2'][0]
        data['Y Max'] = opt['coordinate2'][1]
        data['Y Num'] = opt['coordinate2'][2]
        data['Slices'] = len(opt['coordinate3'])
        data['Slice Values'] = opt['coordinate3']
        data['Curved Surface'] = bool(opt['curvature_config'])
        data['Schema'] = str((len(opt['coordinate3']), opt['coordinate2'][2], opt['coordinate1'][2]))
        return data


    def __create_polarsdf(
            self,
            filename: str,
            result_files: list,
            remove: bool=False
        ):
        dataframe = pl.DataFrame({})
        for elname, fname in result_files:
            data = pl.read_csv(source=fname,
                               has_header=False,
                               new_columns=[elname],
                               schema_overrides={elname: pl.Float64})

            dataframe = pl.concat([dataframe, data], how="horizontal")
            if remove:
                os.remove(fname)
        path = self.savedir / Path(filename)
        dataframe.write_parquet(path.with_suffix(".parquet"), compression="zstd")


    def gather_results(self, remove: bool=False):
        """
        Gathers results for all electrodes into one polars DataFrame for each extract config. Redirected to .parquet files for easy parsing.

        Args:
            remove (bool): Whether or not to remove the .npy files in the user's file system. Defaults to True.
        """
        yaml_data = {}

        for result_name, files in self.result_files.items():
            if result_name != "cm":
                self.__create_polarsdf(result_name, files, remove)
                yaml_data[result_name] = self.__make_header(result_name)

        yaml_data['Capacitance Matrix'] = self.gather_cm_results(remove)
        yaml_data['Control Electrodes'] = [ename for ename, _ in self.result_files["cm"]]
        yaml_data |= self.record

        with open(self.savedir.parent / "metadata.yaml", 'w') as f:
            yaml.dump(yaml_data, f, sort_keys=False, default_flow_style=False)
    

    def gather_cm_results(self, remove: bool=True) -> list:
        """
        Gathers the capacitance matrix results from the saved text files into a 2D list.
        
        Returns:
            capacitance_matrix (list): 2D list containing the capacitance matrix values.
        """

        capacitance_matrix = []

        for ename, file in self.result_files["cm"]:
            row = np.loadtxt(file)
            row = row.reshape(len(self.result_files["cm"])).tolist()
            capacitance_matrix.append(row)
            if remove:
                os.remove(file)

        return capacitance_matrix


class FreeFemResultParser():
    """
    Parses and loads results from FreeFem simulations using metadata and data files.

    Args:
        metadata_file (str | Path): The run folder, or the ``metadata.yaml`` in it.
        show (bool): Print a table of the extracted results. Defaults to True.
    """

    __slots__ = ['metadata', 'data', 'folder']

    def __init__(self, metadata_file: str | Path, show: bool=True):
        metadata_file = Path(metadata_file)
        if metadata_file.is_dir():
            metadata_file = metadata_file / "metadata.yaml"
        self.folder = metadata_file.parent
        with open(metadata_file, 'r') as file:
            self.metadata = yaml.load(file, Loader=yaml.FullLoader)
        if show:
            self.print_table()
            print("Control Electrodes: " + str(self.metadata["Control Electrodes"]))


    def print_table(self):
        """
        Prints a formatted table of selected metadata attributes using the tabulate library.
        """

        exclude_list = ["Capacitance Matrix", "Control Electrodes", "Config File", "Versions"]
        meta = {k: v for k, v in self.metadata.items() if k not in exclude_list}
        col_names = list(meta.keys())
        row_names = meta[col_names[0]].keys()
        table = []
        for rname in row_names:
            row = [rname]
            for _, v in meta.items():
                row.append(v[rname])
            table.append(row)
        print(tabulate(table, headers=col_names))


    def load_data(self, savedir: str, fname: str = None):
        """
        Loads electrode field data from a Parquet file and organizes it into a structured dictionary.

        Args:
            savedir (str): Directory path where the Parquet file is stored. With one argument,
                the result name, read from the run folder's ``results/``: ``load_data("phi")``.
            fname (str): Base filename (without extension) of the Parquet file to load.
        """
        if fname is None:
            savedir, fname = self.folder / "results", savedir
        fullpath = Path(savedir) / Path(fname + ".parquet")
        df = pl.read_parquet(str(fullpath))

        self.data = {}

        for electrode in df.columns:
            self.data[electrode] = {}
            electrode_res = df[electrode].to_numpy()

            schema = self.metadata[fname]["Schema"]
            num_strings = schema[1:-1].split(", ")
            shape = tuple(int(num) for num in num_strings)

            array = np.reshape(electrode_res, shape)
            for i, slice in enumerate(array):
                slice_value = self.metadata[fname]["Slice Values"][i]
                self.data[electrode][slice_value] = slice

        self.data['xlist'] = np.linspace(self.metadata[fname]["X Min"], self.metadata[fname]["X Max"], self.metadata[fname]["X Num"], endpoint=True)
        self.data['ylist'] = np.linspace(self.metadata[fname]["Y Min"], self.metadata[fname]["Y Max"], self.metadata[fname]["Y Num"], endpoint=True)


    def get_coupling_constants(self, slice_value: float, round_with_decimals: int=6) -> CouplingConstants:
        """ Returns the coupling constants at a specific slice value and rounds the data to the specified number of decimal places."""
        cc = CouplingConstants(
            x=self.data['xlist'],
            y=self.data['ylist'],
            data={k: np.round(v[slice_value], decimals=round_with_decimals) for k, v in self.data.items() if k not in ['xlist', 'ylist']}
        )
        return cc


    def get_capacitance_matrix(self):
        """ Returns the capacitance matrix from the metadata. Rows and columns order follows electrodes order in metadata. Units are multiples of 8.854 aF (eps0 * um= 8.8..x 10^-18 F) """
        return self.metadata["Capacitance Matrix"]
