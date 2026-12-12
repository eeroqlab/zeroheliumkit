[![DOI](https://zenodo.org/badge/659459084.svg)](https://doi.org/10.5281/zenodo.19985197)

# ZeroHeliumKit

<p align="center">
<img src="docs/source/_static/zhk.png" alt="zhk_logo" width="350"/>
</p>


ZeroHeliumKit is a Python module for planar geometry creation and manipulations designed for building microfabricated chips, and integrated electric field calculations. ZeroHeliumKit allows to create complex structure designs from simple geometries and assemble them in an intuitive Lego-style level. Geometry creation and assembly part is based on [Shapely](https://github.com/shapely/shapely) python package, which provides fast boolean operations on geometrical objects. ZeroHeliumKit enables simple integration with [Gmsh](https://gmsh.info) (mesh generation toolkit) and [FreeFEM++](https://freefem.org) (finite element solver for partial differential equations) to perform electric field calculations on designed geometrical structures.


## Documentation

The complete documentation (with examples) is available [here](https://zeroheliumkit.readthedocs.io/en/latest/).


## Installing

After cloning the repository, `cd` into it and install `zeroheliumkit` with the features you need:
```shell
pip install -e .                 # geometry design, plotting, GDS/DXF/SVG import-export
pip install -e ".[mesh]"         # + gmsh meshing (GMSHmaker)
pip install -e ".[freefem]"      # + FreeFEM script generation, runs and result parsing
pip install -e ".[all]"          # everything, incl. interactive notebook plotting
pip install -e ".[dev]"          # everything + pytest, for development
```
All dependencies are declared in `pyproject.toml`. For FEM simulations, also install the latest FreeFEM++ software, which can be found [here](https://github.com/FreeFem/FreeFem-sources/releases).

Run the tests with `python -m pytest`.

## Usage

The easiest way to learn is through [examples](docs/source/notebooks/)

Creating anchors and routes [basics](docs/source/notebooks/basics.ipynb):
<p align="center">
<img src="docs/source/_static/anchors_routes.png" alt="zhk_logo" width="500"/>
</p>

Creating mesh and Caculating electrostatic potential distribution [fem](docs/source/notebooks/gmsh+fem.ipynb):
<p align="center">
<img src="docs/source/_static/fig1.png" alt="zhk_logo" width="500"/>
</p>

## Adaptive meshing 
To use the latest features in gmsh, aka `Mesh.AutomaticMeshSizeField`, you have to uninstall your default gmsh and compile it from source using external `p4est` library. See instructions [gmsh_build](docs/gmsh_build.md)
