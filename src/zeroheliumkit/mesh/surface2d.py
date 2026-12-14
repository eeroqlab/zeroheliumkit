"""
surface2d.py

2D gmsh mesh of the helium surface (GMSHmaker2D), used by freefem.heliumsurface.
"""

import gmsh
import sys
import numpy as np
from alive_progress import alive_it
from shapely import Polygon, MultiPolygon, get_coordinates
from pathlib import Path

from ..design import Structure, Entity
from .session import start_gmsh_session, end_gmsh_session, write_geo_unrolled
from .._legacy import renamed_kwargs


def flatten(l):
    return [item for sublist in l for item in sublist]


def removekey(d, key):
    r = dict(d)
    del r[key]
    return r


class GMSHmaker2D():
    @renamed_kwargs(electode_config="electrode_config")  # pre-0.7.0 spelling
    def __init__(self,
                 layout: Structure | Entity,
                 electrode_config: dict,
                 mesh_config: dict | list[dict],
                 filename: str,
                 savedir :str = ''):
        self.layout = layout
        self.electrode_config = electrode_config
        self.mesh_config = mesh_config
        self.filename = filename
        self.savedir = Path(savedir) / Path("geo")
        self.savedir.mkdir(parents=True, exist_ok=True)

        start_gmsh_session()
        gmsh.model.add("DFG 3D")

        surfaces = self.create_gmsh_surfaces()
        self.fragmentation(flatten(list(surfaces.values())))
        self.physsurfaces = self.create_physical_surfaces(surfaces)
        self.physlines = self.create_physical_lines_from_polygons(self.electrode_config)
        self.define_mesh(self.mesh_config)


    def create_gmsh_surface(self, polygon: Polygon, zcoord: float) -> int:
        """
        Creates a Gmsh surface based on the given polygon and z-coordinate.

        Args:
            polygon (Polygon): Shapely polygon defining the shape of the surface.
            zcoord (float): The z-coordinate of the surface.

        Returns:
            int: The ID of the created Gmsh surface.
        """
        coords = get_coordinates(polygon)

        # creating gmsh Points
        points = []
        xy = coords[:-1]
        for coord in xy[::-1]:
            p = gmsh.model.occ.addPoint(coord[0], coord[1], zcoord)
            points.append(p)

        # creating gmsh Lines
        lines = []
        for i in range(len(points)-1):
            l = gmsh.model.occ.addLine(points[i], points[i+1])
            lines.append(l)
        closing_line = gmsh.model.occ.addLine(points[-1], points[0])
        lines.append(closing_line)

        curvedLoop = gmsh.model.occ.addCurveLoop(lines)
        surface = gmsh.model.occ.addPlaneSurface([curvedLoop])

        return surface


    def create_gmsh_surfaces(self) -> list:
        """
        Creates Gmsh surfaces based on the polygons in the layout.

        Returns:
            list: A list of the IDs of the created Gmsh surfaces.
        """
        surfaces = {}
        layers = {self.layout.name: self.layout.polygons}
        for i, (k, v) in enumerate(layers.items()):
            if isinstance(v, MultiPolygon):
                surf_list = []
                for polygon in list(v.geoms):
                    gmsh_surface = self.create_gmsh_surface(polygon, 0)
                    surf_list.append(gmsh_surface)
                surfaces[k] = surf_list
            elif isinstance(v, Polygon):
                gmsh_surface = self.create_gmsh_surface(v, 0)
                surfaces[k] = [gmsh_surface]
        
        gmsh.model.occ.synchronize()
        
        return surfaces
    

    def fragmentation(self, surfaces: list) -> list:
        """ Gluing all surfaces together
            Handles correctly the shared surfaces between surfaces

        Args:
            surfaces (list): list of all surfaces

        Returns:
            list: list of reconfigured surfaces
        """
        item_base = [(2, surfaces[0])]
        item_rest = []
        for v in surfaces[1:]:
            item_rest.append((2, v))
        new_volumes = gmsh.model.occ.fragment(item_base, item_rest)
        
        gmsh.model.occ.synchronize()

        return new_volumes
    

    def create_physical_surfaces(self, surfaces: dict):
        """ Create physical surfaces from the surfaces

        Args:
            surfaces (dict): dictionary of surfaces
        """
        upd_dict = {}
        for group_id, (k, v) in enumerate(surfaces.items()):
            gmsh.model.addPhysicalGroup(2, v, group_id+1, name=k)
            upd_dict[k] = {"entities": v, "id": group_id+1}
        gmsh.model.occ.synchronize()

        return upd_dict
    

    def create_physical_lines_from_polygons(self, electrode_config: dict):
        """
        Create physical lines in the Gmsh model based on the electrode configuration.

        Args:
            electrode_config (dict): A dictionary containing the electrode configuration.
                The keys represent the names of the electrode groups, and the values
                contain information about the layer and polygons associated with each group.

        Example:
        >>> electrode_config = {
        ...     "ElectrodeGroup1": {
        ...         "layer": ("Layer1", [0, 1]),
        ...     },
        ...     "ElectrodeGroup2": {
        ...         "layer": ("Layer2", [2]),
        ...     },
        ... }
        >>> create_physical_lines(electrode_config)

        """
        electrode_config = removekey(electrode_config, "type")
        boundary_config = {}
        n0 = len(self.physsurfaces)
        for group_id, (k, v) in enumerate(electrode_config.items()):
            v["gmsh_id"] = []
            surfaces = self.physsurfaces[v["layer"][0]]['entities']
            assert self.layout.name == v["layer"][0], f"Layer name in electrode config {v['layer'][0]} does not match layout name {self.layout.name}"
            sh_multipolygon = self.layout.polygons
            if hasattr(sh_multipolygon, "geoms"):
                sh_polygons = list(sh_multipolygon.geoms)
            else:
                sh_polygons = [sh_multipolygon]
            sh_polygons = [sh_polygons[i] for i in v["layer"][1]]
            for surf in surfaces:
                for sh_poly in sh_polygons:
                    if self.gmsh_to_polygon_matches(surf, sh_poly):
                        _, down = gmsh.model.getAdjacencies(2, surf)  # 'down' contains all line tags the boundary of the surface is made of, 'up' is empty
                        v["gmsh_id"].extend(down)
            v["id"] = group_id + n0 + 1
            v["gmsh_id"] = [e for e in v["gmsh_id"] if e not in v["exclude"]]
            boundary_config[k] = {"group_id": v["id"], "entities": v["gmsh_id"], "value": v["value"]}
            gmsh.model.addPhysicalGroup(1, v["gmsh_id"], v["id"], name=k)

        self.electrode_config = electrode_config

        return boundary_config


    def create_physical_lines_from_lines(self, electrode_config: dict):
        # TODO: implement this function
        electrode_config = removekey(electrode_config, "type")
        n0 = len(self.physsurfaces)
        for group_id, (k, v) in enumerate(electrode_config.items()):
            v["gmsh_id"] = []

    def gmsh_to_polygon_matches(self, gmsh_surface: int, shapely_polygon: Polygon) -> bool:
        """
        Compares gmsh Volumes with extruded shapely Polygon

        Args:
            Volume (int): gmsh Volume
            polygon (Polygon): shapely Polygon
            gmsh_layer (str): gmsh layer name, which contains info about z-coordinates

        Returns:
            bool: True, if Volume equals to extruded Polygon within tolerance
        """
        tol = 1e-4
        com_gmsh = gmsh.model.occ.getCenterOfMass(2, gmsh_surface)
        com_shapely_2D = list(shapely_polygon.centroid.coords)
        com_shapely = (com_shapely_2D[0][0], com_shapely_2D[0][1], 0)

        return np.allclose(np.asarray(com_gmsh), np.asarray(com_shapely), atol=tol)
    

    def define_mesh(self, mesh_config: dict | list[dict]):
        """
        Define the mesh based on the given mesh configuration.

        Args:
            mesh_config (dict | list[dict]): The mesh configuration. It can be a single dictionary or a list of dictionaries.
                Each dictionary should contain the following keys:
                - "Thickness" (float): The thickness of the box.
                - "VIn" (float): The inner value of the box.
                - "VOut" (float): The outer value of the box.
                - "box" (list[float]): The coordinates of the box in the format [XMin, YMin, XMax, YMax].
        """

        if isinstance(mesh_config, dict):
            mesh_config = [mesh_config]
        boxes = []
        for cfg in mesh_config:
            box = gmsh.model.mesh.field.add("Box")
            gmsh.model.mesh.field.setNumber(box, "Thickness", cfg["Thickness"])
            gmsh.model.mesh.field.setNumber(box, "VIn", cfg["VIn"])
            gmsh.model.mesh.field.setNumber(box, "VOut", cfg["VOut"])
            gmsh.model.mesh.field.setNumber(box, "XMin", cfg["box"][0])
            gmsh.model.mesh.field.setNumber(box, "XMax", cfg["box"][2])
            gmsh.model.mesh.field.setNumber(box, "YMin", cfg["box"][1])
            gmsh.model.mesh.field.setNumber(box, "YMax", cfg["box"][3])
            gmsh.model.mesh.field.setNumber(box, "ZMin", 0)
            gmsh.model.mesh.field.setNumber(box, "ZMax", 0)
            boxes.append(box)

        minimum = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", boxes)
        gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
        gmsh.model.occ.synchronize()
    

    def create_geo(self):
        """
        Generates and writes the geometry definition to a file in GMSH format.
        """
        path = self.savedir / Path(self.filename)
        write_geo_unrolled(path.with_suffix(".geo_unrolled"))
    
    def create_mesh(self, dim=2, print_progress=True):
        """
        Generates a mesh using Gmsh and saves it to the specified directory.

        Args:
            dim (str, optional): The dimension of the mesh to generate ('2' or '3'). Defaults to '2'.

        Raises:
            KeyboardInterrupt: If the mesh generation is interrupted by the user.
        """
        if print_progress:
            bar = alive_it([0], title='Gmsh generation ', length=3, spinner='elements', force_tty=True)
        else:
            bar = [0]
        try:
            for item in bar:
                gmsh.model.mesh.generate(dim)
                gmsh.model.mesh.setOrder(1)
                gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
                gmsh.option.setNumber("Mesh.Binary", 0)
                path = self.savedir / Path(self.filename)
                gmsh.write(str(path.with_suffix(".msh")))
        except KeyboardInterrupt:
            print('interrupted by user')
        
    def open_gmsh(self):
        """
        Opens the Gmsh graphical user interface with customized color options for geometry points and text.
        """
        gmsh.option.setColor("Geometry.Points", 255, 165, 0)
        gmsh.option.setColor("General.Text", 255, 255, 255)
        gmsh.option.setColor("Mesh.Points", 255, 0, 0)

        r, g, b, a = gmsh.option.getColor("Geometry.Points")
        gmsh.option.setColor("Geometry.Surfaces", r, g, b, a)

        if "-nopopup" not in sys.argv:
            gmsh.fltk.initialize()
            while gmsh.fltk.isAvailable():
                gmsh.fltk.wait()

    def finalize(self):
        """
        Releases the GMSH models built by this object. gmsh itself stays initialized
        (see zeroheliumkit/mesh/session.py: MPI builds of gmsh cannot be re-initialized after finalize).
        This method should be called after all mesh generation and processing
        tasks are complete to properly clean up the GMSH environment.
        """
        end_gmsh_session()
    
    def disable_consoleOutput(self):
        """
        Disables console output in GMSH by setting the 'General.Terminal' option to 0.
        This method suppresses terminal messages from GMSH, which can be useful for 
        running scripts in environments where console output is not desired.
        """
        gmsh.option.setNumber("General.Terminal", 0)

    def export_physical(self):
        """
        Exports the current GMSH configuration to a YAML file.
        The configuration includes the save directory, mesh file name, extrusion settings,
        and mappings of physical surfaces and volumes to their group IDs.
        """
        gmsh_physical_config ={
            'physicalLines': [{"name": k,
                               "id": v.get('group_id'),
                               "value": v.get("value")
                               } for (k, v) in self.physlines.items()],
            "meshname": str(self.savedir / Path(self.filename).with_suffix(".msh")),
            "savedir": str(self.savedir.parent)
        }
        return gmsh_physical_config
