# import simPEG Functionality

import numpy as np

# discretize functionality
from discretize import TensorMesh
from discretize.utils import mkvc
from numpy.typing import NDArray
from simpeg.potential_fields import gravity


def make_survey(
    x_min: float,
    x_max: float,
    x_step: float,
    y_min: float,
    y_max: float,
    y_step: float,
    height_m: float,
) -> gravity.survey.Survey:
    """
    Generates a synthetic gravity survey based on the given locations.

    Args:
        x_min (float): Minimum x-coordinate of the survey.
        x_max (float): Maximum x-coordinate of the survey.
        x_step (float): Step size in the x-direction.
        y_min (float): Minimum y-coordinate of the survey.
        y_max (float): Maximum y-coordinate of the survey.
        y_step (float): Step size in the y-direction.
        height_m (float): Height of the survey above the ground (m).

    Returns:
        gravity.survey.Survey: The synthetic gravity survey.
    """
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("x_max and y_max must be greater than x_min and y_min.")

    if x_step <= 0 or y_step <= 0 or height_m <= 0:
        raise ValueError("x_step and y_step and height_m must be positive.")

    n_x = round((x_max - x_min) / x_step) + 1
    n_y = round((y_max - y_min) / y_step) + 1
    x_loc = np.linspace(x_min, x_max, n_x)
    y_loc = np.linspace(y_min, y_max, n_y)
    x_loc, y_loc = np.meshgrid(x_loc, y_loc)
    x_loc, y_loc = mkvc(x_loc.T), mkvc(y_loc.T)
    z = np.full(x_loc.shape, 0 + height_m)

    receiver_locations = gravity.receivers.Point(
        np.c_[x_loc, y_loc, z], components="gz"
    )
    reciever_locations_list = [receiver_locations]

    source_field = gravity.sources.SourceField(receiver_list=reciever_locations_list)

    return gravity.survey.Survey(source_field)


def generate_tensor_mesh() -> TensorMesh:
    """
    Generate the 25 m forward mesh, with its top at flat ground (z = 0 m).

    Returns:
        TensorMesh: The tensor mesh.
    """
    dh = 25.0

    # core dimensions - 800 x 800, 400 m deep
    # padding: 8 cells on each side and below, growing by 1.3x
    hx = [(dh, 8, -1.3), (dh, 32), (dh, 8, 1.3)]
    hy = [(dh, 8, -1.3), (dh, 32), (dh, 8, 1.3)]
    hz = [(dh, 8, -1.3), (dh, 16)]

    # "CCN" centres x and y on 0 and puts the top of the mesh at z = 0
    mesh = TensorMesh([hx, hy, hz], "CCN")

    return mesh


def get_active_cells(mesh: TensorMesh) -> NDArray[np.bool_]:
    """
    Mark the cells below ground, for flat ground at the top of the mesh.

    Args:
        mesh: The tensor mesh.

    Returns:
        NDArray[np.bool_]: True for every cell, because no cell is air.
    """
    return np.ones(mesh.n_cells, dtype=bool)


def _validate_body(
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    density_gcc: float,
    edge_width_m: float = 0.0,
) -> None:
    """Raise ValueError if body size, density, or depth are invalid"""
    if min(size_xyz) <= 0:
        raise ValueError("size_xyz values must be positive.")

    if not 0 < density_gcc <= 1.0:
        raise ValueError("density_gcc must be above 0 and at most 1.0 g/cc.")

    if center_xyz[2] + (size_xyz[2] + edge_width_m) / 2 > 0:
        raise ValueError("Body must lie completely below z = 0 m.")


def _validate_mass(
    mesh: TensorMesh,
    active_cells: NDArray[np.bool_],
    model: NDArray[np.float64],
    size_xyz: tuple[float, float, float],
    density_gcc: float,
) -> None:
    """Raise ValueError if the mesh cells do not reproduce the body's total mass."""
    mass = (model * mesh.cell_volumes[active_cells]).sum()
    if not np.isclose(mass, density_gcc * np.prod(size_xyz)):
        raise ValueError("Body must line up with cell edges inside the mesh core.")


def create_block_model(
    mesh: TensorMesh,
    active_cells: NDArray[np.bool_],
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    density_gcc: float,
) -> NDArray[np.float64]:
    """
    Generate a density model of one sharp-edged block in a zero background.

    Args:
        mesh: The tensor mesh.
        active_cells: A boolean array of active cells.
        center_xyz: The centre of the block (x, y, z) in m. Z is positive upward,
            so a buried block has negative z.
        size_xyz: The full width of the block (x, y, z) in m.
        density_gcc: The density contrast of the block in g/cc.

    Returns:
        NDArray[np.float64]: The density of each active cell in g/cc.
    """
    _validate_body(center_xyz, size_xyz, density_gcc)

    distance = np.abs(mesh.cell_centers[active_cells] - np.array(center_xyz))

    ind_block = np.all(distance < np.array(size_xyz) / 2, axis=1)

    if not ind_block.any():
        raise ValueError("Block must be inside the mesh.")

    model = np.zeros(int(active_cells.sum()))
    model[ind_block] = density_gcc

    _validate_mass(mesh, active_cells, model, size_xyz, density_gcc)

    return model


def create_gradual_model(
    mesh: TensorMesh,
    active_cells: NDArray[np.bool_],
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    density_gcc: float,
    edge_width_m: float,
) -> NDArray[np.float64]:
    """
    Generate a density model of one block whose density fades out at its edges.

    Across each face, density falls linearly from density_gcc to zero over
    edge_width_m, and is half of density_gcc at the face itself. The body therefore
    has the same total mass as a sharp block of the same size and density.

    Args:
        mesh: The tensor mesh.
        active_cells: A boolean array of active cells.
        center_xyz: The centre of the body (x, y, z) in m. Z is positive upward,
            so a buried body has negative z.
        size_xyz: The width of the body between half-density faces (x, y, z) in m.
        density_gcc: The density contrast at the middle of the body in g/cc.
        edge_width_m: The distance over which density fades to zero in m, centred
            on each face.

    Returns:
        NDArray[np.float64]: The density of each active cell in g/cc.
    """
    if not 0 < edge_width_m <= min(size_xyz):
        raise ValueError("edge_width_m must be above 0 and at most the smallest size.")

    _validate_body(center_xyz, size_xyz, density_gcc, edge_width_m)

    distance = np.abs(mesh.cell_centers[active_cells] - np.array(center_xyz))

    taper = np.clip(0.5 + (np.array(size_xyz) / 2 - distance) / edge_width_m, 0.0, 1.0)

    model = density_gcc * np.prod(taper, axis=1)

    _validate_mass(mesh, active_cells, model, size_xyz, density_gcc)

    return model
