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


def generate_tensor_mesh() -> tuple[TensorMesh, NDArray[np.bool_]]:
    """
    Generate the 25 m forward mesh and its active cells, for flat ground at z = 0 m.

    Returns:
        tuple: The tensor mesh, and a boolean array marking its active cells.
    """
    dh = 25.0

    # core dimensions - 800 x 800, 400 m deep
    # padding: 8 cells on each side and below, growing by 1.3x
    hx = [(dh, 8, -1.3), (dh, 32), (dh, 8, 1.3)]
    hy = [(dh, 8, -1.3), (dh, 32), (dh, 8, 1.3)]
    hz = [(dh, 8, -1.3), (dh, 16)]

    # "CCN" centres x and y on 0 and puts the top of the mesh at z = 0
    mesh = TensorMesh([hx, hy, hz], "CCN")

    # The ground is flat at the top of the mesh, so no cell is air
    active_cells = np.ones(mesh.n_cells, dtype=bool)

    return mesh, active_cells
