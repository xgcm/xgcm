import re
from collections import OrderedDict

# import cf_xarray

_SGRID_DIM_ENTRY_RE = re.compile(
    r"""
    (?P<cell_dim>[^\s():]+)
    \s*:\s*
    (?P<node_dim>[^\s():]+)
    (?:\s*\(\s*padding\s*:\s*(?P<padding>[^\s():]+)\s*\))?
    """,
    re.VERBOSE,
)


def _parse_sgrid_dim_mapping(
    dim_str: str, attr_name: str
) -> list[tuple[str, str, str]]:
    """Parse an SGRID dimension mapping attribute into (cell_dim, node_dim, padding) tuples.

    Supports SGRID 0.3 syntax ``cell_dim: node_dim (padding: type)`` with optional
    whitespace around colons and parentheses, as well as omitted ``(padding: ...)``
    clauses (which default to ``"none"`` per the SGRID conventions).
    """
    text = dim_str.strip()
    if not text:
        raise ValueError(f"Empty SGRID '{attr_name}' attribute.")

    entries: list[tuple[str, str, str]] = []
    pos = 0
    while pos < len(text):
        match = _SGRID_DIM_ENTRY_RE.match(text, pos)
        if match is None:
            raise ValueError(
                f"Could not parse SGRID '{attr_name}' attribute: {dim_str!r}."
            )
        entries.append(
            (
                match.group("cell_dim"),
                match.group("node_dim"),
                match.group("padding") or "none",
            )
        )
        pos = match.end()
        if pos < len(text):
            if not text[pos].isspace():
                raise ValueError(
                    f"Could not parse SGRID '{attr_name}' attribute: {dim_str!r}."
                )
            while pos < len(text) and text[pos].isspace():
                pos += 1

    return entries


def assert_valid_sgrid(ds):
    """Verify that the dataset meets SGRID conventions
    We know this if the dataset has 'SGRID' listed in its conventions

    Parameters
    ----------
    ds : xarray.dataset

    Returns
    ----------
    True/False : boolean
    """

    conventions_attr = next(
        (x for x in ["Conventions", "conventions"] if x in ds.attrs), False
    )
    if conventions_attr:
        if any(x in ds.attrs[conventions_attr] for x in ["SGRID", "sgrid", "Sgrid"]):
            return True

    return False


def get_sgrid_grid(ds):
    """Extract the name of the variable containing the SGRID grid data.
    This can be done by checking cf_role attribute for 'grid_topology'

    Parameters
    ----------
    ds : xarray.dataset

    Returns
    ----------
    var_name : str
        The name of the grid variable
    """

    for var_name in ds.variables:
        if ds[var_name].attrs.get("cf_role") == "grid_topology":
            return var_name
    raise ValueError("Could not find identify SGRID grid in input dataset.")

    # TODO replace the 4 lines above with this (and import cf_xarray) once
    #   upstream changes reach the general release.
    # return ds.cf["grid_topology"]


def get_all_axes(ds):
    """Works out how many axes there are and what the names of them are.
    Names are added to a set.

    Parameters
    ----------
    ds : xarray.dataset

    Returns
    ----------
    axes : set
        set of strings containing the names of the spatial axes in the dataset

    """
    axes = set()

    sgrid_grid_name = get_sgrid_grid(ds)
    ndims = ds[sgrid_grid_name].attrs["topology_dimension"]
    if ndims == 1:
        axes.update(["X"])
    elif ndims == 2:
        axes.update(["X", "Y"])
        # Check for a vertical dimension
        if "vertical_dimensions" in ds[sgrid_grid_name].attrs:
            axes.update(["Z"])
    elif ndims == 3:
        axes.update(["X", "Y", "Z"])
    else:
        raise ValueError(
            f"SGRID expected dataset with 1-3 spatial dimensions but "
            f"got {ndims} in variable '{sgrid_grid_name}'."
        )
    return axes


def get_axis_positions_and_coords(ds, axis_name):
    """SGRID version of related function in `comodo.py`.
    Returns an ordered dictionary of position->coordinate dimension entries
    associated with a given axis, which is then stored in the `Axis.coords`
    instance variable.
    Populate with keywords 'center', 'inner', 'outer', 'left', 'right'
    corresponding to the name of the dimensions on this axis.
    For SGRID this can be done based on whether it is node or face and looking
    at the padding attribute.

    1) Node dimensions are guaranteed by basic SGRID so extract these first
    2) Face or Volume dimensions are guaranteed and are associated with the cell
       coordinates (center)
        a) Check grid dimension and extract face/vol appropriately
        b) Syntax match face/vol dimensions to node dimension
        c) Record Shift and assign to nodes as appropriate
    3) Facei and edgei are optional and depend on 2D vs 3D.
       They add no additional information about dimensions so ignored for now.

    SGRID cell padding types can be converted to xgcm node positions as follows:
      - padding low  refers to 'right'
      - padding high refers to 'left'
      - padding both refers to 'inner'
      - padding none refers to 'outer'

    Parameters
    ----------
    ds : xarray.dataset

    Returns
    ----------
    axis_name : str
        The name of the axis to find (e.g. 'X')

    References
    ----------
    https://sgrid.github.io/sgrid/
    """

    # Dictionary mapping SGRID padding types to xgcm node positions
    pad2pos = {
        "high": "left",
        "low": "right",
        "both": "inner",
        "none": "outer",
    }

    # Extract the name of the SGRID grid variable and number of dimensions
    sgrid_grid_name = get_sgrid_grid(ds)
    sgrid_grid_dim = ds[sgrid_grid_name].attrs["topology_dimension"]

    # Generate an empty dictionary to store coordinates associated with the axis
    axis_coords = OrderedDict()

    # Select the index to use corresponding to X, Y, or Z axis
    if axis_name == "X":
        i_select = 0
    elif axis_name == "Y":
        i_select = 1
    elif axis_name == "Z":
        i_select = 2
    else:
        raise ValueError(
            f"Axis name '{axis_name}' not recognised as one of the default SGRID values 'X', 'Y', 'Z'."
        )

    # Due to the way vertical coordinates are represented with a 2D dataset
    # using SGRID catch this case and handle before general cases:
    if axis_name == "Z" and "vertical_dimensions" in ds[sgrid_grid_name].attrs:
        vert_dim = ds[sgrid_grid_name].attrs["vertical_dimensions"]
        vert_entries = _parse_sgrid_dim_mapping(vert_dim, "vertical_dimensions")
        if len(vert_entries) != 1:
            raise IndexError(
                f"Found {len(vert_entries)} vertical_dimensions entries. Expecting 1."
            )
        cell_dim_name, node_dim_name, cell_pad = vert_entries[0]

    else:
        # Nodes
        if "node_dimensions" in ds[sgrid_grid_name].attrs:
            try:
                node_dim_name = (
                    ds[sgrid_grid_name].attrs["node_dimensions"].split()[i_select]
                )
            except IndexError:
                raise IndexError(
                    f"Not enough 'node_dimensions'. Expecting {i_select} got {len(ds[sgrid_grid_name].attrs['node_dimensions'].split())}."
                )

        else:
            raise ValueError(
                f"'node_dimensions' attribute not found in grid variable '{sgrid_grid_name}''."
            )

        # Edges/Faces/Volume
        if sgrid_grid_dim in [1, 2]:
            dim_attr = "face_dimensions"
        elif sgrid_grid_dim == 3:
            dim_attr = "volume_dimensions"
        else:
            raise ValueError(
                f"SGRID expected dataset with 1-3 spatial dimensions but "
                f"got {sgrid_grid_dim} in variable '{sgrid_grid_name}'."
            )

        cell_entries = _parse_sgrid_dim_mapping(
            ds[sgrid_grid_name].attrs[dim_attr], dim_attr
        )
        matches = [entry for entry in cell_entries if entry[1] == node_dim_name]
        if len(matches) != 1:
            raise IndexError(
                f"Found {len(matches)} {dim_attr} corresponding to node_dimension '{node_dim_name}'. Expecting 1."
            )

        cell_dim_name, _, cell_pad = matches[0]

        # Check for face/edge dimensions
        # This does not need doing as no additional information compared to that
        # in node, face, and volume dimensions
        # ['face1_dimensions', 'face2_dimensions', 'face3_dimensions']
        # ['edge1_dimensions', 'edge2_dimensions', 'edge3_dimensions']

    # Set the padding type for the nodes accordingly. Cell padding is center.
    axis_coords["center"] = cell_dim_name
    try:
        axis_pos = pad2pos[cell_pad]
        axis_coords[axis_pos] = node_dim_name
    except KeyError:
        raise KeyError(f"Unexpected padding type '{cell_pad}' in SGRID data.")

    return axis_coords
