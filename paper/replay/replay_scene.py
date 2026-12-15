"""One episode as compact JSON for the demo's animated top-down replay: walls, furniture, occupancy grid, robot and
pedestrian tracks at 10 Hz, the robot's shape, the goal circle as the videos drew it.
"""
import base64

import numpy as np

from socnav.inputs.maps import grid_array

FPS = 10
GRID_CELL = 0.1   # m; the occupancy image is downsampled to this


def _t(s):
    return float(s["timestamp"])


def scene(d: dict, robot_radius: float | None = None) -> dict:
    """robot_radius (m): the setup's map.robot_radius, for scenes that record no robot shape (as the model uses)."""
    seq = d["sequence"]
    t = np.array([_t(s) for s in seq]) - _t(seq[0])
    T = np.arange(0, t[-1] + 1e-9, 1 / FPS)
    k = np.searchsorted(t, T, side="right") - 1          # last recorded frame at each replay frame
    robot = [[round(seq[i]["robot"]["x"], 2), round(seq[i]["robot"]["y"], 2), round(seq[i]["robot"].get("angle", 0), 2)]
             for i in k]
    people = [[[p["id"], round(p["x"], 2), round(p["y"], 2)] for p in seq[i]["people"]] for i in k]
    g = d["grid"]
    G = grid_array(g)
    f = max(1, int(round(GRID_CELL / g["cell_size"])))
    H, W = (G.shape[0] // f) * f, (G.shape[1] // f) * f
    occ = (G[:H, :W] > 0).reshape(H // f, f, W // f, f).any((1, 3)).astype(np.uint8)   # 1 = obstacle
    objs = [dict(x=o["x"], y=o["y"], a=o.get("angle", 0), **o["shape"]) for o in seq[0]["objects"]]
    gl = seq[-1]["goal"]   # as socnav.inputs.trajectories
    sh = seq[0]["robot"].get("shape")
    if sh is None:   # hand-crafted scenes record none: the setup's robot radius, as run_paths.goal_tol uses
        assert robot_radius is not None, "scene has no robot shape: pass the setup's map.robot_radius"
        sh = dict(type="circle", width=2 * robot_radius, length=2 * robot_radius)
    rad = max(gl["pos_threshold"], gl.get("pos_th", 0.0)) + sh["width"] / 2   # the circle the videos drew (= model's goal)
    return dict(robot_shape=dict(type=sh["type"], width=round(sh["width"], 3), length=round(sh["length"], 3)),
                walls=[[round(v, 2) for v in w] for w in d.get("walls", [])], objects=objs,
                grid=dict(x0=g.get("x_orig", -g["width"] * g["cell_size"] / 2),
                          y0=g.get("y_orig", -g["height"] * g["cell_size"] / 2),
                          cs=g["cell_size"] * f, w=occ.shape[1], h=occ.shape[0],
                          occ=base64.b64encode(np.packbits(occ.ravel())).decode()),
                goal=[gl["x"], gl["y"], round(rad, 3)], robot=robot, people=people, fps=FPS)
