"""Live GT-Dynamic flow pipeline for closed-loop inference.

Direct port of `setup/preprocess_gt_dynamic_flow.py`. The "pure compute" parts
(constants, geometric kernels, GPU flow kernel) are copied verbatim — the only
rewrites are the data-source layer (CARLA actors instead of anno JSONs) and the
per-tick driver (replaces per-clip iteration).

Per FLOW_PIPELINE_DESIGN.md:
  * Depth quantizer: `np.minimum(convert_depth(bgra), 255).astype(np.uint8)`
    (verified bit-equivalent to the saved PNG dtype/range — see
    test_depth_roundtrip.py).
  * Bbox painting (not CARLA's instance_segmentation sensor) — matches the
    offline pipeline's `cv2.fillConvexPoly` approach exactly.
  * Walker dispatcher: walker dicts emit `world2ped` only (not in W2A_KEYS),
    so `_w2a_key()` returns None and falls back to Procrustes — same branch
    as training.

The carla module is imported lazily inside the runtime adapters so this file
can be unit-tested without a CARLA server (validation phase 1 path uses
synthetic state dicts built from anno JSON).
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch

from scipy.spatial import ConvexHull
from scipy.spatial.qhull import QhullError  # noqa: F401  needed for the catch in build_agent_map


# ── constants (verbatim from preprocess_gt_dynamic_flow.py) ──────────────────
FLOW_H, FLOW_W = 540, 960
IMG_H,  IMG_W  = 900, 1600
SCALE          = FLOW_W / IMG_W   # 0.6

NEAR_CLIP        = 0.5
RELIABLE_NEAR    = 0.5
RELIABLE_FAR     = 30.0
DEPTH_SATURATED  = 255
DEPTH_OBB_TOL    = 0.5

SKIP_CLASSES = {"ego_vehicle"}

CAMERAS = ("front", "front_left", "front_right")

R_CAM_TO_PINHOLE = np.array([
    [0.0, 1.0,  0.0],
    [0.0, 0.0, -1.0],
    [1.0, 0.0,  0.0],
], dtype=np.float32)

EDGES: List[Tuple[int, int]] = [
    (0, 1), (2, 3), (4, 5), (6, 7),   # Z (bit 0)
    (0, 2), (1, 3), (4, 6), (5, 7),   # Y (bit 1)
    (0, 4), (1, 5), (2, 6), (3, 7),   # X (bit 2)
]

W2A_KEYS = ("world2ego", "world2vehicle", "world2sign")


# ── verbatim copies from Bench2Drive tools/utils.py ──────────────────────────
def calculate_cube_vertices(center, extent):
    """Bench2Drive's bbox-corner generator. Order MUST match EDGES bit-pattern.

    Vertex i ordering: bit 0 = sign(z), bit 1 = sign(y), bit 2 = sign(x).
        i = 0:  (+x, +y, +z)        i = 4:  (-x, +y, +z)
        i = 1:  (+x, +y, -z)        i = 5:  (-x, +y, -z)
        i = 2:  (+x, -y, +z)        i = 6:  (-x, -y, +z)
        i = 3:  (+x, -y, -z)        i = 7:  (-x, -y, -z)
    """
    if isinstance(center, list):
        cx, cy, cz = center
        x, y, z = extent
    else:
        cx, cy, cz = center.x, center.y, center.z
        x, y, z = extent.x, extent.y, extent.z
    return [
        (cx + x, cy + y, cz + z),
        (cx + x, cy + y, cz - z),
        (cx + x, cy - y, cz + z),
        (cx + x, cy - y, cz - z),
        (cx - x, cy + y, cz + z),
        (cx - x, cy + y, cz - z),
        (cx - x, cy - y, cz + z),
        (cx - x, cy - y, cz - z),
    ]


def convert_depth(data: np.ndarray) -> np.ndarray:
    """Bench2Drive's CARLA-depth decoder. Returns fp16 meters in [0, 1000]."""
    data = data.astype(np.float16)
    normalized = np.dot(data, [65536.0, 256.0, 1.0])
    normalized /= (256 * 256 * 256 - 1)
    return normalized * 1000


def build_projection_matrix(width: int, height: int, fov: float) -> np.ndarray:
    """Standard pinhole intrinsic from FOV (degrees)."""
    fx = fy = (width / 2.0) / np.tan(np.deg2rad(fov) / 2.0)
    cx = width / 2.0
    cy = height / 2.0
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return K


# ── verbatim copies from preprocess_gt_dynamic_flow.py ───────────────────────
def scale_K(K_orig: np.ndarray) -> np.ndarray:
    K = K_orig.copy()
    K[0, 0] *= SCALE
    K[1, 1] *= SCALE
    K[0, 2] *= SCALE
    K[1, 2] *= SCALE
    return K


def clip_cuboid_near_plane(P_cam: np.ndarray, x_near: float = NEAR_CLIP) -> np.ndarray:
    """Clip 8-corner cuboid (ego-aligned cam frame) against X = x_near."""
    keep = P_cam[:, 0] >= x_near
    pts: List[np.ndarray] = list(P_cam[keep])
    for a, b in EDGES:
        if keep[a] == keep[b]:
            continue
        A, B = P_cam[a], P_cam[b]
        t = (x_near - A[0]) / (B[0] - A[0])
        pts.append(A + t * (B - A))
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(pts, axis=0)


def project_pinhole_np(P_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (N, 3) ego-aligned cam-frame points to (N, 2) image coords."""
    P_pin = (R_CAM_TO_PINHOLE @ P_cam.T).T
    z = P_pin[:, 2]
    uv = (K @ P_pin.T).T[:, :2] / z[:, None]
    return uv


def world2body_from_corners(world_cord: np.ndarray) -> np.ndarray:
    """Body frame from corner bit-pattern (origin = OBB centroid)."""
    c = world_cord.astype(np.float64)
    centroid = c.mean(axis=0)
    z_axis = c[1] - c[0]; z_axis /= np.linalg.norm(z_axis)
    y_axis = c[2] - c[0]; y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis); x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R_a2w = np.column_stack([x_axis, y_axis, z_axis])
    R_w2a = R_a2w.T
    t_w2a = -R_w2a @ centroid
    W = np.eye(4, dtype=np.float32)
    W[:3, :3] = R_w2a.astype(np.float32)
    W[:3, 3]  = t_w2a.astype(np.float32)
    return W


def procrustes_rigid(P_t: np.ndarray, P_tp1: np.ndarray) -> np.ndarray:
    """SVD rigid alignment, returns (4,4) T such that T @ P_t ≈ P_tp1."""
    c_t = P_t.mean(axis=0)
    c_tp1 = P_tp1.mean(axis=0)
    A = P_t - c_t
    B = P_tp1 - c_tp1
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = c_tp1 - R @ c_t
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = t
    return T.astype(np.float32)


def _w2a_key(bb: Dict) -> Optional[str]:
    for k in W2A_KEYS:
        if k in bb:
            return k
    return None


def get_agent_motion_world(bb_t: Dict, bb_tp1: Dict) -> Optional[np.ndarray]:
    """Explicit-matrix branch (vehicle, ego, sign) or Procrustes (walker)."""
    kt, ktp1 = _w2a_key(bb_t), _w2a_key(bb_tp1)
    if kt is not None and ktp1 is not None:
        if kt != ktp1:
            return None
        W_t   = np.array(bb_t[kt],     dtype=np.float32)
        W_tp1 = np.array(bb_tp1[ktp1], dtype=np.float32)
        return (np.linalg.inv(W_tp1) @ W_t).astype(np.float32)
    if "world_cord" in bb_t and "world_cord" in bb_tp1:
        C_t   = np.asarray(bb_t["world_cord"],   dtype=np.float64)
        C_tp1 = np.asarray(bb_tp1["world_cord"], dtype=np.float64)
        if C_t.shape == (8, 3) and C_tp1.shape == (8, 3):
            return procrustes_rigid(C_t, C_tp1)
    return None


# ── new: depth quantizer ─────────────────────────────────────────────────────
def carla_depth_to_uint8_meters(bgra: np.ndarray) -> np.ndarray:
    """CARLA depth sensor BGRA → uint8 integer-meters, saturated at 255.

    Bit-equivalent to the depth representation Bench2Drive saved on disk
    (verified empirically on DOC_Town01_R1 frame 133 — see
    test_depth_roundtrip.py). Within 30 m the 1 m quantization is the only
    meaningful loss, and the consumer (compute_dynamic_flow) gates on
    RELIABLE_NEAR/FAR + DEPTH_SATURATED so saturation never enters the
    consumed range.
    """
    assert bgra.ndim == 3 and bgra.shape[-1] == 4, \
        f"expected (H, W, 4) BGRA, got {bgra.shape}"
    # convert_depth expects (H, W, 3) BGR; CARLA depth sensor delivers BGRA.
    return np.minimum(convert_depth(bgra[:, :, :3]), 255).astype(np.uint8)


# ── new: per-actor dict synthesis (carla-aware) ──────────────────────────────
def build_bb_dict(actor, ego_id: int) -> Dict:
    """Synthesize a single anno-style bbox dict from a live CARLA actor.

    Mirrors data_collect.py's per-class branches: ego gets `world2ego`,
    vehicles get `world2vehicle`, walkers get `world2ped`, signs get
    `world2sign`. Only `world_cord` + the matching world2X + `extent` + `id`
    + `class` are populated — the offline flow generator reads no other field.

    Imported here so this module is importable without `carla` at validation
    time (synthetic dicts can be built directly from anno JSON for offline
    bit-equivalence testing).
    """
    import carla  # noqa: WPS433 — lazy import so test environments don't need carla
    type_id = actor.type_id
    if actor.id == ego_id:
        cls = "ego_vehicle"
    elif type_id.startswith("walker"):
        cls = "walker"
    elif type_id.startswith("vehicle"):
        cls = "vehicle"
    elif type_id.startswith("static.prop.traffic"):
        cls = "traffic_sign"
    else:
        cls = "other"

    bb_loc = actor.bounding_box.location
    bb_ext = actor.bounding_box.extent
    tf = actor.get_transform()
    local_verts = calculate_cube_vertices(bb_loc, bb_ext)
    world_cord = []
    for lv in local_verts:
        g = tf.transform(carla.Location(lv[0], lv[1], lv[2]))
        world_cord.append([g.x, g.y, g.z])

    out = {
        "id":         str(actor.id),
        "class":      cls,
        "extent":     [bb_ext.x, bb_ext.y, bb_ext.z],
        "world_cord": world_cord,
    }
    inv = np.array(tf.get_inverse_matrix(), dtype=np.float32)
    if cls == "ego_vehicle":
        out["world2ego"] = inv
    elif cls == "vehicle":
        out["world2vehicle"] = inv
    elif cls == "walker":
        out["world2ped"] = inv             # NOT in W2A_KEYS → Procrustes branch
    elif cls == "traffic_sign":
        out["world2sign"] = inv
    return out


def snapshot_world_state(world, ego_actor, depth_bgra_dict: Dict[str, np.ndarray],
                         cam_actor_dict: Dict[str, "carla.Sensor"]) -> Dict:
    """Snapshot all per-tick inputs needed for flow at the NEXT tick.

    `world`           — `carla.World`
    `ego_actor`       — `carla.Actor` (the ego vehicle)
    `depth_bgra_dict` — {cam: (900,1600,4) BGRA} for the 3 fwd cams
    `cam_actor_dict`  — {cam: carla.Sensor} for the 3 fwd RGB cams
    """
    actors = []
    for a in world.get_actors().filter("vehicle*"):
        if not a.is_alive:
            continue
        actors.append(build_bb_dict(a, ego_actor.id))
    for a in world.get_actors().filter("walker*"):
        if not a.is_alive:
            continue
        actors.append(build_bb_dict(a, ego_actor.id))

    cam_w2c = {}
    for cam_name, cam_actor in cam_actor_dict.items():
        cam_w2c[cam_name] = np.array(cam_actor.get_transform().get_inverse_matrix(),
                                      dtype=np.float32)

    depth_u8 = {cam: carla_depth_to_uint8_meters(b)
                for cam, b in depth_bgra_dict.items()}

    return {
        "actors":   actors,
        "cam_w2c":  cam_w2c,
        "ego_id":   ego_actor.id,
        "depth_u8": depth_u8,
        # Cache K once at first build — same intrinsic for all 3 cams (we
        # configured them identically, FOV=70°, 1600×900).
        "K_orig":   build_projection_matrix(IMG_W, IMG_H, fov=70.0),
    }


# ── new: build_agent_map_and_transforms (rewrite) ────────────────────────────
def build_agent_map_and_transforms(prev_state: Dict, cur_state: Dict, cam_name: str):
    """Runtime equivalent of preprocess_gt_dynamic_flow's same-named function.

    Convention: `prev_state` is anno_t, `cur_state` is anno_tp1 — flow runs
    from prev_state TO cur_state, matching the training-time convention
    `flow_<idx-1>.npz` (the file at index t represents flow from t to t+1).

    Returns: (agent_map, T_full, W2A_body_from_cam, extent_arr, agents_info)
        agent_map         : (FLOW_H, FLOW_W) int16, -1 = static
        T_full            : (N, 4, 4) float32  cam_t → cam_tp1 motion
        W2A_body_from_cam : (N, 4, 4) float32  for OBB-containment depth filter
        extent_arr        : (N, 3) float32     half-extents for filter
        agents_info       : list[dict] diagnostic metadata per agent
    """
    K = scale_K(np.asarray(prev_state["K_orig"], dtype=np.float32))

    w2c_t   = np.asarray(prev_state["cam_w2c"][cam_name], dtype=np.float32)
    w2c_tp1 = np.asarray(cur_state ["cam_w2c"][cam_name], dtype=np.float32)
    w2c_t_inv = np.linalg.inv(w2c_t).astype(np.float32)

    id_to_bb_tp1 = {bb["id"]: bb for bb in cur_state["actors"]}

    agent_map = np.full((FLOW_H, FLOW_W), -1, dtype=np.int16)
    valid: List[Dict] = []

    for bb in prev_state["actors"]:
        if bb.get("class") in SKIP_CLASSES:
            continue
        if "world_cord" not in bb:
            continue
        aid = bb["id"]
        bb_tp1 = id_to_bb_tp1.get(aid)
        if bb_tp1 is None:
            continue   # agent left scene

        T_motion_world = get_agent_motion_world(bb, bb_tp1)
        if T_motion_world is None:
            continue

        wc = np.asarray(bb["world_cord"], dtype=np.float32)
        if wc.shape != (8, 3):
            continue
        corners_hom = np.hstack([wc, np.ones((8, 1), dtype=np.float32)])
        P_cam_corners = (w2c_t @ corners_hom.T).T[:, :3]
        n_in_front = int((P_cam_corners[:, 0] >= NEAR_CLIP).sum())
        if n_in_front == 0:
            continue
        clipped = clip_cuboid_near_plane(P_cam_corners, NEAR_CLIP)
        if clipped.shape[0] < 3:
            continue
        uv = project_pinhole_np(clipped, K)
        if ((uv[:, 0] < -FLOW_W) | (uv[:, 0] > 2 * FLOW_W) |
            (uv[:, 1] < -FLOW_H) | (uv[:, 1] > 2 * FLOW_H)).all():
            continue
        try:
            hull = ConvexHull(uv)
        except QhullError:
            continue

        T_full = (w2c_tp1 @ T_motion_world @ w2c_t_inv).astype(np.float32)

        branch = "explicit" if (_w2a_key(bb) is not None and _w2a_key(bb_tp1) is not None) \
                            else "procrustes"

        W2A_body_t = world2body_from_corners(wc)
        extent = np.asarray(bb.get("extent", [0, 0, 0]), dtype=np.float32)

        depth_mean = float(clipped[:, 0].mean())
        valid.append({
            "bbox": bb, "bbox_tp1": bb_tp1,
            "hull_uv": uv[hull.vertices], "depth": depth_mean,
            "n_in_front": n_in_front, "partially_clipped": n_in_front < 8,
            "T_full": T_full, "T_motion_world": T_motion_world, "branch": branch,
            "W2A_body_t": W2A_body_t, "extent": extent, "id": aid,
        })

    valid.sort(key=lambda v: -v["depth"])     # back-to-front; closer overwrites
    agents_info: List[Dict] = []
    T_full_list, W2A_from_cam_list, extent_list = [], [], []
    for i, ag in enumerate(valid):
        poly = ag["hull_uv"].astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(agent_map, poly, int(i))
        ag["idx"] = i
        agents_info.append(ag)
        T_full_list.append(ag["T_full"])
        W2A_body_from_cam_t = (ag["W2A_body_t"] @ w2c_t_inv).astype(np.float32)
        W2A_from_cam_list.append(W2A_body_from_cam_t)
        extent_list.append(ag["extent"])

    T_full_arr = np.stack(T_full_list, axis=0) if T_full_list else np.zeros((0, 4, 4), dtype=np.float32)
    W2A_arr    = np.stack(W2A_from_cam_list, axis=0) if W2A_from_cam_list else np.zeros((0, 4, 4), dtype=np.float32)
    extent_arr = np.stack(extent_list, axis=0) if extent_list else np.zeros((0, 3), dtype=np.float32)
    return agent_map, T_full_arr, W2A_arr, extent_arr, agents_info


# ── verbatim GPU kernel (copy of compute_dynamic_flow from offline) ──────────
def compute_dynamic_flow(
    depth_m: torch.Tensor,             # (H, W) float32 meters
    depth_u8: torch.Tensor,            # (H, W) uint8
    agent_map: torch.Tensor,           # (H, W) int16
    T_full: torch.Tensor,              # (N, 4, 4) float32
    T_ego: torch.Tensor,               # (4, 4)  float32
    K: torch.Tensor,                   # (3, 3)  float32
    K_inv: torch.Tensor,               # (3, 3)  float32
    R_c2p: torch.Tensor,               # (3, 3)  float32
    R_p2c: torch.Tensor,               # (3, 3)  float32
    uv_grid: torch.Tensor,             # (3, H*W) float32
    W2A_body_from_cam: torch.Tensor,   # (N, 4, 4)
    extent: torch.Tensor,              # (N, 3)
    obb_tol: float = DEPTH_OBB_TOL,
) -> torch.Tensor:
    H, W = depth_m.shape
    device = depth_m.device

    pinhole_rays = K_inv @ uv_grid
    cam_rays = R_p2c @ pinhole_rays
    depths_flat = depth_m.reshape(-1)
    P_cam_t = cam_rays * depths_flat.unsqueeze(0)
    ones_row = torch.ones_like(depths_flat).unsqueeze(0)
    P_cam_t_hom = torch.cat([P_cam_t, ones_row], dim=0)

    u_old = uv_grid[0]; v_old = uv_grid[1]

    # ego-only projection at t+1
    P_cam_tp1_ego = T_ego @ P_cam_t_hom
    P_pin_tp1_ego = R_c2p @ P_cam_tp1_ego[:3]
    z_ego = P_pin_tp1_ego[2]
    valid_ego = z_ego >= NEAR_CLIP
    proj_ego = K @ P_pin_tp1_ego
    z_ego_safe = torch.where(valid_ego, z_ego, torch.ones_like(z_ego))
    flow_u_ego = (proj_ego[0] / z_ego_safe - u_old).reshape(H, W)
    flow_v_ego = (proj_ego[1] / z_ego_safe - v_old).reshape(H, W)
    valid_ego_2d = valid_ego.reshape(H, W)

    # agent projection at t+1 (per-pixel T_full lookup)
    N = T_full.shape[0]
    if N == 0:
        return torch.zeros((2, H, W), dtype=torch.float32, device=device)

    agent_idx = agent_map.clamp(min=0).long()
    T_per_pixel = T_full[agent_idx]
    P_cam_t_hw = P_cam_t_hom.T.reshape(H, W, 4, 1)
    P_cam_tp1_agent = torch.matmul(T_per_pixel, P_cam_t_hw).squeeze(-1)
    P_cam_tp1_xyz = P_cam_tp1_agent[..., :3].reshape(-1, 3).T

    P_pin_tp1_agent = R_c2p @ P_cam_tp1_xyz
    z_agent = P_pin_tp1_agent[2]
    valid_agent_flat = z_agent >= NEAR_CLIP
    proj_agent = K @ P_pin_tp1_agent
    z_agent_safe = torch.where(valid_agent_flat, z_agent, torch.ones_like(z_agent))
    flow_u_total = ((proj_agent[0] / z_agent_safe).reshape(H, W) - u_old.reshape(H, W))
    flow_v_total = ((proj_agent[1] / z_agent_safe).reshape(H, W) - v_old.reshape(H, W))
    valid_agent_2d = valid_agent_flat.reshape(H, W)

    # depth-consistency filter
    W2A_per_pixel = W2A_body_from_cam[agent_idx]
    P_body_hom = torch.matmul(W2A_per_pixel, P_cam_t_hw).squeeze(-1)
    P_body = P_body_hom[..., :3]
    extent_per_pixel = extent[agent_idx]
    obb_ok = (torch.abs(P_body) <= extent_per_pixel + obb_tol).all(dim=-1)

    has_agent = agent_map >= 0
    depth_reliable = (
        (depth_m >= RELIABLE_NEAR) &
        (depth_m <= RELIABLE_FAR) &
        (depth_u8 != DEPTH_SATURATED)
    )
    compute_mask = has_agent & obb_ok & depth_reliable & valid_ego_2d & valid_agent_2d

    flow_u_dyn = torch.where(compute_mask, flow_u_total - flow_u_ego, torch.zeros_like(flow_u_total))
    flow_v_dyn = torch.where(compute_mask, flow_v_total - flow_v_ego, torch.zeros_like(flow_v_total))
    return torch.stack([flow_u_dyn, flow_v_dyn], dim=0)


# ── per-cam driver (the one-tick equivalent of process_clip's inner body) ────
def compute_flow_one_cam(prev_state: Dict, cur_state: Dict, cam_name: str,
                          device: torch.device,
                          uv_grid: Optional[torch.Tensor] = None,
                          R_c2p: Optional[torch.Tensor] = None,
                          R_p2c: Optional[torch.Tensor] = None,
                          ) -> torch.Tensor:
    """Compute (2, FLOW_H, FLOW_W) fp32 flow for one cam between prev_state and cur_state.

    Caller should pass cached `uv_grid`, `R_c2p`, `R_p2c` to avoid rebuilding
    them every tick.
    """
    if uv_grid is None:
        v_coord, u_coord = torch.meshgrid(
            torch.arange(FLOW_H, device=device, dtype=torch.float32),
            torch.arange(FLOW_W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        uv_grid = torch.stack([u_coord, v_coord, torch.ones_like(u_coord)], dim=0).reshape(3, -1)
    if R_c2p is None:
        R_c2p = torch.from_numpy(R_CAM_TO_PINHOLE).to(device)
    if R_p2c is None:
        R_p2c = R_c2p.T.contiguous()

    agent_map_np, T_full_np, W2A_np, extent_np, _ = build_agent_map_and_transforms(
        prev_state, cur_state, cam_name,
    )

    w2c_t   = np.asarray(prev_state["cam_w2c"][cam_name], dtype=np.float32)
    w2c_tp1 = np.asarray(cur_state ["cam_w2c"][cam_name], dtype=np.float32)
    T_ego_np = (w2c_tp1 @ np.linalg.inv(w2c_t)).astype(np.float32)
    K_np = scale_K(np.asarray(prev_state["K_orig"], dtype=np.float32))

    # Depth at frame t (downsample to flow resolution with NEAREST — categorical)
    depth_u8_full = prev_state["depth_u8"][cam_name]               # (900, 1600) uint8
    depth_u8_down = cv2.resize(depth_u8_full, (FLOW_W, FLOW_H),
                                interpolation=cv2.INTER_NEAREST)
    depth_m_np    = depth_u8_down.astype(np.float32)               # linear: meters = uint8

    depth_m_t    = torch.from_numpy(depth_m_np).to(device)
    depth_u8_t   = torch.from_numpy(depth_u8_down).to(device)
    agent_map_t  = torch.from_numpy(agent_map_np).to(device)
    T_full_t     = torch.from_numpy(T_full_np).to(device)
    T_ego_t      = torch.from_numpy(T_ego_np).to(device)
    K_t          = torch.from_numpy(K_np.astype(np.float32)).to(device)
    K_inv_t      = torch.from_numpy(np.linalg.inv(K_np).astype(np.float32)).to(device)
    W2A_t        = torch.from_numpy(W2A_np).to(device)
    extent_t     = torch.from_numpy(extent_np).to(device)

    return compute_dynamic_flow(
        depth_m_t, depth_u8_t, agent_map_t,
        T_full_t, T_ego_t, K_t, K_inv_t, R_c2p, R_p2c, uv_grid,
        W2A_t, extent_t,
    )


def compute_flow_all_cams(prev_state: Dict, cur_state: Dict, device: torch.device,
                          uv_grid: Optional[torch.Tensor] = None,
                          R_c2p: Optional[torch.Tensor] = None,
                          R_p2c: Optional[torch.Tensor] = None,
                          ) -> Dict[str, torch.Tensor]:
    """Compute flow for all 3 fwd cams. Sequential for now (kept simple);
    swap for batched-GPU path in a follow-up if budget demands."""
    out = {}
    for cam in CAMERAS:
        out[cam] = compute_flow_one_cam(prev_state, cur_state, cam, device,
                                         uv_grid=uv_grid, R_c2p=R_c2p, R_p2c=R_p2c)
    return out
