"""DiffusionDrive Leaderboard 2 AutonomousAgent — closed-loop CARLA driver.

Loads a trained ablation checkpoint and steers a CARLA ego vehicle by turning
the model's 8-pose ego-frame trajectory into pure-pursuit + P-speed controls.
The agent is fusion-agnostic — the same control logic backs RGBOnlyModel,
SegFiLMModel and FlowSPADE.

Camera geometry, stitch+resize pipeline, and status vector are derived from the
training-time anno files (FOV=70 deg, 1600x900, 3 fwd cams, NAVSIM panoramic
crop -> 256x1024).

Running this agent end-to-end requires the CARLA Leaderboard 2.0 stack, the
DiffusionDrive python source tree (cloned separately), and the pretrained
DiffusionDrive checkpoint. Set DIFFUSIONDRIVE_DIR + DIFFUSIONDRIVE_SRC env
vars (see code/paths.py).
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
import carla

from code.paths import DIFFUSIONDRIVE_SRC

# DiffusionDrive's navsim package + nuplan stubs must be importable before any
# `navsim.*` import. The two paths below come from a separately cloned
# DiffusionDrive repo (see README "Reproducing training and evaluation").
_DD_SRC = str(DIFFUSIONDRIVE_SRC())
sys.path.insert(0, str(Path(_DD_SRC) / "nuplan_stubs"))
import _install_finder  # noqa: F401 — installs nuplan.* fallback finder
sys.path.insert(0, _DD_SRC)

from leaderboard.autoagents import autonomous_agent  # type: ignore
from code.conditioning import (
    RGBOnlyModel, SegFiLMModel, SegSPADE,
    FlowAttnModel, FlowSPADE,
)
from code.utils.camera_stitching import (
    stitch_cameras, stitch_flow, TARGET_H, TARGET_W,
    CROP_ROW_LO, CROP_ROW_HI, CROP_COL_LO, CROP_COL_HI,
)
from code.data.bench2drive_dataset import LIDAR_H, LIDAR_W

# Live seg + GT-dynamic flow pipelines live alongside this file.
sys.path.insert(0, str(Path(__file__).parent))
from seg_pipeline import seg_triplet_to_model_tensor   # noqa: E402
from flow_pipeline import (                            # noqa: E402
    snapshot_world_state, compute_flow_one_cam,
    R_CAM_TO_PINHOLE, FLOW_H, FLOW_W,
)

_MODEL_CLASS = {
    "rgb":       RGBOnlyModel,
    "seg":       SegFiLMModel,
    "segspade":  SegSPADE,
    "flow":      FlowAttnModel,
    "flowspade": FlowSPADE,
}
_NEEDS_SEG  = {"seg", "segspade"}
_NEEDS_FLOW = {"flow", "flowspade"}


def get_entry_point():
    return "DiffusionDriveAgent"


# Training camera geometry (verified against anno meta in Phase 5c.1.2)
# Each tuple: (mount_id, x_fwd, y_right, z_up, roll, pitch, yaw, fov, w, h)
_MOUNTS = [
    ("front",       0.80,   0.00,    1.60, 0.0,  0.0,    0.0, 70.0, 1600, 900),
    ("front_left",  0.27,  -0.55,    1.60, 0.0,  0.0,  -55.0, 70.0, 1600, 900),
    ("front_right", 0.27,   0.55,    1.60, 0.0,  0.0,   55.0, 70.0, 1600, 900),
]
RGB_CAMERA_IDS = [f"rgb_{m[0]}" for m in _MOUNTS]
SEG_CAMERA_IDS = [f"seg_{m[0]}" for m in _MOUNTS]

# Trajectory waypoints are at +0.5 s strides (Bench2Drive 10 Hz, stride 5 → 0.5 s).
WAYPOINT_DT_S = 0.5

# CARLA navigation command code → DiffusionDrive 4-class one-hot
# (matches training/datasets.py status_from_anno)
def cmd_to_one_hot(cmd: int) -> np.ndarray:
    v = np.zeros(4, dtype=np.float32)
    if   cmd == 1: v[0] = 1.0   # LEFT
    elif cmd == 2: v[1] = 1.0   # RIGHT
    elif cmd == 3: v[2] = 1.0   # STRAIGHT
    else:          v[3] = 1.0   # LANEFOLLOW (default)
    return v


class DiffusionDriveAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.step = -1
        self.device = torch.device("cuda:0")

        # Config — Bench2Drive appends `+RouteScenario_...` to disambiguate per-route
        # artifacts (see sensor_agent.py:70). Strip it.
        cfg_path = Path(str(path_to_conf_file).split("+")[0])
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        if self.cfg.get("device"):
            self.device = torch.device(self.cfg["device"])

        # Per-route output dir
        run_root = Path(self.cfg["output_dir"]) / time.strftime("smoke_%Y%m%d_%H%M%S")
        run_root.mkdir(parents=True, exist_ok=True)
        self.run_root = run_root
        self.video_path = run_root / "front_stitched.mp4"
        self.tele_path  = run_root / "telemetry.jsonl"
        self.tele_fp    = open(self.tele_path, "w")
        self.video_writer = None  # lazy-init on first frame

        # Model — instantiate the right class for the configured condition
        self.condition = str(self.cfg.get("condition", "rgb")).lower()
        if self.condition not in _MODEL_CLASS:
            raise ValueError(f"unknown condition {self.condition!r}; valid: {list(_MODEL_CLASS)}")
        t0 = time.time()
        self.model = _MODEL_CLASS[self.condition]()
        ck = torch.load(self.cfg["ckpt_path"], map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        res = self.model.load_state_dict(sd, strict=True)
        assert not res.missing_keys and not res.unexpected_keys, \
            f"ckpt mismatch: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}"
        self.model.to(self.device).eval()
        # Eval the trajectory head too — DDIM forward_test, deterministic given seed
        self.model.diffdrive._trajectory_head.eval()
        print(f"[setup] condition={self.condition}  model loaded in {time.time()-t0:.1f}s "
              f"(ckpt step={ck.get('step')}, val_loss={ck.get('val_loss')})", flush=True)

        # Pre-allocated zero LiDAR (training uses lidar_source=zeros)
        self._zero_lidar = torch.zeros(1, 1, LIDAR_H, LIDAR_W,
                                        device=self.device, dtype=torch.float32)

        # Seed the global RNG ONCE here. Per-tick reseeding (e.g. seed=self.step)
        # makes DDIM noise deterministic per tick, but DDIM is multimodal and some
        # seeds land in degenerate "stay still" trajectories — causing oscillation
        # between sensible and degenerate ticks. Letting the RNG advance naturally
        # gives different noise each tick; the time-average smooths over modes.
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

        # Control state (P-speed + last steer for smoothing diagnostics)
        self.last_speed = 0.0
        self.last_steer = 0.0
        self.last_good_traj = None             # for DDIM-degenerate-sample fallback
        self.degenerate_count = 0              # diagnostic
        self.tick_times = deque(maxlen=200)

        # Phase 5c.2.B — flow-pipeline state
        self.prev_flow_state = None            # for flow conditions; stays None for rgb/seg
        self.cam_actors = None                 # cached at first tick (flow only)
        self.ego_actor = None                  # cached at first tick (flow only)
        # Pre-allocated GPU tensors reused per tick (flow only)
        if self.condition in _NEEDS_FLOW:
            v_coord, u_coord = torch.meshgrid(
                torch.arange(FLOW_H, device=self.device, dtype=torch.float32),
                torch.arange(FLOW_W, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            self._flow_uv_grid = torch.stack(
                [u_coord, v_coord, torch.ones_like(u_coord)], dim=0,
            ).reshape(3, -1)
            self._flow_R_c2p = torch.from_numpy(R_CAM_TO_PINHOLE).to(self.device)
            self._flow_R_p2c = self._flow_R_c2p.T.contiguous()

        # Phase 5c.2.B — JPG artifact injection. Bench2Drive saved RGB JPGs at
        # quality=20 (verified on 5 random samples — heavy compression). The
        # model trained with those artifacts; CARLA's live raw renders are OOD
        # without the same compression. Cheap to apply per-camera before stitch.
        self.jpg_quality = int(self.cfg.get("jpg_quality", 20))
        self.jpg_inject = bool(self.cfg.get("jpg_inject", True))

        # Phase 5d.1 — interpretability captures (every keyframe_every ticks, default 10).
        # Hooks store post-fusion layer2 features and SPADE/FiLM γ, β internals on
        # GPU; copied to CPU + saved only when a keyframe fires (cheap when not
        # capturing, ~3 MB/keyframe compressed otherwise).
        self.keyframe_every = int(self.cfg.get("keyframe_every", 10))
        self.save_keyframes  = bool(self.cfg.get("save_keyframes", True))
        self.keyframe_dir    = run_root / "keyframes"
        if self.save_keyframes:
            self.keyframe_dir.mkdir(exist_ok=True)
        self._cap_layer2     = None    # post-fusion (B, 128, 32, 128) → mean to (B,32,128)
        self._cap_film_gb    = None    # SegFiLM (B, 256, 32, 128) raw conv2 output
        self._cap_spade_g    = None    # SPADE γ map (B, 128, 32, 128)
        self._cap_spade_b    = None    # SPADE β map (B, 128, 32, 128)
        self._register_interp_hooks()

        # Phase 5c.2.B-fix — inference rate. Bench2Drive collected at 10 Hz;
        # CARLA Leaderboard ticks at 20 Hz. Default skip_factor=2 → run model
        # every other tick, return cached control on the off ticks. This:
        #   (a) makes flow temporal window 0.1s, matching training (Phase 5c.2.B
        #       smoke showed live flow magnitudes were ½ training because
        #       prev_state was 0.05s old, not 0.1s),
        #   (b) halves model + flow compute cost.
        # The control is still applied at 20 Hz to CARLA — we just hold the
        # same command for two consecutive ticks. Fine for 10 Hz nominal
        # autonomous driving rate.
        self.inference_skip_factor = int(self.cfg.get("inference_skip_factor", 2))
        self._last_control = None

        # Save the resolved config + a setup banner for reproducibility
        with open(run_root / "resolved_config.yaml", "w") as f:
            yaml.safe_dump(self.cfg, f)
        print(f"[setup] run_root={run_root}", flush=True)

    # ── sensors ──────────────────────────────────────────────────────────────
    def sensors(self):
        spec = []
        for mount_id, x, y, z, roll, pitch, yaw, fov, w, h in _MOUNTS:
            spec.append({
                "type": "sensor.camera.rgb",
                "id": f"rgb_{mount_id}",
                "x": x, "y": y, "z": z,
                "roll": roll, "pitch": pitch, "yaw": yaw,
                "width": w, "height": h, "fov": fov,
            })
        if self.condition in _NEEDS_SEG:
            for mount_id, x, y, z, roll, pitch, yaw, fov, w, h in _MOUNTS:
                spec.append({
                    "type": "sensor.camera.semantic_segmentation",
                    "id": f"seg_{mount_id}",
                    "x": x, "y": y, "z": z,
                    "roll": roll, "pitch": pitch, "yaw": yaw,
                    "width": w, "height": h, "fov": fov,
                })
        if self.condition in _NEEDS_FLOW:
            for mount_id, x, y, z, roll, pitch, yaw, fov, w, h in _MOUNTS:
                spec.append({
                    "type": "sensor.camera.depth",
                    "id": f"depth_{mount_id}",
                    "x": x, "y": y, "z": z,
                    "roll": roll, "pitch": pitch, "yaw": yaw,
                    "width": w, "height": h, "fov": fov,
                })
        spec.extend([
            {"type": "sensor.other.imu", "id": "imu",
             "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
             "sensor_tick": 0.05},
            {"type": "sensor.other.gnss", "id": "gps",
             "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
             "sensor_tick": 0.05},
            {"type": "sensor.speedometer", "id": "speed",
             "reading_frequency": 20.0},
        ])
        return spec

    # ── interpretability hooks ───────────────────────────────────────────────
    def _register_interp_hooks(self):
        """Attach forward hooks on backbone layer2 (post-fusion) and on the
        condition-specific fusion module so we can later snapshot γ, β + features
        at keyframe ticks. All captures stay on GPU until keyframe save fires.
        """
        # Layer2 — fires AFTER the fusion forward-hook returns its modulated
        # output, so this captures the post-fusion features the trajectory head sees.
        layer2 = self.model.diffdrive._backbone.image_encoder.layer2
        def _hk_layer2(_mod, _inp, out):
            self._cap_layer2 = out.detach()              # (B, 128, 32, 128)
        layer2.register_forward_hook(_hk_layer2)

        if self.condition == "seg":
            # SegFiLM — capture the raw conv2 output (B, 256, 32, 128); split into
            # γ/β downstream when saving (more compact than two hook captures).
            film_conv2 = self.model.film_conv2
            def _hk_film(_mod, _inp, out):
                self._cap_film_gb = out.detach()
            film_conv2.register_forward_hook(_hk_film)

        if self.condition in ("segspade", "flowspade"):
            spade = self.model.spade
            gh, bh = spade.gamma_head, spade.beta_head
            def _hk_g(_mod, _inp, out):
                self._cap_spade_g = out.detach()
            def _hk_b(_mod, _inp, out):
                self._cap_spade_b = out.detach()
            gh.register_forward_hook(_hk_g)
            bh.register_forward_hook(_hk_b)

    def _is_keyframe(self) -> bool:
        return self.save_keyframes and (self.step % self.keyframe_every == 0)

    def _save_keyframe(self, rgb_uint8: np.ndarray, seg_long, flow_in,
                       all_trajs, best_idx: int, sel_score: float,
                       speed_mps: float, target_speed: float,
                       throttle: float, brake: float, steer: float,
                       sim_time: float):
        """Write one .npz per keyframe. Tensors stored fp16 to control disk."""
        d = {
            "step":            np.int32(self.step),
            "sim_time":        np.float32(sim_time),
            "speed_mps":       np.float32(speed_mps),
            "target_speed":    np.float32(target_speed),
            "throttle":        np.float32(throttle),
            "brake":           np.float32(brake),
            "steer":           np.float32(steer),
            # Trajectory bundle
            "all_k_trajs":     all_trajs.detach().to(torch.float16).cpu().numpy(),  # (K,8,3)
            "best_idx":        np.int32(best_idx),
            "selection_score": np.float32(sel_score),
            "rgb_input":       rgb_uint8,                                            # (256,1024,3) uint8
        }
        if self._cap_layer2 is not None:
            # Mean across channels → 2-D heatmap, fp16
            d["layer2_post_fusion_mean"] = self._cap_layer2.mean(dim=1)[0].to(torch.float16).cpu().numpy()
        if self.condition == "seg" and seg_long is not None:
            d["seg_input"] = seg_long.to(torch.uint8).cpu().numpy()[0]               # (256,1024)
            if self._cap_film_gb is not None:
                C = self._cap_film_gb.shape[1] // 2
                gamma, beta = self._cap_film_gb.split(C, dim=1)
                d["film_gamma"] = gamma[0].to(torch.float16).cpu().numpy()           # (128,32,128)
                d["film_beta"]  = beta[0].to(torch.float16).cpu().numpy()
        if self.condition == "segspade" and seg_long is not None:
            d["seg_input"] = seg_long.to(torch.uint8).cpu().numpy()[0]
            if self._cap_spade_g is not None:
                d["spade_gamma"] = self._cap_spade_g[0].to(torch.float16).cpu().numpy()
                d["spade_beta"]  = self._cap_spade_b[0].to(torch.float16).cpu().numpy()
        if self.condition in ("flow", "flowspade") and flow_in is not None:
            d["flow_input"] = flow_in[0].to(torch.float16).cpu().numpy()             # (2,256,1024)
        if self.condition == "flowspade":
            if self._cap_spade_g is not None:
                d["spade_gamma"] = self._cap_spade_g[0].to(torch.float16).cpu().numpy()
                d["spade_beta"]  = self._cap_spade_b[0].to(torch.float16).cpu().numpy()
        np.savez_compressed(self.keyframe_dir / f"keyframe_{self.step:05d}.npz", **d)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _jpg_inject(self, rgb: np.ndarray) -> np.ndarray:
        """In-memory JPG encode/decode to mimic Bench2Drive's saved-image quality.
        Mirrors the technique TransFuser++'s sensor_agent.py uses (line ~336).
        """
        if not self.jpg_inject:
            return rgb
        # cv2.imencode expects BGR. Our pipeline already converted to RGB; convert
        # back, encode, decode, swap to RGB. The artifacts are the only point.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality])
        if not ok:
            return rgb
        bgr2 = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)

    def _resolve_world_actors(self):
        """Find ego + 3 fwd RGB cam actors. Called once on first flow tick.

        Cams are matched by ego-relative spawn position (x, y) since CARLA
        does not surface our declared sensor `id` on the spawned actor.
        """
        # Lazy import — only flow conditions need CARLA Python API
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # type: ignore
        world = CarlaDataProvider.get_world()
        self.ego_actor = CarlaDataProvider.get_hero_actor()
        if self.ego_actor is None:
            raise RuntimeError("get_hero_actor() returned None — cannot snapshot world for flow")
        ego_tf = self.ego_actor.get_transform()
        ego_loc = np.array([ego_tf.location.x, ego_tf.location.y, ego_tf.location.z])
        ego_yaw = math.radians(ego_tf.rotation.yaw)
        c, s = math.cos(-ego_yaw), math.sin(-ego_yaw)

        rgb_cams = list(world.get_actors().filter("*sensor.camera.rgb*"))
        # Filter to those parented to our ego (defensive — other agents may exist)
        rgb_cams = [c for c in rgb_cams if c.parent and c.parent.id == self.ego_actor.id]

        self.cam_actors = {}
        for mount_id, x_off, y_off, _z, _r, _p, _y, *_rest in _MOUNTS:
            best_d = float("inf"); best_actor = None
            for cam in rgb_cams:
                cam_loc = cam.get_transform().location
                # Convert cam world position into ego frame
                d = np.array([cam_loc.x - ego_loc[0], cam_loc.y - ego_loc[1]])
                # Apply -ego_yaw rotation
                ego_x =  c * d[0] - s * d[1]
                ego_y =  s * d[0] + c * d[1]
                err = (ego_x - x_off) ** 2 + (ego_y - y_off) ** 2
                if err < best_d:
                    best_d = err; best_actor = cam
            self.cam_actors[mount_id] = best_actor

        missing = [m for m, a in self.cam_actors.items() if a is None]
        if missing:
            raise RuntimeError(f"could not locate RGB cams: {missing}; saw {len(rgb_cams)} attached cams")
        print(f"[flow] resolved cam actors: "
              f"{ {m: a.id for m, a in self.cam_actors.items()} }", flush=True)

    # ── per-tick ─────────────────────────────────────────────────────────────
    def run_step(self, input_data, timestamp):
        self.step += 1
        t_tick_start = time.time()

        # 10 Hz fast-path — return last control on skipped ticks. The first
        # call (self.step == 0) always falls through to the full-compute path.
        if (self.inference_skip_factor > 1
                and self.step > 0
                and (self.step % self.inference_skip_factor) != 0
                and self._last_control is not None):
            self.tick_times.append(time.time() - t_tick_start)
            return self._last_control

        # 1. Unpack three RGB frames. CARLA sensor.camera.rgb returns BGRA uint8 (H, W, 4).
        def _unpack(cam_id):
            arr = input_data[cam_id][1]
            return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
        f0 = _unpack("rgb_front")
        l0 = _unpack("rgb_front_left")
        r0 = _unpack("rgb_front_right")
        # Inject JPG-quality-20 artifacts to match training distribution
        # (Bench2Drive saved RGBs at Q=20; raw CARLA renders are OOD without this).
        f0 = self._jpg_inject(f0); l0 = self._jpg_inject(l0); r0 = self._jpg_inject(r0)
        if self.step == 0:
            print(f"[run_step] cam shapes f={f0.shape} l={l0.shape} r={r0.shape}  "
                  f"jpg_inject={self.jpg_inject} q={self.jpg_quality}", flush=True)

        # 2. Stitch via TRAINING-TIME function (byte-exact).
        stitched = stitch_cameras(l0, f0, r0, interp="bilinear")  # (256, 1024, 3) uint8 RGB
        rgb = (torch.from_numpy(stitched).permute(2, 0, 1).float() / 255.0
                 ).unsqueeze(0).to(self.device, non_blocking=True)  # (1, 3, 256, 1024)

        # 3. Status: cmd one-hot defaults to LANEFOLLOW; add forward speed; ax/ay zero (smoke).
        speed_mps = float(input_data["speed"][1].get("speed", 0.0))
        status = torch.tensor(
            [list(cmd_to_one_hot(4)) + [speed_mps, 0.0, 0.0, 0.0]],
            device=self.device, dtype=torch.float32,
        )                                                          # (1, 8)

        # 3b. Seg conditioning (only when needed)
        if self.condition in _NEEDS_SEG:
            seg = seg_triplet_to_model_tensor(
                input_data["seg_front_left"][1],
                input_data["seg_front"][1],
                input_data["seg_front_right"][1],
                device=self.device,
            )                                                          # (1, 256, 1024) long
            if self.step == 0:
                u, c = torch.unique(seg, return_counts=True)
                pct = (c.float() / c.sum() * 100).cpu().numpy()
                print(f"[run_step] seg classes (count%): "
                      f"{dict(zip(u.cpu().tolist(), [f'{p:.1f}' for p in pct]))}",
                      flush=True)
        else:
            seg = None

        # 3c. Flow conditioning (only when needed)
        if self.condition in _NEEDS_FLOW:
            if self.cam_actors is None:
                self._resolve_world_actors()
            # Snapshot current world state. depth_bgra_dict comes straight from
            # the depth sensors (CARLA returns BGRA at full 24-bit precision —
            # flow_pipeline quantizes to uint8 meters internally).
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # type: ignore
            world = CarlaDataProvider.get_world()
            depth_bgra = {
                "front":       input_data["depth_front"][1],
                "front_left":  input_data["depth_front_left"][1],
                "front_right": input_data["depth_front_right"][1],
            }
            cur_flow_state = snapshot_world_state(
                world=world, ego_actor=self.ego_actor,
                depth_bgra_dict=depth_bgra, cam_actor_dict=self.cam_actors,
            )
            if self.prev_flow_state is None:
                # First tick — no previous frame, zero flow
                flow_in = torch.zeros(1, 2, TARGET_H, TARGET_W,
                                       device=self.device, dtype=torch.float16)
                if self.step == 0:
                    print(f"[flow] first tick: zero flow ({len(cur_flow_state['actors'])} actors snapped)",
                          flush=True)
            else:
                flow_per_cam = {}
                for cam in ("front", "front_left", "front_right"):
                    flow_per_cam[cam] = compute_flow_one_cam(
                        self.prev_flow_state, cur_flow_state, cam, self.device,
                        uv_grid=self._flow_uv_grid,
                        R_c2p=self._flow_R_c2p, R_p2c=self._flow_R_p2c,
                    ).to(torch.float16).cpu().numpy()                # (2, 540, 960)
                # stitch_flow expects 3 (2, 540, 960) numpy arrays, returns (2, 256, 1024) fp16
                stitched_flow = stitch_flow(
                    flow_per_cam["front_left"],
                    flow_per_cam["front"],
                    flow_per_cam["front_right"],
                )                                                     # (2, 256, 1024) fp16
                flow_in = stitched_flow.unsqueeze(0).to(self.device, non_blocking=True)
                if self.step % 100 == 0:
                    mag = torch.linalg.norm(flow_in[0].float(), dim=0)
                    nz = (mag > 0.5).float().mean().item() * 100
                    print(f"[flow] step {self.step}: nz_pct={nz:.2f}% mag_max={mag.max().item():.1f}px "
                          f"({len(cur_flow_state['actors'])} actors)", flush=True)
            self.prev_flow_state = cur_flow_state
        else:
            flow_in = None

        # 4. Forward — batched K-sample DDIM with best-trajectory selection.
        # Phase 5c.1.6 diagnosis: 72% of single-sample trajectories are degenerate
        # (wp7.x < 5m) for near-stationary input. Sampling K times and picking the
        # most-forward trajectory drops the effective degenerate rate sharply.
        # Looped K=3 took ~41ms (overrunning the 50ms tick budget). Batching the
        # K samples into one forward call shares the backbone activations and
        # reduces wall-time vs the loop. Lidar/status are repeated across the batch.
        K = int(self.cfg.get("num_samples", 3))
        t_inf_start = time.time()
        with torch.inference_mode():
            rgb_b    = rgb.expand(K, -1, -1, -1).contiguous()           # (K, 3, 256, 1024)
            lidar_b  = self._zero_lidar.expand(K, -1, -1, -1).contiguous()
            status_b = status.expand(K, -1).contiguous()                # (K, 8)
            extra = {}
            if seg is not None:
                extra["seg"] = seg.expand(K, -1, -1).contiguous()      # (K, 256, 1024) long
            if flow_in is not None:
                extra["flow"] = flow_in.expand(K, -1, -1, -1).contiguous()   # (K, 2, 256, 1024) fp16
            out = self.model(rgb_b, lidar_b, status_b, **extra)
        all_trajs_t = out["trajectory"]                                # (K, 8, 3)
        t_inf = time.time() - t_inf_start

        wp7_x = all_trajs_t[:, -1, 0]                                  # (K,)
        wp7_y = all_trajs_t[:, -1, 1]
        nondegen_mask = wp7_x > 5.0
        if nondegen_mask.any():
            # Among non-degenerate samples, pick the one with smallest |wp7.y|
            # (straightest forward trajectory). Phase 5c.1.6 diagnosis showed the
            # model has a small leftward bias on Town01 wp7.y predictions which
            # accumulates over 30m to a 6.5m lateral drift → building collision.
            # Selecting on |y| favours the most-centered sample of the K-batch.
            score = torch.where(nondegen_mask,
                                 -torch.abs(wp7_y),                    # higher = better (less |y|)
                                 torch.full_like(wp7_y, -1e9))
            best_idx = int(torch.argmax(score).item())
            traj = all_trajs_t[best_idx].cpu().numpy()
            sel_score = float(score[best_idx].item())
            n_degen = int((~nondegen_mask).sum().item())
        else:
            traj = all_trajs_t.mean(dim=0).cpu().numpy()
            best_idx = -1
            sel_score = float("-inf")
            n_degen = K
        self.degenerate_count += n_degen

        # Hold filter as a backstop for the rare case all K samples are degenerate.
        traj_for_ctl = traj
        if traj[-1, 0] < 5.0:
            if self.last_good_traj is not None:
                traj_for_ctl = self.last_good_traj
        else:
            self.last_good_traj = traj.copy()

        # 5. Trajectory → control
        throttle, brake, steer, target_speed = self._traj_to_control(traj_for_ctl, speed_mps)

        # 6. Telemetry + video
        if self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.video_writer = cv2.VideoWriter(
                str(self.video_path), fourcc, self.cfg["video_fps"],
                (self.cfg["video_width"], self.cfg["video_height"]),
            )
        # OpenCV expects BGR for video write; convert back
        self.video_writer.write(cv2.cvtColor(stitched, cv2.COLOR_RGB2BGR))

        t_tick = time.time() - t_tick_start
        self.tick_times.append(t_tick)
        self._log({
            "step": self.step, "t_sim": float(timestamp),
            "speed_mps": speed_mps, "target_speed_mps": float(target_speed),
            "throttle": float(throttle), "brake": float(brake), "steer": float(steer),
            "wp0": traj[0].tolist(), "wp4": traj[4].tolist(), "wp7": traj[7].tolist(),
            "t_inf_ms": t_inf * 1e3, "t_tick_ms": t_tick * 1e3,
        })
        if self.step % 20 == 0:
            held = "[held]" if traj_for_ctl is not traj else ""
            print(f"[step {self.step:4d}] sim={timestamp:6.2f}s  "
                  f"speed={speed_mps:5.2f}→{target_speed:5.2f}  "
                  f"th={throttle:.2f} br={brake:.2f} st={steer:+.2f}  "
                  f"inf={t_inf*1e3:5.1f}ms  tick={t_tick*1e3:5.1f}ms  "
                  f"wp0=({traj[0,0]:+.2f},{traj[0,1]:+.2f}) wp7=({traj[7,0]:+.2f},{traj[7,1]:+.2f}) "
                  f"deg={self.degenerate_count} {held}",
                  flush=True)

        ctl = carla.VehicleControl()
        ctl.throttle = float(np.clip(throttle, 0.0, 1.0))
        ctl.brake    = float(np.clip(brake, 0.0, 1.0))
        ctl.steer    = float(np.clip(steer, -1.0, 1.0))
        ctl.hand_brake = False
        ctl.reverse  = False

        # Phase 5d.1 — keyframe save (every keyframe_every ticks). Only fires
        # on full-compute ticks (skip-1 fast path returns earlier).
        if self._is_keyframe():
            try:
                self._save_keyframe(
                    rgb_uint8=stitched, seg_long=seg, flow_in=flow_in,
                    all_trajs=all_trajs_t, best_idx=best_idx,
                    sel_score=sel_score,
                    speed_mps=speed_mps, target_speed=target_speed,
                    throttle=float(ctl.throttle), brake=float(ctl.brake),
                    steer=float(ctl.steer), sim_time=float(timestamp),
                )
            except Exception as e:
                print(f"[keyframe] save failed at step {self.step}: {type(e).__name__}: {e}",
                      flush=True)

        # Cache for 10 Hz fast-path on the next tick(s)
        self._last_control = ctl
        return ctl

    # ── trajectory → control ─────────────────────────────────────────────────
    def _traj_to_control(self, traj: np.ndarray, speed_mps: float):
        """
        traj: (8, 3) ego-frame waypoints at +0.5s strides.
              col 0 = x_forward (m), col 1 = y_left (m), col 2 = dtheta (rad)
        Returns (throttle, brake, steer, target_speed).

        Lateral: pure-pursuit on the first waypoint past `lookahead_m` (or last wp).
        Longitudinal: P-control toward distance(wp0, wp1)/0.5s, capped at max.
        """
        cfg = self.cfg
        Ld = float(cfg["steer"]["lookahead_m"])
        L  = float(cfg["steer"]["wheelbase_m"])

        # Choose lookahead point: first waypoint with |wp.x| >= Ld, else last
        chosen = None
        for i in range(traj.shape[0]):
            wx, wy = float(traj[i, 0]), float(traj[i, 1])
            if math.hypot(wx, wy) >= Ld:
                chosen = (wx, wy)
                break
        if chosen is None:
            chosen = (float(traj[-1, 0]), float(traj[-1, 1]))
        wx, wy = chosen
        d = max(math.hypot(wx, wy), 1e-3)
        # Pure-pursuit steer = atan2(2 L sin(α), Ld_actual). α = angle to lookahead pt.
        alpha = math.atan2(wy, wx)
        steer_rad = math.atan2(2.0 * L * math.sin(alpha), d)
        # Convert steering angle (rad) to CARLA steer ∈ [-1, 1]
        # CARLA max steering ≈ 70° = 1.22 rad → divide by ~1.0 rad for unit scale.
        raw_steer = float(np.clip(steer_rad / 1.0,
                                   -cfg["steer"]["steer_clip"],
                                    cfg["steer"]["steer_clip"]))
        # Low-pass filter to suppress tick-to-tick jitter from DDIM stochasticity.
        # alpha=0.3 → effective time constant ~0.165s at 20Hz; tame enough to
        # absorb single-tick noise but fast enough for genuine maneuvers.
        steer_alpha = float(cfg["steer"].get("smooth_alpha", 0.3))
        steer = steer_alpha * raw_steer + (1.0 - steer_alpha) * self.last_steer
        self.last_steer = steer

        # Target speed from the final waypoint's implied average speed:
        # |wp_final| / (N_waypoints * dt) ≈ commanded mean speed over the horizon.
        # Using wp0 alone is unstable for a stationary car: wp0 ≈ 0 → target ≈ 0
        # → brake-then-coast oscillation that prevents the car from ever building
        # speed. wp_final captures the model's plan over the whole 4 s horizon.
        N = traj.shape[0]                                      # 8
        wp_final = traj[-1, :2]
        speed_from_horizon = float(np.linalg.norm(wp_final)) / (N * WAYPOINT_DT_S)
        target_speed = float(np.clip(speed_from_horizon,
                                      cfg["target_speed_min_mps"],
                                      cfg["target_speed_max_mps"]))

        # If model's whole horizon collapses near origin, it really does want to stop
        if speed_from_horizon < cfg["brake_threshold_mps"]:
            target_speed = 0.0

        # Simple P controller
        err = target_speed - speed_mps
        Kp = float(cfg["speed_pid"]["Kp"])
        u = Kp * err
        if u >= 0:
            throttle, brake = float(np.clip(u, 0.0, 1.0)), 0.0
        else:
            throttle, brake = 0.0, float(np.clip(-u, 0.0, 1.0))
        return throttle, brake, steer, target_speed

    # ── log + cleanup ────────────────────────────────────────────────────────
    def _log(self, rec: dict):
        import json
        if self.tele_fp:
            self.tele_fp.write(json.dumps(rec) + "\n")
            self.tele_fp.flush()

    def destroy(self):
        # destroy() can be invoked even when setup() raised — use getattr defensively.
        if getattr(self, "video_writer", None) is not None:
            self.video_writer.release()
        if getattr(self, "tele_fp", None) is not None:
            self.tele_fp.close()
        # Quick timing summary for the smoke report
        tt = getattr(self, "tick_times", None)
        if tt:
            arr = np.array(tt)
            print(f"[destroy] ticks={len(arr)}  "
                  f"tick_ms mean={arr.mean()*1e3:.1f} p50={np.median(arr)*1e3:.1f} "
                  f"p99={np.quantile(arr, 0.99)*1e3:.1f} max={arr.max()*1e3:.1f}",
                  flush=True)
