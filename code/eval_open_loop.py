"""Open-loop eval driver — produces the per-tick metrics used for ADE.

For each (model_condition, route, tick) it runs the model exactly the way the
closed-loop campaign did and compares its predicted 8-waypoint trajectory to
the PDM-Lite expert's achieved-future trajectory ground truth.

Inputs (collected by the expert collector — not in this repo):
  expert_data_root/<route>/frames/<tick:05d>.npz
  expert_data_root/<route>/gt_trajectories.npz
  configs/<condition>.yaml                       # ckpt_path + DDIM config

Outputs:
  open_loop_eval_root/<condition>/<route>/metrics.csv          one row per tick
  open_loop_eval_root/<condition>/<route>/interpretability/<tick:05d>.npz
                                                                per-tick captures

Sampling protocol (matches the closed-loop agent):
  * K=3 batched DDIM
  * Selection: among non-degenerate samples (wp7.x > 5.0), pick min |wp7.y|;
               if all are degenerate, take the K-mean.
  * RNG seeded once per route start.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from code.conditioning import (
    RGBOnlyModel, SegFiLMModel, SegSPADE, FlowAttnModel, FlowSPADE,
)
from code.data.bench2drive_dataset import LIDAR_H, LIDAR_W
from code.paths import EXPERT_DATA_ROOT, REPO_ROOT


_MODEL_CLASS = {
    "rgb":       RGBOnlyModel,
    "seg":       SegFiLMModel,
    "segspade":  SegSPADE,
    "flow":      FlowAttnModel,
    "flowspade": FlowSPADE,
}
_COND_ALIAS = {"segfilm": "seg"}
_NEEDS_SEG  = {"seg", "segspade"}
_NEEDS_FLOW = {"flow", "flowspade"}

_CONFIG_DIR = REPO_ROOT / "configs"
_DEFAULT_OUT = REPO_ROOT / "open_loop_eval"


def cmd_lanefollow_one_hot() -> np.ndarray:
    one_hot = np.zeros(4, dtype=np.float32)
    one_hot[3] = 1.0  # LANEFOLLOW (cmd 4)
    return one_hot


def load_config(condition: str) -> dict:
    cfg_name = "seg_film" if condition == "seg" else (
        "flow_spade" if condition == "flowspade" else condition)
    p = _CONFIG_DIR / f"{cfg_name}.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def load_model(condition: str, device: torch.device):
    if condition not in _MODEL_CLASS:
        raise ValueError(f"unknown condition {condition!r}")
    cfg = load_config(condition)
    model = _MODEL_CLASS[condition]()
    ckpt_path = cfg["ckpt_path"]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model.to(device).eval()
    model.diffdrive._trajectory_head.eval()
    print(f"[load] {condition}  ckpt={Path(ckpt_path).name}  "
          f"step={ck.get('step')}  val_loss={ck.get('val_loss')}", flush=True)
    return model, cfg


class HookCaptures:
    """Hook bag for layer2 + condition-specific gamma/beta captures."""

    def __init__(self, model, condition: str):
        self.condition = condition
        self.layer2 = None
        self.film_gb = None
        self.spade_g = None
        self.spade_b = None

        layer2 = model.diffdrive._backbone.image_encoder.layer2
        layer2.register_forward_hook(self._hk_layer2)
        if condition == "seg":
            model.film_conv2.register_forward_hook(self._hk_film)
        if condition in ("segspade", "flowspade"):
            model.spade.gamma_head.register_forward_hook(self._hk_spade_g)
            model.spade.beta_head.register_forward_hook(self._hk_spade_b)

    def _hk_layer2(self, _m, _i, out): self.layer2 = out.detach()
    def _hk_film(self, _m, _i, out):   self.film_gb = out.detach()
    def _hk_spade_g(self, _m, _i, out): self.spade_g = out.detach()
    def _hk_spade_b(self, _m, _i, out): self.spade_b = out.detach()

    def reset(self):
        self.layer2 = None; self.film_gb = None
        self.spade_g = None; self.spade_b = None


def select_traj(all_trajs: torch.Tensor):
    """Mirror closed-loop K-sample selection."""
    wp7_x = all_trajs[:, -1, 0]
    wp7_y = all_trajs[:, -1, 1]
    nondegen = wp7_x > 5.0
    if nondegen.any():
        score = torch.where(nondegen, -torch.abs(wp7_y),
                            torch.full_like(wp7_y, -1e9))
        best_idx = int(torch.argmax(score).item())
        traj = all_trajs[best_idx].cpu().numpy()
        sel_score = float(score[best_idx].item())
        n_degen = int((~nondegen).sum().item())
    else:
        traj = all_trajs.mean(dim=0).cpu().numpy()
        best_idx = -1; sel_score = float("-inf")
        n_degen = int(all_trajs.shape[0])
    return traj, best_idx, sel_score, n_degen


def trajectory_category(predicted_traj: np.ndarray) -> str:
    wp7_x = float(predicted_traj[7, 0])
    if wp7_x < 5.0:  return "degenerate"
    if wp7_x < 15.0: return "short"
    return "forward"


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """ADE/FDE on (8, 3); ignore rows with NaN in GT (incomplete-horizon tail)."""
    diff = pred[:, :2] - gt[:, :2]
    valid = ~np.isnan(gt[:, :2]).any(axis=1)
    if not valid.any():
        return {"ADE": float("nan"), "FDE": float("nan"),
                "L2_wp1": float("nan"), "L2_wp4": float("nan"),
                "L2_wp8": float("nan"), "n_valid_wp": 0}
    l2 = np.linalg.norm(diff, axis=1)
    l2_v = l2[valid]
    return {
        "ADE": float(l2_v.mean()),
        "FDE": float(l2_v[-1]) if valid[-1] else float("nan"),
        "L2_wp1": float(l2[0]) if valid[0] else float("nan"),
        "L2_wp4": float(l2[3]) if valid[3] else float("nan"),
        "L2_wp8": float(l2[7]) if valid[7] else float("nan"),
        "n_valid_wp": int(valid.sum()),
    }


def eval_one_route(model, hooks, condition, route_dir, out_dir, device,
                   K: int = 3, skip_existing: bool = True) -> dict:
    metrics_path = out_dir / "metrics.csv"
    interp_dir   = out_dir / "interpretability"
    interp_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted((route_dir / "frames").glob("*.npz"))
    n_frames = len(frame_paths)
    if skip_existing and metrics_path.exists():
        try:
            existing_rows = sum(1 for _ in metrics_path.open()) - 1
        except Exception:
            existing_rows = 0
        if existing_rows >= n_frames:
            return {"route": route_dir.name, "n_ticks": n_frames, "skipped": "exists"}

    gt_path = route_dir / "gt_trajectories.npz"
    if not gt_path.exists():
        return {"route": route_dir.name, "n_ticks": 0, "skipped": "no_gt"}
    gt = np.load(gt_path)
    gt_traj  = gt["gt_traj_ego"]
    incomplete = gt["incomplete_horizon"]; stationary = gt["stationary"]
    has_walker = gt["has_walker"]; has_close_vehicle = gt["has_close_vehicle"]
    motion_mag = gt["motion_magnitude"]; flow_nz_pct = gt["flow_nz_pct"]
    pose_speed = gt["pose_speed"]; sim_time = gt["sim_time_s"]
    scenario_phase = gt["scenario_phase"]
    expert_throttle_arr = gt["expert_throttle"]
    expert_brake_arr    = gt["expert_brake"]
    expert_steer_arr    = gt["expert_steer"]

    n = min(n_frames, gt_traj.shape[0])
    zero_lidar = torch.zeros(K, 1, LIDAR_H, LIDAR_W, device=device, dtype=torch.float32)

    header = [
        "tick", "sim_time_s",
        "ADE", "FDE", "L2_wp1", "L2_wp4", "L2_wp8", "n_valid_wp",
        "pred_wp7_x", "pred_wp7_y", "pred_wp7_dth",
        "gt_wp7_x", "gt_wp7_y",
        "trajectory_category",
        "k_sample_diversity", "selection_score", "best_idx", "n_degen",
        "t_inf_ms",
        "incomplete_horizon", "stationary",
        "has_walker", "has_close_vehicle",
        "motion_magnitude", "flow_nz_pct",
        "pose_speed", "expert_throttle", "expert_brake", "expert_steer",
        "scenario_phase",
    ]
    f_csv = open(metrics_path, "w", newline="")
    w = csv.writer(f_csv); w.writerow(header)

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    t_route_start = time.time()
    for t in range(n):
        d = np.load(frame_paths[t])
        rgb_np = d["rgb_stitched"]
        speed_mps = float(d["speed_mps"])

        rgb = (torch.from_numpy(rgb_np).permute(2, 0, 1).float() / 255.0
              ).unsqueeze(0).to(device, non_blocking=True)
        rgb_b = rgb.expand(K, -1, -1, -1).contiguous()

        status_np = np.concatenate([cmd_lanefollow_one_hot(),
                                     np.array([speed_mps, 0.0, 0.0, 0.0],
                                              dtype=np.float32)])
        status = torch.from_numpy(status_np).to(device).unsqueeze(0)
        status_b = status.expand(K, -1).contiguous()

        extra = {}
        if condition in _NEEDS_SEG:
            seg = torch.from_numpy(d["seg_stitched"].astype(np.int64)).unsqueeze(0).to(device)
            extra["seg"] = seg.expand(K, -1, -1).contiguous()
        if condition in _NEEDS_FLOW:
            flow = torch.from_numpy(d["flow_stitched"]).unsqueeze(0).to(device)
            extra["flow"] = flow.expand(K, -1, -1, -1).contiguous()

        hooks.reset()
        t_inf_start = time.time()
        with torch.inference_mode():
            out = model(rgb_b, zero_lidar, status_b, **extra)
        all_trajs = out["trajectory"]
        t_inf_ms = (time.time() - t_inf_start) * 1e3

        traj, best_idx, sel_score, n_degen = select_traj(all_trajs)
        all_trajs_np = all_trajs.cpu().numpy()
        diversity = float(np.linalg.norm(
            all_trajs_np[:, :, :2] - all_trajs_np[:, :, :2].mean(axis=0, keepdims=True),
            axis=2).std())
        m = compute_metrics(traj, gt_traj[t])

        w.writerow([
            t, float(sim_time[t]),
            m["ADE"], m["FDE"], m["L2_wp1"], m["L2_wp4"], m["L2_wp8"], m["n_valid_wp"],
            float(traj[7, 0]), float(traj[7, 1]), float(traj[7, 2]),
            float(gt_traj[t, 7, 0]) if not np.isnan(gt_traj[t, 7, 0]) else "",
            float(gt_traj[t, 7, 1]) if not np.isnan(gt_traj[t, 7, 1]) else "",
            trajectory_category(traj),
            f"{diversity:.4f}", f"{sel_score:.4f}", best_idx, n_degen,
            f"{t_inf_ms:.2f}",
            int(incomplete[t]), int(stationary[t]),
            int(has_walker[t]), int(has_close_vehicle[t]),
            f"{float(motion_mag[t]):.3f}", f"{float(flow_nz_pct[t]):.3f}",
            f"{float(pose_speed[t]):.3f}",
            f"{float(expert_throttle_arr[t]):.4f}",
            f"{float(expert_brake_arr[t]):.4f}",
            f"{float(expert_steer_arr[t]):.4f}",
            str(scenario_phase[t]),
        ])

        save = {"all_k_trajs": all_trajs.to(torch.float16).cpu().numpy()}
        if hooks.layer2 is not None:
            save["layer2_mean"] = hooks.layer2[0].mean(dim=0).to(torch.float16).cpu().numpy()
        if condition == "seg" and hooks.film_gb is not None:
            save["film_gb"] = hooks.film_gb[0].to(torch.float16).cpu().numpy()
        if condition in ("segspade", "flowspade"):
            if hooks.spade_g is not None:
                save["spade_gamma"] = hooks.spade_g[0].to(torch.float16).cpu().numpy()
            if hooks.spade_b is not None:
                save["spade_beta"] = hooks.spade_b[0].to(torch.float16).cpu().numpy()
        np.savez_compressed(interp_dir / f"{t:05d}.npz", **save)

        if (t + 1) % 200 == 0:
            print(f"  [{condition}] {route_dir.name}: tick {t+1}/{n}  "
                  f"ADE={m['ADE']:.2f}  inf={t_inf_ms:.1f}ms", flush=True)

    f_csv.close()
    return {
        "route": route_dir.name,
        "n_ticks": n,
        "wallclock_s": round(time.time() - t_route_start, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert_data_dir", type=Path, default=None,
                    help="defaults to EXPERT_DATA_ROOT env var")
    ap.add_argument("--output_dir", type=Path, default=_DEFAULT_OUT)
    ap.add_argument("--conditions", nargs="+",
                    default=["rgb", "seg", "flowspade"],
                    help="Internal condition keys (use 'seg' not 'segfilm').")
    ap.add_argument("--routes", nargs="*",
                    help="route names to process (defaults to all)")
    ap.add_argument("--max_routes_per_cond", type=int, default=None)
    ap.add_argument("--skip_existing", action="store_true",
                    help="resume protection — skip routes whose metrics.csv is complete")
    args = ap.parse_args()

    if args.expert_data_dir is None:
        args.expert_data_dir = EXPERT_DATA_ROOT()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  conditions={args.conditions}", flush=True)

    args.conditions = [_COND_ALIAS.get(c, c) for c in args.conditions]
    route_names = args.routes or sorted([d.name for d in args.expert_data_dir.iterdir()
                                          if d.is_dir()])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grand_t0 = time.time()
    for cond in args.conditions:
        print(f"\n=== condition: {cond} ===", flush=True)
        model, _cfg = load_model(cond, device)
        hooks = HookCaptures(model, cond)
        cond_out = args.output_dir / cond
        cond_out.mkdir(parents=True, exist_ok=True)

        for i, rn in enumerate(route_names):
            if args.max_routes_per_cond and i >= args.max_routes_per_cond:
                break
            rd = args.expert_data_dir / rn
            out = cond_out / rn
            out.mkdir(parents=True, exist_ok=True)
            try:
                r = eval_one_route(model, hooks, cond, rd, out, device,
                                    K=int(_cfg.get("num_samples", 3)),
                                    skip_existing=args.skip_existing)
                if "skipped" in r:
                    print(f"  [{i+1}/{len(route_names)}] {rn}  SKIP ({r['skipped']})")
                else:
                    print(f"  [{i+1}/{len(route_names)}] {rn}  n={r['n_ticks']}  "
                          f"wall={r['wallclock_s']}s")
            except Exception as e:
                print(f"  [{i+1}/{len(route_names)}] {rn}  ERROR {e!r}")

        del model
        torch.cuda.empty_cache()

    print(f"\nTOTAL wallclock: {time.time()-grand_t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
