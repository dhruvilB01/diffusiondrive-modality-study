"""Training script for the three DiffusionDrive ablation conditions.

Usage:
    python code/train.py --condition rgb|seg|flow --seed N --run-name <str>
                         [--max-steps 40000]
                         [--subset-train N --subset-val N]   # for smoke tests

Behaviour notes:
  - Frozen-backbone fine-tuning. Only the trajectory head + fusion modules train.
  - Winner-take-all L2: DiffusionDrive returns a single (B, 8, 3) trajectory in
    test mode; we regress that directly against GT.
  - Plateau-based stopping: window of last K=10 val losses; stop when
    (max-min)/mean < 0.01 AND step >= min_steps.
  - Checkpoint every validation; keep last 3 + best.
  - SIGTERM-safe: a handler saves a final checkpoint and uploads wandb.
  - HPC safety: thread caps applied via env + cv2/torch BEFORE any tensor work,
    RSS logged periodically and aborts if > 20 GB.

The condition flag accepts:
  rgb        — baseline (no fusion)
  seg        — SegFiLM (production +Seg)
  flow       — Stage 1 sigmoid-attention flow (NOT the production +Flow)
  flowspade  — production +Flow (FlowSPADE)
  segspade   — sensitivity-check seg variant

The production runs reported in the paper are: rgb, seg, flowspade.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from collections import deque
from pathlib import Path

# cv2/torch MUST be initialised with single-threaded / small-threaded defaults
# BEFORE any tensor work. Apply caps immediately.
import cv2
cv2.setNumThreads(1)
import torch
torch.set_num_threads(2)

import numpy as np
import psutil
import wandb
from torch.utils.data import DataLoader

# Make `code/` importable when run as `python code/train.py`.
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from code.conditioning import build_model
from code.data.bench2drive_dataset import build_datasets
from code.paths import CKPT_ROOT, REPO_ROOT


SPLITS_JSON   = str(REPO_ROOT / "data" / "splits.json")
LR            = 1e-4
VAL_EVERY     = 500
WINDOW_K      = 10
PLATEAU_THR   = 0.01
MIN_STEPS     = 5000
MAX_STEPS_DEFAULT = 40000
RSS_ABORT_GB  = 20.0
LOG_EVERY     = 25
KEEP_LAST_N   = 3

_graceful_exit = False


def on_sigterm(signum, frame):
    global _graceful_exit
    _graceful_exit = True
    print(f"[signal] received {signum}, will exit after current step", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True,
                   choices=["rgb", "seg", "segspade", "flow", "flowspade"])
    p.add_argument("--flow-source", default="raw_searaft",
                   choices=["raw_searaft", "gt_dynamic"],
                   help="flow dataset source (only meaningful with --condition flow/flowspade)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--splits-json", type=str, default=SPLITS_JSON)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS_DEFAULT)
    p.add_argument("--subset-train", type=int, default=0)
    p.add_argument("--subset-val", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=3)
    p.add_argument("--val-every", type=int, default=VAL_EVERY)
    p.add_argument("--min-steps", type=int, default=MIN_STEPS)
    p.add_argument("--val-subset", type=int, default=256,
                   help="max val samples for in-training val; 0 = full val set")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random; random.seed(seed)


def startup_audit():
    print(f"hostname           : {socket.gethostname()}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
    print(f"torch.cuda.device_count: {torch.cuda.device_count()}")
    if torch.cuda.device_count():
        print(f"GPU                : {torch.cuda.get_device_name(0)}")
    print(f"Thread caps        : cv2={cv2.getNumThreads()}  torch={torch.get_num_threads()}")
    rss = psutil.Process().memory_info().rss / (1024**3)
    print(f"Baseline RSS       : {rss:.2f} GB")


def save_checkpoint(model, optimizer, step, val_loss, ckpt_dir: Path, tag: str):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"ckpt_{tag}.pt"
    torch.save({
        "step": step,
        "val_loss": val_loss,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    return path


def prune_old_checkpoints(ckpt_dir: Path, keep_last_n: int):
    step_ckpts = sorted(ckpt_dir.glob("ckpt_step*.pt"))
    if len(step_ckpts) > keep_last_n:
        for p in step_ckpts[:-keep_last_n]:
            p.unlink(missing_ok=True)


def _forward(model, batch, device, targets=None):
    """Unified forward returning V2TransfuserModel's full output dict.

    Supply targets={"trajectory": gt} during training so the head dispatches to
    forward_train (returns 'trajectory_loss'). Supply targets=None and put the
    head in eval mode during validation so forward_test (DDIM inference)
    produces a deterministic 'trajectory' for L2 scoring.
    """
    rgb = batch["rgb"].to(device, non_blocking=True)
    lidar = batch["lidar"].to(device, non_blocking=True)
    status = batch["status"].to(device, non_blocking=True)
    kwargs = {}
    if "seg" in batch:  kwargs["seg"]  = batch["seg"].to(device, non_blocking=True)
    if "flow" in batch: kwargs["flow"] = batch["flow"].to(device, non_blocking=True)
    return model(rgb, lidar, status, targets=targets, **kwargs)


def validate(model, val_loader, device, max_val_samples: int = None) -> dict:
    head_was_training = model.diffdrive._trajectory_head.training
    model.diffdrive._trajectory_head.eval()
    total_l2 = 0.0
    per_pose_l2 = torch.zeros(8, device=device)
    per_dim_l2  = torch.zeros(3, device=device)
    n = 0
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for batch in val_loader:
                if max_val_samples is not None and n >= max_val_samples:
                    break
                out = _forward(model, batch, device, targets=None)
                pred = out["trajectory"]
                gt = batch["gt_traj"].to(device)
                diff = pred - gt
                l2_per_sample = diff.pow(2).sum(dim=-1).sqrt()
                total_l2 += l2_per_sample.mean(dim=-1).sum().item()
                per_pose_l2 += l2_per_sample.sum(dim=0)
                per_dim_l2  += diff.abs().sum(dim=(0, 1))
                n += pred.shape[0]
    finally:
        if head_was_training:
            model.diffdrive._trajectory_head.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "val/l2_mean": total_l2 / max(n, 1),
        "val/l2_per_pose_mean_final": (per_pose_l2 / max(n, 1))[-1].item(),
        "val/l2_per_pose_mean_first": (per_pose_l2 / max(n, 1))[0].item(),
        "val/samples":    n,
        "val/elapsed_s":  elapsed,
    }


def _worker_init(worker_id: int):
    """Cap thread pools so N_workers x OpenCV's default pool doesn't exceed CPU allocation."""
    import cv2 as _cv2; _cv2.setNumThreads(0)
    import torch as _t; _t.set_num_threads(1)


def main():
    args = parse_args()
    set_seed(args.seed)
    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT,  on_sigterm)

    startup_audit()
    print(f"Condition: {args.condition}  Seed: {args.seed}  RunName: {args.run_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    train_ds, val_ds = build_datasets(
        args.condition, args.splits_json,
        subset_train=args.subset_train, subset_val=args.subset_val,
        flow_source=args.flow_source,
    )
    print(f"Dataset sizes   : train={len(train_ds)}  val={len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=(args.num_workers > 0),
                              worker_init_fn=_worker_init)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False,
                              persistent_workers=(args.num_workers > 0),
                              worker_init_fn=_worker_init)

    # Model
    model = build_model(args.condition).to(device)
    print(f"Trainable params: {model.trainable_param_count():,}")

    with open(args.splits_json) as fh:
        splits_meta = json.load(fh)

    wandb.init(
        project="diffdrive-ablation",
        name=args.run_name,
        mode=args.wandb_mode,
        tags=[f"condition:{args.condition}", f"seed:{args.seed}",
              "backbone:diffdrive-r34", "data:bench2drive"],
        config={
            "condition": args.condition, "seed": args.seed, "lr": LR,
            "batch_size": args.batch_size, "val_every": args.val_every,
            "window_k": WINDOW_K, "plateau_threshold": PLATEAU_THR,
            "min_steps": args.min_steps, "max_steps": args.max_steps,
            "trainable_params": model.trainable_param_count(),
            "splits_summary": splits_meta.get("summary", {}),
            "flow_source": args.flow_source,
            "node": socket.gethostname(),
        },
    )

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=LR, weight_decay=1e-4)

    ckpt_dir = CKPT_ROOT() / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    best_val = float("inf")
    val_window = deque(maxlen=WINDOW_K)
    t_last_log = time.perf_counter()
    steps_at_last_log = 0
    train_iter = iter(train_loader)

    print(f"Entering train loop. val_every={args.val_every}  min_steps={args.min_steps}  max_steps={args.max_steps}")
    while step < args.max_steps and not _graceful_exit:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        gt = batch["gt_traj"].to(device, non_blocking=True)
        out = _forward(model, batch, device, targets={"trajectory": gt})
        loss = out["trajectory_loss"]

        optim.zero_grad(set_to_none=True)
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=10.0,
        ).item()
        optim.step()

        step += 1
        wandb.log({"train/loss": loss.item(), "train/grad_norm": total_norm,
                   "train/lr": LR}, step=step)

        if step % LOG_EVERY == 0:
            now = time.perf_counter()
            sps = (step - steps_at_last_log) / max(now - t_last_log, 1e-6)
            rss_gb = psutil.Process().memory_info().rss / (1024**3)
            gpu_mb = ((torch.cuda.max_memory_allocated() / (1024**2))
                      if torch.cuda.is_available() else 0.0)
            wandb.log({"sys/rss_gb": rss_gb, "sys/gpu_peak_mb": gpu_mb,
                       "sys/steps_per_sec": sps}, step=step)
            print(f"step {step:6d} | loss {loss.item():.4f} | gnorm {total_norm:.2f} | "
                  f"sps {sps:5.2f} | rss {rss_gb:.2f} GB | gpu {gpu_mb:.0f} MB", flush=True)
            t_last_log = now
            steps_at_last_log = step
            if rss_gb > RSS_ABORT_GB:
                print(f"FATAL: RSS {rss_gb:.2f} GB > {RSS_ABORT_GB} GB — aborting.")
                sys.exit(1)

        if step % args.val_every == 0:
            v = validate(model, val_loader, device,
                         max_val_samples=(args.val_subset or None))
            wandb.log(v, step=step)
            cur = v["val/l2_mean"]
            val_window.append(cur)
            save_checkpoint(model, optim, step, cur, ckpt_dir, tag=f"step{step:06d}")
            prune_old_checkpoints(ckpt_dir, KEEP_LAST_N)
            if cur < best_val:
                best_val = cur
                save_checkpoint(model, optim, step, cur, ckpt_dir, tag="best")
                wandb.log({"val/best_l2": best_val}, step=step)
            if len(val_window) == WINDOW_K and step >= args.min_steps:
                vmax, vmin = max(val_window), min(val_window)
                vmean = sum(val_window) / len(val_window)
                spread = (vmax - vmin) / max(vmean, 1e-8)
                print(f"[plateau] window spread = {spread:.5f}  (threshold {PLATEAU_THR})")
                if spread < PLATEAU_THR:
                    print(f"[plateau] DETECTED — stopping at step {step}")
                    break

    save_checkpoint(model, optim, step, best_val, ckpt_dir, tag="final")
    wandb.log({"final/step": step, "final/best_val_l2": best_val})
    wandb.finish()
    print(f"DONE step={step}  best_val_l2={best_val:.4f}")


if __name__ == "__main__":
    main()
