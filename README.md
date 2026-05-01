# DiffusionDrive Conditioning Ablation

What is the marginal contribution of semantic segmentation vs optical flow as
auxiliary inputs to a diffusion-based driving model? This repository contains
the code and data for a controlled ablation study answering that question.

Class project, Boston University ME 740, Spring 2026 (Dhruvil Borda).

## Headline result

![V1 — headline ADE bars](figures/V1_headline_bars.png)

On 32,945 held-out predictions across 32 CARLA routes:

- **RGB baseline**: ADE = 7.47 m
- **+Seg (SegFiLM)**: ADE = 6.65 m  (-11%, p < 0.001)
- **+Flow (FlowSPADE)**: ADE = 6.25 m  (-16%, p < 0.001)

Both auxiliary signals reduce trajectory error significantly. Flow's advantage
is largest at the near-horizon (Cohen's d = 0.41 at 0.5 s) and on long
Leaderboard 2.0 routes (1.6 m gap over RGB). Per-route effect sizes are
small-to-medium; conditioning helps most frames a little, not a few frames a lot.

Three additional figures unpack the result:

- [V2 — per-horizon L2](figures/V2_horizon_lines.png): conditioning helps most at near horizon.
- [V3 — per-source ADE](figures/V3_per_source_bars.png): the +Flow advantage is largest on Leaderboard 2 long routes.
- [V4 — improvement histogram](figures/V4_improvement_histogram.png): both conditions help a slim majority of frames.
- [V5 — qualitative case study](figures/V5_panels.png): a Leaderboard 2 night-highway tick where RGB drifts ~13 m and +Flow recovers.

## Repository layout

```
me740_release/
  code/
    train.py                  # training driver for the three production runs
    eval_open_loop.py         # produces per-tick ADE; reads checkpoints, writes CSVs
    paths.py                  # env-var-based path resolution
    conditioning/             # SegFiLM, FlowSPADE, SegSPADE module definitions
    agents/                   # CARLA closed-loop agent + live seg/flow pipelines
    data/                     # Bench2Drive (training) and CARLA-eval data classes
    utils/                    # 3-camera stitching, flow synthesis helpers, seg LUT
    analysis/                 # ADE, paired Wilcoxon, figure renderers
  configs/                    # one YAML per production run (rgb / seg / flow)
  data/                       # rolled-up CSVs the figures and stats are computed from
  figures/                    # the 5 figures used in the paper
  videos/                     # README only — videos hosted on Google Drive
  requirements.txt
  LICENSE
```

## Reproducing the figures

The four rolled-up CSVs in `data/` contain everything needed to reproduce
every figure and statistical claim in the paper. From a fresh clone:

```bash
pip install -r requirements.txt
python -m code.analysis.make_figures      --data-dir data/ --out figures/
python -m code.analysis.statistical_tests --data-dir data/
```

This reproduces V1-V4 and prints all paired Wilcoxon p-values + Cohen's d in
under one minute on any laptop.

V5 (the qualitative case study) is shipped pre-rendered. Re-rendering it
requires the per-tick interpretability NPZs from the eval driver, which are
not in this repo (~30 GB).

## Reproducing training and evaluation

Training and evaluation require:

- Bench2Drive `Extracted/` corpus (~50 GB)
- CARLA Leaderboard 2.0 evaluation routes
- 1x NVIDIA L40S or equivalent
- DiffusionDrive `diffusiondrive_navsim_88p1_PDMS` checkpoint (Liao et al. 2025)
- The DiffusionDrive python source tree, cloned separately

Set the following environment variables before running `code/train.py` or
`code/eval_open_loop.py`:

```bash
export DIFFUSIONDRIVE_DIR=/path/to/diffusiondrive_pretrained   # holds the checkpoint
export DIFFUSIONDRIVE_SRC=/path/to/DiffusionDrive              # cloned source tree
export BENCH2DRIVE_EXTRACTED=/path/to/Bench2Drive/Extracted
export FLOW_ROOT_RAW=/path/to/OpticalFlow-SEARAFT
export FLOW_ROOT_GT=/path/to/OpticalFlow-GT-DYNAMIC
export CKPT_ROOT=/path/to/checkpoints
export EXPERT_DATA_ROOT=/path/to/expert_data       # eval-side per-tick NPZs
```

Each of the three production runs takes ~8 hours of training compute. The
production configs in `configs/` reference the trained checkpoint paths via
`${CKPT_ROOT}` — substitute your own.

## Videos

Demo and interpretability videos (~400 MB total) are hosted on Google Drive.
See [`videos/README.md`](videos/README.md) for the link and contents list.

## Citation and contact

This study fine-tunes the DiffusionDrive backbone from:

```
@article{liao2025diffusiondrive,
  title   = {DiffusionDrive: Truncated Diffusion Model for End-to-End Autonomous Driving},
  author  = {Liao, Bencheng and Chen, Shaoyu and Yin, Haoran and Jiang, Bo and Wang, Cheng and
             Yan, Sixu and Zhang, Xinbang and Li, Xiangyu and Zhang, Ying and Zhang, Qian and
             Wang, Xinggang},
  journal = {CVPR},
  year    = {2025}
}
```

For questions, open an issue on this repository.

## License

MIT (see `LICENSE`). Conditioning module and ablation code by Dhruvil Borda
(2026). The DiffusionDrive backbone, NAVSIM transfuser model, and pretrained
weights are property of their respective authors and are used here under
their original licences (Apache 2.0 / CC-BY-NC).
