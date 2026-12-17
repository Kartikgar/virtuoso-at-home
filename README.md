# Virtuoso-at-Home (Virtuoso-Sharpa 146-DoF Piano)

Replication of the **Virtuoso** (*"Sim-to-Real Piano Playing by Practicing in a Differentiable World Model"*, Rashid et al., 2026) 146-DoF bimanual piano simulation rig and differentiable world-model RL pipeline — implemented in **both** **SuperMimic / Virtuoso (PyTorch)** and **XMimic (JAX/XLA)** on **MuJoCo Warp (`mujoco-warp`)**.

---

## Visual Previews

### Mozart — *Rondo Alla Turca* (K. 331, Mov. 3, 32.0 s, 370 notes, 28 white + black keys)
![Rondo Alla Turca Recital Contact Sheet](docs/rondo_contact_sheet.png)

### *Twinkle Twinkle* (Rousseau Arrangement, 7.85 s, 34 bimanual notes)
![Twinkle Twinkle Recital Contact Sheet](docs/twinkle_contact_sheet.png)

---

## From-Scratch Benchmark: XMimic (JAX/XLA) vs. SuperMimic (PyTorch)

**XMimic (JAX/XLA) trains 4–8× faster from scratch than SuperMimic (PyTorch)** on the exact same 146-DoF `assets/virtuoso_146dof.xml` rig, `DualTianjiArmIK`, 50 Hz control, and `compute_note_f1(threshold=0.5)` on a single NVIDIA RTX PRO 6000 Blackwell GPU.

![From-Scratch Benchmark: XMimic (JAX/XLA) vs. SuperMimic (PyTorch)](docs/benchmark_from_scratch.png)

### 1. *Twinkle Twinkle (Rousseau)* — 100% From Scratch (Fresh World Model, 1 GPU)

393 steps (7.85 s @ 50 Hz), 34 bimanual notes, 15 keys (C3–A5).

| Metric | **XMimic JAX/XLA (Fresh WM)** | SuperMimic PyTorch (Fresh WM `exp8`) | Speedup / Gain |
|---|---|---|---|
| **Raw Physics (2,048 worlds, 50 Hz)** | **`292k env-steps/s`** (`7.01 ms/step`) | `123k env-steps/s` (`16.7 ms/step`) | **2.4× faster** |
| **Training Throughput** | **`2.30 it/s`** (`37.7k sps`, 8 steps/it) | `0.87 it/s` (`28.6k sps`, 16 steps/it) | **2.6–3.6× faster it/s** |
| **Time to Note F1 ≥ 0.50** | **`1.10 min`** pure (`1.30m` total) | `6.69 min` (it 300) | **6.1× faster** |
| **Time to Note F1 ≥ 0.70** | **`1.81 min`** pure (`2.21m` total) | `7.95 min` (it 360) | **4.4× faster** |
| **Time to Note F1 ≥ 0.80** | **`1.99 min`** pure (`2.44m` total) | *(not reached; peaked `0.7897` @ `9.22m`)* | **> 4.8× faster** |
| **Time to Note F1 ≥ 0.85** | **`2.36 min`** pure (`2.90m` total) | *(not reached fresh; `~20+ min` multi-stage)* | **~7–8× faster** |
| **Time to Note F1 ≥ 0.90** | **`4.91 min`** pure (`6.15m` total) | *(not reached)* | **New SOTA** |
| **Peak MJWarp Eval F1** | **`0.9259`** @ `6.00m` pure (`7.54m` total) | `0.7897` @ `9.22m` *(multi-stage: `0.8603`)* | **+0.136 fresh / +0.066 vs multi-stage** |
| **Bit-Det CPU MuJoCo C F1** | **`0.9104`** (`P=0.876, R=0.948, Onset F1=0.689`) | *(multi-stage `exp25`: `0.8456` / `exp21`: `0.8475`)* | **+0.063 F1** |

### 2. Mozart — *Rondo Alla Turca* (K. 331, Mov. 3) — 100% From Scratch (Fresh World Model, 1 GPU)

1,600 steps (32.0 s @ 50 Hz), 370 bimanual notes, 28 white + black keys (A2–C6).

| Metric | **XMimic JAX/XLA (Fresh WM)** | SuperMimic PyTorch (Fresh WM) | Speedup / Gain |
|---|---|---|---|
| **Training Throughput** | **`2.26 it/s`** (`37.1k env-steps/s`) | `~0.85 it/s` | **~2.7× faster it/s** |
| **Time to Note F1 ≥ 0.50** | **`1.43 min`** pure (`2.69m` total) | *(not reached; peaked `0.4410` @ `6.06m`)* | **~4–5× faster** |
| **Time to Note F1 ≥ 0.70** | **`2.18 min`** pure (`4.26m` total) | *(not reached fresh)* | — |
| **Time to Note F1 ≥ 0.80** | **`3.66 min`** pure (`7.42m` total) | *(not reached fresh)* | — |
| **Fresh Peak at ~6 min** | **`0.8371`** @ `5.89m` pure (`0.8331` CPU MuJoCo, `0.766` Onset F1) | `0.4410` @ `6.06m` | **+0.396 F1 ahead at ~6 min!** |
| **After 3m Precision Polish** | **`0.8497`** peak MJWarp (`0.8347` CPU MuJoCo, `5/6` black keys `91–100%`) | — | — |

> **Warm-Start World-Model Reference (PyTorch `wm-rl`)**: Because the Split Robot+Key World Model is **song-agnostic**, warm-starting PyTorch's *Rondo Alla Turca* run from a pre-trained Twinkle World Model (`--warmstart-wm checkpoints_twinkle/best.pt`) reaches `0.8601` in `11.3 min` and **`0.8815` bit-deterministic CPU MuJoCo C Note F1** (`P=0.840, R=0.928, Onset F1=0.734, 26/28 keys`) after a `1.4 min` precision polish (shown as the blue dashed curve in the plot above).

---

## 146-DoF MuJoCo Warp Simulation Rig

- **88-Key Spring-Loaded Piano** (`qpos[0:88]`): Exact RoboPianist geometry (`[0, 0, 0.099]` world base, `[-0.127, 0, 0.02]` backbar), white & black key dimensions, hinge pivots, spring restoring forces, firm key-bed limits, and normalized depression $p_j \in [0, 1]$.
- **Dual 7-DoF Tianji `M6_CCS` Arms** (`qpos[88:95]`, `qpos[117:124]`): Exact link offsets (`0.1745 m`, `0.287 m`, `0.314 m`, `0.101 m`) mounted on Virtuoso's torso pedestal (`[0.5901, 0.0005, -0.7456]`, shoulders at `[0, ±0.037, 0.981 + 0.14]`).
- **Dual 22-DoF Sharpa Wave Hands** (`qpos[95:117]`, `qpos[124:146]`): Official visual STL meshes (`group="1"`, `contype="0"`) paired with fast primitive capsule/box colliders (`group="3"`) and 10 fingertip contact `<site>`s + 2 palm `<site>`s.
- **Batched GPU DLS Differential Arm IK** (`arm_ik.py`): Exact analytic FK & 6×7 geometric Jacobian verified against `mujoco.mj_jacSite` to `< 1e-6` (`3.14e-7 m` pos, `7.77e-7` Jac), mapping 12-D wrist pose deltas to 14-D Tianji arm joint targets with nullspace posture regularization toward `q_arm_home`.

---

## Option A — SuperMimic / Virtuoso (PyTorch)

### 1. Environment Setup & Asset Build

```bash
# Creates Python 3.12 .venv with CUDA PyTorch, MuJoCo, MuJoCo Warp, Warp,
# and shallow-clones Sharpa Wave & Tianji M6_CCS robot assets into third_party/
bash scripts/setup_env.sh
source .venv/bin/activate

# Build the 146-DoF MJCF scene (assets/virtuoso_146dof.xml, assets/meshes/tianji/*.stl,
# and assets/scene_metadata.json)
python -m virtuoso_sharpa.assets.build_scene

# Run full automated test suite (kinematics, IK, MJWarp contacts, music, rewards, WM/BPTT)
pytest tests/
```

### 2. Training (*Twinkle Twinkle* & *Rondo Alla Turca*)

**Train *Twinkle Twinkle* from scratch:**
```bash
python scripts/train.py \
  --song twinkle_twinkle \
  --device cuda:0 \
  --num-envs 2048 \
  --wm-warmup 240 \
  --policy-ema-decay 0.90 \
  --xy-tip-weight -3.0 \
  --target-f1 0.85 \
  --max-minutes 30 \
  --checkpoint-dir checkpoints_twinkle \
  --log-dir logs_twinkle
```

**Train *Rondo Alla Turca* (fresh WM):**
```bash
python scripts/train.py \
  --song rondo_alla_turca \
  --device cuda:0 \
  --num-envs 2048 \
  --wm-warmup 240 \
  --policy-ema-decay 0.90 \
  --xy-tip-weight -4.0 \
  --active-key-boost 2.0 \
  --target-f1 0.85 \
  --max-minutes 30 \
  --checkpoint-dir checkpoints_turca_fresh \
  --log-dir logs_turca_fresh
```

**Train *Rondo Alla Turca* with song-agnostic World-Model warm-start (recommended, reaches F1 > 0.85 in ~11 min):**
```bash
python scripts/train.py \
  --song rondo_alla_turca \
  --device cuda:0 \
  --warmstart-wm checkpoints_twinkle/best.pt \
  --num-envs 2048 \
  --wm-warmup 120 \
  --policy-ema-decay 0.90 \
  --xy-tip-weight -6.0 \
  --active-key-boost 3.0 \
  --policy-lr 2.5e-4 \
  --target-f1 0.88 \
  --checkpoint-dir checkpoints_turca \
  --log-dir logs_turca
```

**Optional fast precision polish (resumed from best checkpoint):**
```bash
python scripts/train.py \
  --song rondo_alla_turca \
  --device cuda:0 \
  --resume checkpoints_turca/best.pt \
  --wrong-key-weight -1.8 \
  --policy-lr 1e-4 \
  --noise-finger 0.02 \
  --noise-palm 0.005 \
  --eval-interval 10 \
  --max-iters 120 \
  --checkpoint-dir checkpoints_turca_polish \
  --log-dir logs_turca_polish
```

### 3. Render HD Recital Video with Synthesized Grand-Piano Audio

```bash
# Twinkle Twinkle (1280x720 @ 50 FPS H.264 + AAC polyphonic grand-piano audio)
python -m virtuoso_sharpa.eval.render_video \
  --song twinkle_twinkle \
  --checkpoint checkpoints_twinkle/best.pt \
  --output outputs/twinkle_recital.mp4 \
  --xml assets/virtuoso_146dof.xml \
  --device cpu

# Rondo Alla Turca (32.0 s HD recital video)
python -m virtuoso_sharpa.eval.render_video \
  --song rondo_alla_turca \
  --checkpoint checkpoints_turca/best.pt \
  --output outputs/rondo_alla_turca_recital.mp4 \
  --xml assets/virtuoso_146dof.xml \
  --device cpu
```

---

## Option B — XMimic (JAX / XLA)

`xmimic_port/` ports XMimic's whole-chunk compiled XLA loop (`donate_argnums=(1,)`), `wp.jax_callable` (`WARP_STAGED` CUDA graph) physics stepping, 4-pass masked `argmin` KeyNetwork top-4 fingertip selection (**424× faster** than `jax.lax.top_k`), hoisted Music-Score Encoder-Decoder policy, batched Newton-Schulz **MuonAdam**, robust cotangent clipping (`pi_gclip=4.0`), and policy weight EMA (`0.95`).

### 1. Isolated JAX Environment Setup

```bash
# Creates isolated Python 3.12 .venv_xmimic with JAX CUDA 12, MuJoCo Warp 4.1,
# Warp 1.20, and clones nico-bohlinger/xmimic + robot assets into third_party/
bash scripts/setup_xmimic.sh

# Ensure 146-DoF scene XML & Tianji STL meshes are built (if not already run in Option A)
.venv_xmimic/bin/python -m virtuoso_sharpa.assets.build_scene

# Verify physics, IK, and song-loader parity against CPU MuJoCo C
CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.verify_parity
```

### 2. Training (*Twinkle Twinkle* & *Rondo Alla Turca*)

**Train *Twinkle Twinkle* (single fresh run — reaches F1 ≥ 0.85 in 2.36 min, peak 0.9259 in 6.0 min):**
```bash
CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.train \
  --song twinkle_twinkle \
  --policy_arch encdec \
  --optimizer muon \
  --iterations 800 \
  --chunk_size 25 \
  --target_f1 0.95 \
  --out_dir xmimic_port/outputs/twinkle_muon_encdec
```

**Train *Rondo Alla Turca* (100% fresh WM — reaches F1 ~0.837 in 5.9 min):**
```bash
CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.train \
  --song rondo_alla_turca \
  --policy_arch encdec \
  --optimizer muon \
  --iterations 800 \
  --chunk_size 25 \
  --target_f1 0.92 \
  --out_dir xmimic_port/outputs/rondo_alla_turca_muon
```

**Optional precision polish on *Rondo Alla Turca*:**
```bash
CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.train \
  --song rondo_alla_turca \
  --resume_ckpt xmimic_port/outputs/rondo_alla_turca_muon/best_policy.npz \
  --wrong_key_weight -1.5 \
  --policy_lr 1e-4 \
  --noise_finger 0.02 \
  --noise_palm 0.005 \
  --iterations 500 \
  --chunk_size 50 \
  --out_dir xmimic_port/outputs/rondo_alla_turca_muon_polish
```

### 3. Bit-Deterministic CPU MuJoCo C + 3× MJWarp GPU Audit

```bash
CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.eval_cpu_mujoco \
  --ckpt xmimic_port/outputs/twinkle_muon_encdec/best_policy.npz \
  --save_json xmimic_port/outputs/twinkle_muon_encdec/audit_cpu_mujoco.json

CUDA_VISIBLE_DEVICES=0 .venv_xmimic/bin/python -m xmimic_port.eval_cpu_mujoco \
  --ckpt xmimic_port/outputs/rondo_alla_turca_muon/best_policy.npz \
  --save_json xmimic_port/outputs/rondo_alla_turca_muon/audit_cpu_mujoco.json
```

---

## Repository Layout

```text
virtuoso-at-home/
├── pyproject.toml                   # Package metadata & dependencies
├── scripts/
│   ├── setup_env.sh                 # Option A: PyTorch + MuJoCo Warp + asset repos (.venv)
│   ├── setup_xmimic.sh              # Option B: JAX/XLA + MuJoCo Warp + xmimic (.venv_xmimic)
│   └── train.py                     # Option A: SuperMimic/Virtuoso PyTorch training CLI
├── virtuoso_sharpa/                 # Core 146-DoF env, music/rewards, SuperMimic PyTorch RL
│   ├── spec.py                      # Single source of truth for tensor layouts & VirtuosoConfig
│   ├── assets/build_scene.py        # Programmatic 146-DoF MJCF scene & home-keyframe builder
│   ├── env/
│   │   ├── arm_ik.py                # Batched GPU FK, geometric Jacobian & DLS IK (Tianji M6_CCS)
│   │   └── mjwarp_env.py            # 2,048-world CUDA-graphed MuJoCo Warp piano env
│   ├── music/song.py                # TwinkleTwinkleRousseau & Rondo Alla Turca 50 Hz scores + Note F1
│   ├── rl/
│   │   ├── rewards.py               # Exact 7-term differentiable Virtuoso reward
│   │   ├── replay_buffer.py         # Pure-GPU ring buffer (1000 x 2048)
│   │   ├── world_model.py           # Split RobotNetwork + shared KeyNetwork (K=10)
│   │   ├── policy.py                # Policy MLP + Critic MLP with in-place running normalizers
│   │   └── trainer.py               # Differentiable world-model BPTT trainer (H=32)
│   └── eval/render_video.py         # Headless EGL 1280x720 renderer + additive piano audio synth
├── xmimic_port/                     # Option B: Self-contained XMimic JAX/XLA port
│   ├── config.py                    # Shared layout & XMimicPianoConfig CLI
│   ├── arm_ik.py                    # JAX batched DLS IK for dual Tianji arms
│   ├── thin_physics.py              # wp.jax_callable WARP_STAGED MJWarp CUDA-graph physics
│   ├── song.py                      # JAX score tensors & Note F1 (twinkle + rondo)
│   ├── rewards.py                   # Differentiable Virtuoso rewards in JAX
│   ├── buffer.py                    # On-device JAX replay buffer
│   ├── nets.py                      # Split Robot+Key WM (masked argmin) + EncDec/Flat Policy + Critic
│   ├── optim.py                     # Batched Newton-Schulz MuonAdam + AdamW
│   ├── trainer.py                   # Whole-chunk XLA compiled warmup/train/eval loops
│   ├── train.py                     # XMimic JAX training entrypoint
│   ├── verify_parity.py             # CPU MuJoCo C / MJWarp / IK parity verification
│   └── eval_cpu_mujoco.py           # Independent CPU MuJoCo C + 3x MJWarp GPU audit
├── assets/
│   ├── virtuoso_146dof.xml          # Compiled 146-DoF MJCF scene
│   ├── scene_metadata.json          # Key press points, limits, home keyframe, arm kinematics
│   └── songs/                       # Cached MIDI & ground-truth / DP bimanual fingerings
├── tests/                           # 18 automated unit & integration tests
└── docs/                            # Contact sheet previews
```

---

## Credits & References

- **Virtuoso**: Rashid et al. (2026), *Sim-to-Real Piano Playing by Practicing in a Differentiable World Model*.
- **SuperMimic**: Differentiable world-model BPTT RL architecture & in-place CUDA-graph normalization.
- **XMimic**: [`nico-bohlinger/xmimic`](https://github.com/nico-bohlinger/xmimic) — whole-chunk JAX/XLA world-model RL with MuonAdam, hoisted encoder-decoder policies, and `WARP_STAGED` physics.
- **RoboPianist**: Zakka et al. (2023), 88-key piano physics geometry, Note F1 metric, and *TwinkleTwinkleRousseau* dataset.
- **MuJoCo & MuJoCo Warp**: Google DeepMind & NVIDIA Warp GPU physics simulation.
- **Robot Descriptions**: [Sharpa Robotics (`sharpa-urdf-usd-xml`)](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) & [Tianji (`fiveages-sim/robot-descriptions-tianji`)](https://github.com/fiveages-sim/robot-descriptions-tianji).
