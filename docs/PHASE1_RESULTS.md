# Phase 1 Results: Offline ICL Environment, URDF Dynamics, Corpus Extraction & Orin Benchmarks (E0 + E1)

> **Worktree:** `/home/benson/rax-icl-dynamics` (branch `benson/icl-proprioceptive-dynamics`)
> **Host:** NVIDIA Jetson Orin NX 16 GB (`aarch64`, 8-core Cortex-A78AE, JetPack R39.2.0 / CUDA 13.2, `torch==2.11.0+cu130`, `onnxruntime==1.32.0`, `structured-data-models==0.3.0`, `tabicl==2.2.0`, `lightgbm==4.7.0`)
> **Offline Gate:** Verified with `HF_HUB_OFFLINE=1` and `allow_auto_download=False`.

---

## 1. Phase 1 Deliverables & Gate Verification

| Gate | Status | Verified Result |
|---|---|---|
| **Offline ICL Environment (`.venv-icl`)** | **PASS** | Isolated Python 3.13 venv with CUDA PyTorch `2.11.0+cu130`, `sdm==0.3.0` (`nvidia/Kumo-Tabular@v1.0.1` small & medium reg/clf cached), `tabicl==2.2.0` (`jingang/TabICL` v2 reg/clf cached), `lightgbm`, `onnxruntime`. Strict `HF_HUB_OFFLINE=1` inference verified for all models. |
| **Vectorized URDF Kinematics & Gravity (`experiments/icl_dynamics/urdf_dynamics.py`)** | **PASS** | `max |J - J_fd| = 1.23e-9` (left) and `1.26e-9` (right); **exact `0.000000 Nm` max error** across all 18 KDL holds in `left-wrist-305g/j7-holding-torque-20261115/gravity-fit.json`; exact `[0.43, 0.43, 0.52, 0.56, 0.60]` feedforward ratio match on `startup8`. Runs 10,000 samples in **125–147 ms**. |
| **Canonical Parquet Corpus (`experiments/icl_dynamics/extract_proprio_tables.py`)** | **PASS** | Extracted **1,741,810 arm rows (217 cols, 304 MB)** and **82 jaw strokes** across all 4 host recording eras (`arm_samples.parquet`, `jaw_strokes.parquet`, `dataset_manifest.json`). Unit tests verify exact parity with `dynamics_impedance.py` and **strict causality** (zero future leakage). |
| **E1 Orin Latency & Memory Benchmark (`experiments/icl_dynamics/benchmark_icl_orin.py`)** | **PASS** | Full sweep saved in `.local-data/phase1/e1_benchmark.json` across `KumoTabular-S/M`, `TabICLv2`, `Ridge`, `LightGBM`, `Micro-ResMLP`, and `TabM-tiny-k4` on real extracted 48-feature proprioception. |

---

## 2. E0 Corpus Summary & Critical Baseline Physics Findings

### Extracted Dataset Coverage (50 Hz arm alignment + 100 Hz active jaw capture)

| Era | Episodes | Arm Rows | Low-Speed Rows | DaMiao Telemetry / Temps | Jaw Strokes | Raw `F_norm` RMS (N) | Raw `F_z` Mean (N) | Raw J4 Sag Err (rad) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `dec_towel` (Dec 1–2 bags + ledgers) | 24 | 1,314,602 | 1,033,077 | 0% (controller\_state) | 28 (18 ledger-matched) | 33.01 | −24.43 | 0.1578 |
| `nov30_retention` (Nov 30 bags) | 2 | 93,560 | 74,784 | 0% (controller\_state) | 0 | 21.38 | −14.33 | 0.1502 |
| `oct_damiao` (Oct 19–20 bags) | 34 | 163,304 | 131,564 | **100%** (100 Hz wire + temps) | 54 | 35.78 | −20.06 | 0.1592 |
| `sysid_305g` (+162.71 g known load, left) | 7 | 31,912 | 19,565 | **100%** (240 Hz JSONL) | — | 29.19 | −26.40 | 0.0630 |
| `sysid_unloaded` (free-space sweeps) | 16 | 138,432 | 109,216 | **100%** (240 Hz JSONL) | — | 41.46 | −25.26 | 0.0778 |
| **Total** | **83** | **1,741,810** | **1,368,206** | — | **82** | — | — | — |

### Key Physical Discovery for E2 & E3

Auditing low-speed `median(tau_meas / tau_g_urdf)` across all 5 eras reveals why the uncalibrated analytical estimators show ~24–36 N false downward force and ~0.15 rad fake J4 gravity sag even in free space:

| Era | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sysid_unloaded` (free space) | 0.447 | 0.499 | 0.435 | 0.431 | — | 0.561 | 0.596 |
| `oct_damiao` (pre-sysid) | 0.386 | 0.406 | 0.431 | 0.430 | 0.518 | 0.540 | 0.595 |
| `dec_towel` (post-sysid + wrist RGB-D) | 0.435 | 0.334 | 0.447 | **0.507** | **0.576** | 0.009 | 0.605 |
| `sysid_305g` (+162.71 g wrist load) | 0.389 | 0.472 | 0.425 | **0.665** | — | −0.123 | **−0.681** |

1. **URDF-to-motor torque scale mismatch:** On unloaded hardware (`sysid_unloaded`, `oct_damiao`), actual holding torque is `~0.43–0.60 × tau_g_urdf`—matching `jetson105_default.tau_ff_scale = [0, 0, 0.43, 0.43, 0.52, 0.56, 0.60]`. Subtracting `1.0 × tau_g_urdf` in `estimate_external_wrench` therefore introduces a ~25–36 N unloaded bias, and `(1 - ff) * tau_g / kp` over-predicts J4 sag (`0.152 rad` error vs. `0.0065 rad` actual observed J4 error RMS in `dec_towel`).
2. **Non-stationary shift across hardware states:** The effective per-joint scale still shifts substantially across wrist configurations (`J4: 0.430 → 0.507 → 0.665`, `J7: +0.595 → −0.681` with reversed J7 sign). This creates an ideal testbed for **few-shot ICL adaptation**—and means E2/E3 should benchmark ICL against **both** raw `dynamics_impedance.py` **and** a fair context-calibrated linear physics baseline (`c_j * tau_g + b_j`).
3. **Jaw strokes:** All 18 ledger-matched Dec 1–2 strokes have `ledger_lift_retained = 0.0` (while `oct_damiao` has 32 `cloth_bite` and 17 `slip_detected` strokes with synchronized 30 Hz wrist camera video). E5 should therefore include wrist-frame verification on `oct_damiao` alongside the Dec 1–2 ledgers to get balanced positive (`retained`) and negative (`missed/empty/hitch`) ground truth.

---

## 3. E1 Jetson Orin Latency & Memory Benchmark (`HF_HUB_OFFLINE=1`, 48 real proprioceptive features)

### Tier 1 — Offline Tabular ICL Teachers (Orin GPU)

| Model | Task | Recipe / Dtype | `N_ctx` | `B` | `E` | `fit` Cache (ms) | Cached `predict` p50 (ms) | Cached `predict` p99 (ms) | Uncached p50 (ms) | Peak VRAM (MB) | Output Shape |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **KumoTabular-S** (28.5M) | reg | `default` / fp16 | 64 | 1 | 1 | 189.3 | 107.04 | 122.47 | 187.6 | 169.7 | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | `default` / fp16 | 256 | 1 | 1 | 173.2 | 106.59 | 130.92 | 201.5 | 179.8 | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | `default` / fp16 | 1024 | 1 | 1 | 200.0 | 114.08 | 125.85 | — | 289.2 | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | `default` / fp16 | 256 | 32 | 1 | 182.6 | 112.33 | 120.55 | — | 175.0 | `[32, 999]` |
| **KumoTabular-S** (28.5M) | reg | `default` / fp16 | 256 | 1 | 4 | 376.9 | 174.94 | 184.08 | — | 317.9 | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | `default` / fp32 | 256 | 1 | 1 | 167.0 | 94.28 | 111.49 | — | 221.6 | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | **`fast` / fp16-cast** | 128 | 1 | 1 | **133.2** | **85.92** | **107.15** | 134.3 | **156.8** | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | **`fast` / fp16-cast** | 256 | 1 | 1 | **136.2** | **91.30** | **109.57** | 145.3 | **141.8** | `[1, 999]` |
| **KumoTabular-S** (28.5M) | reg | **`fast-7dof` / fp16-cast** | 128 | 1 | 7* | 263.1 | **124.98** *(17.9/j)* | **132.63** | — | 269.0 | **`[7, 1, 999]`** |
| **KumoTabular-S** (28.5M) | reg | **`fast-7dof` / fp16-cast** | 256 | 1 | 7* | 421.6 | **125.76** *(18.0/j)* | **144.82** | — | 406.1 | **`[7, 1, 999]`** |
| **KumoTabular-S** (27.5M) | clf | **`fast` / fp16-cast** | 256 | 1 | 1 | **136.3** | **80.67** | **92.71** | — | **140.4** | `[1, 2]` |
| **KumoTabular-M** (62.5M) | reg | `default` / fp16 | 256 | 1 | 1 | 283.1 | 174.58 | 184.94 | 365.6 | 405.3 | `[1, 999]` |
| **KumoTabular-M** (62.5M) | reg | **`fast` / fp16-cast** | 256 | 1 | 1 | **197.9** | **124.65** | **138.60** | — | **337.9** | `[1, 999]` |
| **TabICLv2** | reg | `kv_cache=True` / amp | 256 | 1 | 1 | 1193.6 | 109.10 | 138.67 | 160.7† | 181.1 | `(1,)` |
| **TabICLv2** | reg | `kv_cache=True` / amp | 512 | 1 | 1 | 1208.0 | 103.90 | 123.65 | — | 228.5 | `(1,)` |
| **TabICLv2** | reg | `kv_cache=True` / amp | 256 | 1 | 4 | 2597.4 | 332.11 | 383.69 | — | 277.3 | `(1,)` |
| **TabICLv2** | clf | `kv_cache=True` / amp | 256 | 1 | 1 | 1373.3 | 115.08 | 136.54 | — | 178.3 | `(1,)` |

*\*`fast-7dof` uses `KumoTabular`'s leading batch dimension with `average_estimators=False` to predict all 7 arm joints' 999-quantile distributions simultaneously in one forward pass (4.8× faster than 7 sequential calls).*
*†TabICLv2 `kv_cache=False` at `N_ctx=256, B=1, E=1`.*

### Tier 0 & Tier 2A — Controls-Speed Baselines & Distilled Student Targets (`B=1`, 48 features)

| Model | Runtime | Params | `B=1` p50 (ms) | `B=1` p99 (ms) | Speedup vs. Kumo-S `fast` | Meets ≤ 1.0 ms Control Gate? |
|---|---|---:|---:|---:|---:|:---:|
| **Micro-ResMLP** (2×64, 3 quantiles) | **ORT CPU (1 thread)** | ~11.6K | **0.036** | **0.126** | **2,387×** | **PASS (stretch ≤ 0.3 ms!)** |
| **TabM-tiny-k4** (k=4, 2×96, 3 quantiles) | **ORT CPU (1 thread)** | ~15.4K | **0.059** | **0.271** | **1,456×** | **PASS (stretch ≤ 0.3 ms!)** |
| Ridge (Tier-0 linear) | NumPy CPU | 48 | 0.246 | 1.221 | 349× | Borderline (Python overhead) |
| Micro-ResMLP | PyTorch CUDA | ~11.6K | 0.759 | 1.754 | 113× | No (CUDA launch overhead) |
| LightGBM (100 trees, depth 5) | CPU (1 thread) | — | 1.241 | 1.871 | 69× | No (1.87 ms p99) |
| TabM-tiny-k4 | PyTorch CUDA | ~15.4K | 1.115 | 3.559 | 77× | No |
| Micro-ResMLP | PyTorch CPU | ~11.6K | 5.900 | 10.548 | 15× | No |

---

## 4. Key Architectural Takeaways Going Into Phase 2 (E2 + E3)

1. **Clear Two-Timescale Split Confirmed by Hardware Measurements:**
   - **Supervisory / RAX loop (5–12 Hz):** Raw **KumoTabular-S (`fast` / `fast-7dof` FP16-cast)** runs comfortably in **140–406 MB VRAM** at **80–125 ms p50** (all 7 joints × 999 quantiles in **125 ms**!) with **133–263 ms** context refresh (`fit`) — **~7–9× faster context refresh than TabICLv2** (1,143–1,807 ms). Directly viable for supervisory grasp verification, action digests, and asynchronous online recalibration.
   - **Control loop (100–240 Hz):** Raw ICL cannot run inside the 4–10 ms control tick; **distilling Kumo-S/M into `Micro-ResMLP` or `TabM-tiny-k4` (ORT 1-thread CPU or pure Rust `f32`) hits 36–59 μs p50 / 126–271 μs p99** with zero GPU contention — over **1,400–2,300× faster** than raw Kumo-S.
2. **Why `fast` FP16-cast mattered:** Casting weights with `model.half()` + replacing `default_recipe()`'s float64 `PowerTransform`/`RankGaussian` with `Standardize + Clip + Cast(fp16)` eliminates PyTorch's unfused `rms_norm` fallback, cutting Kumo-S `fit` by **21–30%** and `predict` by **15–20%** (and Kumo-M `predict` from `174.6 ms` to `124.7 ms`).
3. **Why `B=1..32` & `N_ctx=64..1024` are nearly flat for Kumo-S:** Latency rises only ~7 ms from `N_ctx=64` to `1024` and ~6 ms from `B=1` to `32`, confirming `B=1` is overhead-bound (so offline teacher pseudo-labeling in E6 can run huge batches `B=32..256` at nearly free throughput!).
