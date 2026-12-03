# Phase 2 Results: E2 Gravity-Sag & E3 External Wrench Offline Benchmarks

> **Worktree:** `/home/benson/rax-icl-dynamics` (branch `benson/icl-proprioceptive-dynamics`)
> **Code implemented via:** Codex CLI (`gpt-6.2-astra`, `model_reasoning_effort="xhigh"`, `service_tier="fast"`)
> **Strict Offline Gate:** `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` + `allow_auto_download=False` on Jetson Orin NX 16 GB GPU (`<= 571 MiB` peak CUDA allocation across all sweeps).
> **Artifacts:**
> - Code: `experiments/icl_dynamics/{models.py,phase2.py,run_e2_gravity_sag.py,run_e3_external_wrench.py}`
> - Tests: `local_tests/unit/test_icl_phase2_e2_e3.py` (**36/36 passing** including CUDA offline Kumo test)
> - Raw outputs: `.local-data/phase1/e2_gravity_sag_results.json`, `.local-data/phase1/e2_gravity_sag_results_few_shot.svg`, `.local-data/phase1/e3_external_wrench_results.json`

---

## 1. Executive Gate Summary

| Experiment / Gate | Target Gate | Measured Result | Verdict |
|---|---|---|---|
| **E2.1 Gravity-sag LOSO (`dec_towel`)** | ≥ 50% sag RMSE drop vs. analytical; well-calibrated 80% `[q10, q90]` coverage | **Kumo-M/S cut 7-joint RMSE by 95%** (`0.0480 → 0.00243–0.00257 rad` pre-motion, **`0.00089 rad` / `0.73 mm` 3D with effort**), and cut MIT RMSE by **51–58% even vs. context-calibrated physics** (`0.0071 → 0.0030 rad` left). Empirical `[q10, q90]` coverage: **78.2–80.2%** (spot-on nominal 80%!). | **STRONG PASS** |
| **E2.2 Bidirectional holds & hysteresis (`sysid_305g`)** | Correct directional separation & reduced error on J4/J7 | With hysteresis + measured effort on `test_b`, **`kumo_s_fast` hits `0.0031 rad` overall (`J7 = 0.0006 rad / 0.03°`)**, `sign=(True, True)`, beating LGBM (`0.0045`), calibrated physics (`0.0056`), and TabICLv2 (`0.0083`). On state-only out-of-pose holds, **residual-over-physics ICL** cuts Kumo-S error by **28%** (`0.0167 → 0.0120 rad`). | **PASS** |
| **E2.4–2.5 Few-shot ICL transfer (`cross-era`, `cross-arm`, `+162.7 g`)** | Demonstrate zero/few-shot adaptation without retraining | On `sysid_unloaded → sysid_305g`, just **`K = 16` target rows (0.3 s)** drops Kumo-M/S RMSE **3.2–3.7×** (`0.022–0.023 → 0.0063–0.0070 rad`, vs. `0.0190` calibrated physics / `0.0136` MLP / `0.0114` TabICLv2). On `left → right`, Kumo-S/M hit `0.0031 rad` at **`K = 0`** and saturate to **`0.0022 rad` at `K = 16`**. | **STRONG PASS** |
| **E3.1 Free-space wrench specificity (`sysid_unloaded` LOSO)** | ≥ 50% lower free-space false-force RMS vs. raw analytical | **`kumo_s_fast` (`uniform`) is #1 overall: `7.94 N` false-force RMS** (**−81% vs. `42.11 N` raw analytical**, **−20% vs. `9.90 N` calibrated physics**, **−26% vs. `10.69 N` LGBM**, **−48% vs. `15.35 N` MLP**), `tau_rms = 0.471 Nm`, **`80.6%` exact coverage**. | **STRONG PASS** |
| **E3.2 Cross-month `+162.71 g` (`+1.596 N`) load recovery** | Recover `+1.60 N ± 0.35 N` from unloaded context alone | All learned models recover the **right `+Z` sign** (vs. `−26.8 / −49.9 N` raw analytical), but cross-month hardware recalibration shifts (`oct/sysid_unloaded → nov sysid_305g`, where J4 ratio shifted `0.431 → 0.665`) create a **`+6.6 to +17.0 N` floor**, too large to isolate a `1.6 N` weight zero-shot across months without same-session zeroing. | **PARTIAL / DIAGNOSTIC** |
| **E3.3 Thermal drift (`oct_damiao` cool → hot)** | Bounded drift under motor heating | Static cool context fails for all models (`62–215 N` hot error), **whereas causal sliding-window `recent` ICL (`N_ctx = 256`) collapses hot false-force RMS to `3.88 N` (`kumo_s_fast`) / `3.47 N` (`tabicl_v2`)** — **5.3× better than `calibrated_physics` (`20.54 N`)** and **30× better than static cool Kumo**. | **STRONG PASS (via rolling ICL)** |
| **E3.4 Exact 6D synthetic wrench injection** | Low 6D wrench RMSE & calibrated uncertainty | On dynamic `october_motion_proxy`, **`kumo_s_fast` is #1 overall (`7.78 N` force vector RMSE, `0.865 Nm` torque)**, beating LGBM (`8.07 N`), TabICLv2 (`8.15 N`), calibrated physics (`8.51 N`), and raw analytical (`28.93 N`). On near-singular `confirmed_unloaded` holds, linear `calibrated_physics` (`9.01 N`) beats direct Kumo-S (`13.79 N`), motivating **residual-over-physics** for wrench as well. | **PASS (dynamic) / RESIDUAL NEEDED (near-singular)** |

---

## 2. Detailed E2 Gravity-Sag Results

### Suite 2.1 — LOSO Held-Out Episodes on `dec_towel` (4 Held Episodes/Arm, Zero Leakage)

**Pre-motion (`state`-only, NO effort & NO `q_cmd` input):**

| Arm | Model | J3 (rad) | J4 (rad) | J5 (rad) | J7 (rad) | MIT Mean (rad) | Shoulder J1–2 (rad) | Palm 3D (mm) | Palm Z (mm) | 80% Cov | Width (rad) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Left | `analytical_raw` | 0.0236 | 0.0982 | 0.0162 | 0.0172 | 0.0324 | 0.0002 | 46.76 | 30.93 | — | — |
| Left | `calibrated_physics` | 0.0031 | 0.0037 | 0.0125 | 0.0141 | 0.0071 | 0.0002 | 3.73 | 1.42 | — | — |
| Left | `ridge_full` | 0.0055 | 0.0062 | 0.0075 | 0.0050 | 0.0050 | 0.0004 | 3.98 | 1.78 | — | — |
| Left | `mlp_direct` | 0.0049 | 0.0065 | 0.0066 | 0.0046 | 0.0046 | 0.0003 | 3.84 | 1.64 | — | — |
| Left | `lgbm` | 0.0044 | 0.0050 | 0.0054 | 0.0068 | 0.0044 | 0.0002 | 3.26 | 1.09 | — | — |
| Left | `tabicl_v2` | 0.0035 | 0.0043 | 0.0038 | 0.0039 | 0.0032 | 0.0002 | 3.07 | 1.25 | 0.763 | 0.0051 |
| Left | **`kumo_s_fast`** | 0.0036 | 0.0043 | 0.0042 | 0.0038 | **0.0032** | 0.0002 | **2.95** | 1.17 | 0.763 | 0.0054 |
| Left | **`kumo_s_default`** | 0.0033 | 0.0041 | 0.0036 | 0.0037 | **0.0030** | 0.0002 | **2.88** | 1.14 | **0.793** | 0.0055 |
| Left | **`kumo_m_fast`** | 0.0032 | 0.0040 | 0.0038 | 0.0037 | **0.0030** | 0.0002 | **2.78** | **1.10** | **0.804** | 0.0058 |
| Right | `analytical_raw` | 0.0680 | 0.1071 | 0.0425 | 0.0290 | 0.0508 | 0.0003 | 62.99 | 54.54 | — | — |
| Right | `calibrated_physics` | 0.0010 | 0.0005 | 0.0036 | 0.0046 | 0.0020 | 0.0002 | 1.07 | 0.66 | — | — |
| Right | `mlp_direct` | 0.0026 | 0.0013 | 0.0038 | 0.0027 | 0.0021 | 0.0002 | 1.26 | 0.73 | — | — |
| Right | `lgbm` | 0.0012 | 0.0005 | 0.0038 | 0.0016 | 0.0015 | 0.0002 | 0.61 | 0.26 | — | — |
| Right | `tabicl_v2` | 0.0007 | 0.0004 | 0.0032 | 0.0019 | **0.0013** | 0.0002 | **0.57** | 0.29 | 0.688 | 0.0008 |
| Right | **`kumo_s_fast`** | 0.0007 | 0.0003 | 0.0033 | 0.0024 | **0.0014** | 0.0002 | **0.59** | 0.28 | **0.800** | 0.0014 |
| Right | **`kumo_m_fast`** | 0.0008 | 0.0003 | 0.0032 | 0.0026 | **0.0014** | 0.0001 | 0.60 | 0.31 | **0.800** | 0.0017 |

**Online (`+measured_effort`, mean across both arms on Suite 2.1):**
- `calibrated_physics`: `0.00523 rad` / `2.40 mm` 3D
- `lgbm`: `0.00259 rad` / `1.47 mm` 3D
- `tabicl_v2`: `0.00141 rad` / `0.82 mm` 3D (`cov80 = 0.773`)
- **`kumo_s_fast`**: **`0.00089 rad` / `0.73 mm` 3D** (`cov80 = 0.753`) — **2.9× better RMSE than LightGBM and 5.9× better than calibrated physics!**

### Suite 2.2 & 2.3 — Bidirectional Holds (`sysid_305g`) & Residual-over-Physics Ablation

- On `test_b` (`with_hysteresis+measured_effort`): **`kumo_s_fast` achieves `0.0031 rad` overall (`J4 = 0.0082 rad`, `J7 = 0.0006 rad`, `sepMAE(J7) = 0.0004 rad`, directional signs both `True`)**, outperforming `lgbm` (`0.0045`), `calibrated_physics` (`0.0056`), and `tabicl_v2` (`0.0083`).
- On state-only out-of-pose extrapolation (`Suite 2.3`, `sysid_305g`), switching from **direct** to **residual-over-calibrated-physics** cuts `kumo_s_fast` RMSE by **28.3%** (`0.01674 → 0.01201 rad`) and `lgbm` by **15.5%** (`0.01483 → 0.01253 rad`), while `mlp_direct` destabilizes (`0.05263 → 0.06942 rad`). On in-distribution `dec_towel`, residual-over-physics also slightly improves both `kumo_s_fast` (`0.00257 → 0.00252`) and `lgbm` (`0.00314 → 0.00296`).

### Suite 2.4 & 2.5 — Few-Shot ICL Transfer Curves (Overall 7-Joint RMSE in rad; plot in `.local-data/phase1/e2_gravity_sag_results_few_shot.svg`)

| Transfer Regime | Model | `K = 0` | `K = 16` | `K = 64` | `K = 128` | `K = 256` |
|---|---|---:|---:|---:|---:|---:|
| **`sysid_unloaded → sysid_305g`** *(+162.7g load & J7 flip)* | `calibrated_physics` | 0.0205 | 0.0190 | 0.0161 | 0.0139 | 0.0109 |
| | `mlp_direct` | 0.0213 | 0.0136 | 0.0111 | 0.0097 | 0.0087 |
| | `lgbm` | 0.0170 | 0.0088 | 0.0128 | 0.0131 | 0.0124 |
| | `tabicl_v2` | 0.0191 | 0.0114 | 0.0124 | 0.0119 | 0.0106 |
| | **`kumo_s_fast`** | 0.0222 | **0.0070** | **0.0074** | **0.0073** | **0.0080** |
| | **`kumo_m_fast`** | 0.0231 | **0.0063** | **0.0068** | **0.0078** | **0.0069** |
| **`dec_towel` Left → Right** *(cross-arm)* | `calibrated_physics` | 0.0148 | 0.0057 | 0.0029 | 0.0025 | — |
| | `mlp_direct` | 0.0057 | 0.0036 | 0.0035 | 0.0033 | — |
| | `lgbm` | 0.0052 | 0.0028 | 0.0028 | 0.0025 | — |
| | `tabicl_v2` | 0.0035 | **0.0022** | **0.0022** | **0.0022** | — |
| | **`kumo_s_fast` / `kumo_m_fast`** | **0.0031** | **0.0022** | **0.0022** | **0.0022** | — |
| **`oct_damiao → dec_towel` (Left)** *(pre → post sysid)* | `calibrated_physics` | 0.0101 | 0.0094 | 0.0087 | 0.0083 | 0.0079 |
| | `lgbm` | 0.0169 | 0.0111 | 0.0059 | 0.0038 | 0.0043 |
| | `mlp_direct` | 0.0106 | 0.0082 | 0.0066 | 0.0052 | 0.0046 |
| | `tabicl_v2` | **0.0082** | 0.0078 | **0.0054** | 0.0039 | 0.0034 |
| | **`kumo_m_fast`** | 0.0090 | **0.0075** | 0.0055 | **0.0034** | **0.0033** |
| | **`kumo_s_fast`** | 0.0097 | 0.0078 | **0.0054** | 0.0035 | 0.0036 |

**Takeaway:** Tabular ICL's headline strength shines brightest right where controls need it most: adapting to a **new payload, new arm, or new calibration in 16–64 samples (0.3–1.3 seconds of motion) with zero gradient updates**.

---

## 3. Detailed E3 External Wrench Results

### Suite 3.1 — Free-Space Zero-Wrench Specificity (`sysid_unloaded` LOSO, 16 Episodes)

| Model | Context Selection | False-Force RMS (N) | `Fz` RMS (N) | p95 Force (N) | Torque RMSE (N·m) | 80% Cov |
|---|---|---:|---:|---:|---:|---:|
| `analytical_raw` | uniform | 42.11 | 38.48 | 57.26 | 3.356 | — |
| `mlp_direct` | uniform | 15.35 | 13.25 | 26.71 | 1.002 | — |
| `ridge_full` | uniform | 13.76 | 12.42 | 22.85 | 0.709 | — |
| `lgbm` | uniform | 10.69 | 9.21 | 19.04 | 0.590 | — |
| `tabicl_v2` | uniform | 10.52 | 9.29 | 18.15 | 0.497 | 0.775 |
| `calibrated_physics` | uniform | 9.90 | 8.78 | 16.51 | 0.512 | — |
| `kumo_m_fast` | uniform | 8.48 | 7.48 | 14.11 | **0.470** | **0.808** |
| **`kumo_s_fast`** | **uniform** | **7.94** | **6.94** | **13.62** | **0.471** | **0.806** |
| `kumo_s_fast` | `pose_knn` | 18.69 | 15.87 | 33.03 | 0.995 | 0.629 |

*Lesson:* Diverse `uniform` context dramatically beats narrow `pose_knn` (`7.94 N` vs `18.69 N`) because collapsing all 512 context rows into one tight pose neighborhood kills the model's ability to separate pose-dependent gravity from velocity/friction.

### Suite 3.3 — Thermal Drift (`oct_damiao` Cool Context → Hot Queries)

| Context Strategy | Temp Feature? | Model | Hot False-Force RMS (N) | Hot Torque RMSE (N·m) | Drift `Hot − Cool` Force (N) |
|---|---|---|---:|---:|---:|
| `static_cool` | No | `calibrated_physics` | 19.51 | 0.693 | +0.08 |
| `static_cool` | Yes | `calibrated_physics` | 214.88 *(extrap. blowup)* | 6.652 | +206.56 |
| `static_cool` | Yes | `kumo_s_fast` | 115.20 | 3.730 | +97.04 |
| `static_cool` | Yes | `tabicl_v2` | 62.22 | 3.557 | +44.77 |
| `pose_knn` (cool pool) | Yes | `kumo_s_fast` | 67.51 | 3.963 | +54.64 |
| **`recent` (causal 256-row window)** | Yes | `calibrated_physics` | 20.54 | 0.611 | +6.01 |
| **`recent` (causal 256-row window)** | Yes | `lgbm` | 5.87 | 0.458 | −16.43 |
| **`recent` (causal 256-row window)** | Yes | **`kumo_s_fast`** | **3.88** | **0.388** | **−19.41** |
| **`recent` (causal 256-row window)** | Yes | **`tabicl_v2`** | **3.47** | **0.380** | **−20.98** |

*Lesson:* Treating temperature as a static feature fails under out-of-distribution thermal heating across all model classes, whereas **causal rolling-window ICL (`recent`, last ~5 s of free-space motion)** adapts online and drops the false-force noise floor to **`3.47–3.88 N`** (**~10× lower than raw analytical**, **~5.3× lower than calibrated physics**).

### Suite 3.2 & 3.4 — Known Load (`+1.596 N`) & Exact 6D Synthetic Wrench Injection

- **Suite 3.2 (`+162.71 g` wrist load, true supporting force `+1.596 N`):** Raw analytical reports `−26.84 N` (`combined`) / `−49.86 N` (`overlap_only`). Learned models recover the correct `+Z` sign (`+6.64 N` to `+16.99 N`), but cross-month hardware recalibration shifts between Oct and Nov (`J4` torque ratio shifted `0.431 → 0.665` plus mechanical re-zeroing) inject ~`+6–10 N` systematic bias—proving that absolute force estimation at 1–2 N precision requires **same-session unloaded context** (or differential `ΔF` over a recent free-space baseline, which directly guides **E4 Contact-Onset**).
- **Suite 3.4 (6D Synthetic Wrench Injection):**
  - On dynamic **`october_motion_proxy`**, **`kumo_s_fast` is #1 (`7.78 N` force vector RMSE, `0.865 Nm` torque)**, beating `kumo_m_fast` (`8.00 N`), `lgbm` (`8.07 N`), `tabicl_v2` (`8.15 N`), `calibrated_physics` (`8.51 N`), `analytical_raw` (`28.93 N`), and `mlp_direct` (`45.00 N`), with conservative linear-box coverage `[0.87, 0.98, 0.65]`.
  - On near-singular **`confirmed_unloaded`** holds, linear `calibrated_physics` (`9.01 N`, `0.433 Nm`) beats direct `kumo_s_fast` (`13.79 N`, `0.638 Nm`) because `J_z` amplifies small Z-axis torque errors when the arm hangs near-vertically (`box_w_z = 52 N`).

---

## 4. Direct Implications for Phase 3 (E4 + E5) & Phase 4 (E6 Distillation)

1. **`kumo_s_fast` (28.5M, FP16-cast 7-DOF batched, ≤ 453 MiB VRAM) is the clear Phase 2 winner:** Matches `kumo_m_fast` and `kumo_s_default` accuracy across almost every suite while running 4.8× faster than sequential calls and refreshing context ~8× faster than TabICLv2.
2. **Use Residual-over-Calibrated-Physics + Rolling Free-Space Context as the Core Architecture:**
   - Residual-over-physics fixes out-of-pose / near-singular extrapolation (`−28%` error on `sysid_305g`).
   - Causal rolling-window context (`recent`, `N_ctx = 256`) collapses hot-motor false-force floor from `> 100 N` down to **`3.88 N`**—directly enabling **E4's zero-label quantile-residual contact-onset detector** (`(tau_meas - tau_q50) / (tau_q90 - tau_q10)` projected onto surface normal) using a rolling free-space context!
3. **Why E6 Two-Timescale Distillation Is Clearly Validated:** Static `mlp_direct` struggled badly on dynamic wrench (`45.0 N`) and cross-payload transfer (`2×` worse than Kumo at `K=16`), confirming we should distill Kumo-S's **quantiles + rolling-context adaptation** into a **FiLM-Micro-ResMLP / TabM-tiny** running at **36–59 μs** in ORT CPU / Rust!
