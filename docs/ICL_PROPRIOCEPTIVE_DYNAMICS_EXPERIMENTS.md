# Offline ICL & Distilled Models for Proprioceptive Dynamics and Impedance Estimation

> **Worktree:** `/home/benson/rax-icl-dynamics` (branch `benson/icl-proprioceptive-dynamics`, branched from `benson/evo-v3-towel-fold` @ `8221595`)
> **Target host:** Jetson Orin (`aarch64`, 8-core Cortex-A78AE, 15 GiB unified RAM, Orin GPU w/ CUDA 13.2, `torch 2.11.0+cu130`, `onnxruntime 1.24.4`, `trtexec`, Rust/Cargo)
> **Scope:** Strictly offline, read-only over recorded host datasets (no physical motion, no edits to live robot runtime).

---

## 1. Motivation & Baseline Gaps Observed on Host Data

The analytical estimators recently added in `auto_research_agent/api/dynamics_impedance.py` and audited by `scripts/evo_dynamics_audit.py` provide clean physics baselines for four proprioceptive quantities—**external wrench**, **gravity sag**, **contact onset / environment impedance**, and **jaw impedance**—but real towel-folding recordings on this host already expose systematic gaps:

1. **Gravity sag (`predict_gravity_sag`):**
   - Models MIT joints (J3–J7) as static linear deflection $(1 - \alpha_{\text{ff}})\tau_g / K_p$ and leaves POS\_FORCE shoulders (J1–J2) unidentified.
   - On `2026-10-19T23-13Z_run-0000_0.mcap`, the analytical static load model predicts `left_joint4` mean sag of `+0.0743 rad (+4.26°)`, whereas observed low-speed `command_position - position` is `-0.0187 rad (-1.07°)` (wrong sign and ~4× off); `left_joint5` similarly flips sign (`+0.0065` vs `-0.0161 rad`).
   - On `left-wrist-305g/session-status.md`, stationary holds at identical poses showed J4 error spanning `+0.06°` to `+3.25°` and J7 spanning `-5.80°` to `-1.92°` depending on **approach direction** (stiction / backlash hysteresis, zero offsets, reversed-gravity offsets, and torque-scale error).
2. **External wrench (`estimate_external_wrench`):**
   - Subtracts URDF gravity and static Coulomb friction (`coulomb * tanh(v / 0.002)`) and solves damped least squares $J^T w \approx \tau_{\text{ext}}$.
   - Unmodeled inertial/Coriolis torques, cable-harness restoring torques, approach-direction stiction, wrist payload mismatch, and **thermal drift** (e.g. `left_joint1` rotor heating at up to **+59.2 °C/min** under 18.7 N·m in `2026-10-19T23-13Z`) leak directly into false Cartesian forces.
3. **Contact onset (`identify_contact_impedance`):**
   - Uses a fixed `|ΔF_z| >= 0.5 N` threshold referenced to the first sample `f[0]` and a hard-coded 35% drop rule for slip.
   - Pose-dependent gravity/friction bias drift along an approach trajectory and acceleration transients trigger false contact/slip detections or delay real table/cloth contact detection.
4. **Jaw impedance (`identify_jaw_impedance`):**
   - Uses fixed rules (`force >= 0.08 Nm`, `gap > 0.01 rad`, `gap >= 0.08 & force >= 0.45` → `high_friction_hitch`, 35% drop → `slip_detected`).
   - On the Dec 2 recording (`dynamics-audit-2026-12-02T03-29Z_run-0000_20.json`), one left-jaw stroke reaching `0.593 Nm` peak effort was labeled `empty` solely because `gap_at_peak_rad = 0.00915 < 0.01`, while two `slip_detected` strokes returned `jaw_stiffness_nm_rad: null`.

### Why Tabular ICL + Distillation Is a Strong Fit

- **Zero-shot adaptation without retraining:** Passing 64–512 recent calibration/free-space rows as an in-context table lets an ICL foundation model adapt immediately to **left vs. right arm friction, thermal state, MIT gain scales (`evo_set_impedance`), or payload changes** without gradient steps.
- **Native uncertainty quantification:** **NVIDIA Kumo Tabular** predicts **999 quantiles** (`q001`–`q999`) for regression in a single forward pass. Predictive interval width (`q90 - q10`) and standardized residuals turn free-space torque/deflection models into principled, pose-aware **contact-onset and slip detectors**.
- **Controls-grade speed via distillation & KV-caching:** Pure ICL transformers are too slow for 100–240 Hz control loops, but (a) **context KV-caching** makes Kumo Tabular-S (~28M) / TabICLv2 viable at supervisory rates (5–20 Hz), and (b) **offline distillation** into tiny MLPs / TabM / GBDTs (or a two-timescale context-conditioned FiLM-MLP) achieves **< 0.3–1.0 ms** deterministic CPU/Rust or TensorRT latency.

---

## 2. Host Recording Inventory & Ground-Truth Supervision Map

All datasets below are already stored locally on this Jetson Orin. Extractors must **skip open/unindexed MCAPs** (e.g. the actively growing tail segment in `2026-12-02T03-29Z_run-0000`).

| Era / Dataset | Host Path | Size / Duration | Key Recorded Signals | Primary Role in Experiments |
|---|---|---|---|---|
| **A. Dec 1–2 Physical Towel Campaign** | `/home/benson/rax/.local-runtime/towel-fold/physical/bags/` (`01-34Z`, `03-20Z`, `03-29Z` closed segments `_0`..`_26`, `_61`..`_78`) + `/home/benson/.local/share/rax/sessions/20261201T*`–`20261202T*` + `/home/benson/.local/share/rax/campaigns/jetson105-towel-dec01*` | 46+ closed MCAPs (~180 GB), 17 RAX sessions, 7 campaign ledgers (`mcp.jsonl`, `capture.json`, RGB/depth, `production.urdf`) | 240 Hz `/joint_states`, 240 Hz `/{left,right}_arm/controller_state`, gripper commands, 30 Hz `/base/image/compressed`, trial phase stamps & visual outcomes (`left_lift_retained`, `measured_closed_jaw_rad`, `corrected_fk_lift_mm`, pause temperatures). *No `/damiao/telemetry`.* | Main post-sysid benchmark for **gravity-sag**, **jaw-impedance**, **contact-onset**, and long-horizon drift across sessions. |
| **B. Nov 30 Towel-Retention Study** | `/home/benson/evo_ws/src/evo/profile-runs/jetson-105/towel-retention-20261130/` (`bags/2026-11-30T19-18Z_run-0000`) | 6.9 GB, 1,121.6 s (18.7 min) + `contact-progression.jpg`, `bare-approach-*`, `closed-pad-gap.json` | 240 Hz `/joint_states`, `/dynamic_joint_states`, `/{left,right}_arm/controller_state`, gripper commands, 30 Hz `/base/image/compressed`. | High-density **contact-onset** (bare table vs. cloth) and **jaw bite / retention** validation. |
| **C. Oct 19–20 Towel Fold & Diagnostics (Full DaMiao Wire Telemetry)** | `/home/benson/evo_bags/` (32 bags with DaMiao telemetry, incl. `2026-10-19T22-31-00Z_manual-fold`, `2026-10-19T23-13Z_run-0000`, `2026-10-20T23-42Z_run-0000` [`fold_towel_in_half`], `full-fold-base-20261019`) | 32.1 min across 32 MCAPs | **100 Hz `/{left,right}_arm/damiao/telemetry`** (exact wire cmd/pos/vel/effort, `mos_temperature_c`, `rotor_temperature_c`, freshness flags), `damiao/config` (verified modes/gains/ff), 240 Hz `/joint_states` & `/controller_state`, gripper commands, base + **both wrist cameras** @ 30 Hz. | Essential for **thermal-drift** experiments, exact wire-command sag modeling, wrist-camera visual jaw verification, and **cross-calibration ICL transfer** (Oct pre-sysid → Dec post-sysid). |
| **D. Controlled SysID, Payload & Free-Space References** | `/home/benson/evo_ws/src/evo/profile-runs/jetson-105/left-wrist-305g/` (`gravity-hold-attended`, `j7-holding-torque-20261115`, `rt-20261112`), `towel-free-space-20261119/`, `actuator-learning-20261021..23/` | 14,258+ settled bidirectional holds (`+162.7g` known wrist load, `loaded-robot.urdf`), 42-round Kp/Kd sweeps, free-space & friction traces | Bidirectional approach holds (`from_low` / `from_high`), varied `Kp`/`Kd`, known **+1.596 N** gravity load delta, explicit free-space vs. `contact-backoff` runs. | **Gold-standard ground truth** for (1) **hysteresis-aware gravity-sag**, (2) **wrench sensitivity** (`ΔF_z = -1.60 N` recovery), (3) **free-space zero-wrench specificity**, and (4) **gain-adaptation ICL**. |

> **Critical observation on schema differences:** Era C has 100 Hz `/damiao/telemetry` + `/damiao/config` (including temperatures and exact wire commands), while Eras A & B have 240 Hz `/joint_states` + `/controller_state` + gripper commands (nominal `jetson105_default` gains). All feature tables should share a **canonical schema with explicit missingness / availability indicators** so tabular ICL models handle both eras seamlessly.

---

## 3. Offline Model Ladder (All Local on Jetson Orin)

Verified against PyPI and Hugging Face on this host:
- **`structured-data-models==0.3.0`** (`nvidia/Kumo-Tabular`, OpenMDW-1.1 weights, **ungated**, pure-Python wheel `py3-none-any`, requires `torch>=2.7` → compatible with existing `torch 2.11.0+cu130` on this Orin). Checkpoints: `small/{regressor,classifier}.pt` (~28M params), `medium/{regressor,classifier}.pt` (~62M params).
- **`tabicl==2.2.0`** (`jingang/TabICL`, **ungated**, pure-Python wheel `py3-none-any`). Checkpoints: `tabicl-regressor-v2-20260212.ckpt`, `tabicl-classifier-v2-20260212.ckpt`.
- **Execution runtimes already on host:** PyTorch CUDA (`2.11.0+cu130`), `onnxruntime` (`1.24.4`), TensorRT (`trtexec`), and Rust (`cargo`) for zero-overhead integration into `evo_agent_backend` / `evo_hw`.

### 4-Tier Architecture & Distillation Ladder

| Tier | Model Family | Role & Adaptation Capability | Target Rate & Budget |
|---|---|---|---|
| **Tier 0 (Baselines)** | 1. Analytical `dynamics_impedance.py` (Pinocchio/URDF `J(q)`, `τ_g(q)` + Coulomb)<br>2. Physics-residual Ridge / ElasticNet<br>3. `HistGradientBoosting` / LightGBM & vanilla small MLP (trained directly on hard labels) | Non-ICL reference floor; verifies whether ICL or distillation actually beats simple residual fits. | < 0.2 ms CPU |
| **Tier 1 (Offline ICL Teachers)** | 1. **Kumo Tabular-S (~28M)** (regression: 999 quantiles; classification: calibrated probs)<br>2. **Kumo Tabular-M (~62M)** (offline teacher upper bound, FP16)<br>3. **TabICLv2** (regression + classification, KV-cached) | Zero-shot & few-shot in-context adaptation (new arm, thermal state, gain preset, payload). Generates rich soft targets + uncertainty quantiles (`q10, q50, q90`) for distillation. | Offline / 5–20 Hz supervisory (with context KV-caching & small `N_ctx`) |
| **Tier 2A (Static Distilled Control Students)** | Distilled from Tier 1 soft targets + workspace-manifold synthetic augmentation:<br>1. **Micro-ResMLP** (2–3 layers × 64–128, ~10K–40K params, multi-head `q10/q50/q90`)<br>2. **TabM-tiny** (batch-ensemble $k=4$–$8$ micro-MLP, ~50K–150K params)<br>3. **Compact GBDT** (depth 4–6, 50–150 trees) | Ultra-fast deterministic inference for 100–240 Hz arm/gripper control loops; exportable to ONNX / TensorRT FP16 / pure Rust `f32`. | **p99 ≤ 1.0 ms** (stretch **≤ 0.3 ms** in Rust CPU), **≤ 50 MB RAM** |
| **Tier 2B (Two-Timescale Amortized-ICL Student)** | **Slow context encoder (0.5–5 Hz):** Kumo-S (or distilled set-encoder / online ridge adapter) reads latest $N_{\text{ctx}} \in [64, 256]$ recent proprioceptive rows → emits compact calibration latent $z_{\text{cal}} \in \mathbb{R}^{16}$ (or updated last-layer weights).<br>**Fast control student (100–240 Hz):** Micro-FiLM-MLP modulated by latched $z_{\text{cal}}$. | Preserves **ICL online adaptation** (temperature, gain scale, arm swap, tool mass) while maintaining **sub-millisecond** deterministic control-loop latency. | Fast path **≤ 0.3 ms**; slow refresh **≤ 25 ms** async |

---

## 4. Shared Offline Data Pipeline & Feature Contract (Prerequisite E0)

Before running model comparisons, build one reproducible, read-only preprocessing pipeline in this worktree (`scripts/icl_dynamics/` or `experiments/icl_dynamics/`):

1. **Vectorized Offline URDF Kinematics & Gravity (`urdf_dynamics.py`):**
   - Parse `/home/benson/rax/.local-runtime/towel-fold/physical/production.urdf` (and `left-wrist-305g/loaded-robot.urdf` for loaded runs) into a vectorized NumPy/SciPy 7-DOF serial-chain FK, geometric Jacobian $J_{6\times 7}(q)$ (`LOCAL_WORLD_ALIGNED` in `base_link`), and RNEA gravity torque $\tau_g(q)$ (applying `wrist_model_map` / `joint7_reversed_gravity_offset` where configured).
   - **Verification gate:** Cross-check `J(q)` against `finite_difference_jacobian` (`< 1e-6`) and `τ_g(q)` against `left-wrist-305g/j7-holding-torque-20261115/gravity-fit.json` (`reference_kdl_max_difference_nm`).
2. **Closed-MCAP & Ledger Extractor (`extract_proprio_tables.py`):**
   - Decode closed MCAPs into compact **Parquet** tables at 50 Hz (downsampled/aligned) and native 100/240 Hz (for contact/jaw onset windows), without loading camera images during tabular training (save frame timestamps for visual audit/labeling only).
   - **Core tabular feature set per arm timestamp $t$** (~45–65 numeric features, well within Kumo/TabICL sweet spot):
     - Instantaneous proprioception: $q \in \mathbb{R}^7$, $\dot{q} \in \mathbb{R}^7$, $\ddot{q}_{\text{filt}} \in \mathbb{R}^7$ (causal Savitzky-Golay / EMA), $q_{\text{cmd}} - q \in \mathbb{R}^7$, $\dot{q}_{\text{cmd}} - \dot{q} \in \mathbb{R}^7$, $\tau_{\text{meas}} \in \mathbb{R}^7$.
     - Analytical physics priors: $\tau_g(q) \in \mathbb{R}^7$, $\tau_{\text{meas}} - \tau_g(q)$, analytical `predict_gravity_sag(q)`, analytical `estimate_external_wrench(q)` (6D + null-space residual norm), palm pose $p_{\text{palm}}$, palm velocity $v_{\text{palm}}$, manipulability / $\kappa(J)$.
     - **Short causal temporal / hysteresis descriptors** (critical for stiction & approach-direction sag!): signed approach direction $\operatorname{sign}(q_t - q_{t-\Delta})$ and $\Delta q$, $\Delta \tau$, rolling velocity RMS over $\Delta \in \{20\text{ ms}, 100\text{ ms}, 300\text{ ms}\}$ (strictly causal — no future leakage!).
     - Controller & thermal context (when present; `NaN` otherwise): `kp`, `kd`, `tau_ff_scale`, `T_rotor`, `T_mos`, `time_since_start_s`, `side` (`left`/`right`).
   - **Core jaw stroke table** (per gripper timestamp & per closing stroke): `q_jaw`, `q_cmd_jaw`, `dq_jaw`, `tau_jaw`, `q_cmd - q_jaw`, rolling $\Delta \tau / \Delta q$, peak-so-far effort, palm Z height & normal force proxy, plus visually-verified labels (`retained`, `empty`, `hitch`, `slip`) joined from campaign ledgers and wrist/base frames.

### Leak-Free Validation Protocol (Mandatory for All Experiments)

Never use random row splits on 50–240 Hz telemetry. Every experiment must report metrics across four explicit split regimes:
1. **LOSO (Leave-One-Session / Leave-One-Bag-Out):** Train/context on sessions $1\dots N-1$, test on held-out session $N$.
2. **Temporal Forward / Thermal Drift:** Context from early/cool segments of a run; evaluate on later/hot segments (e.g., J1 heating from 30 °C → 70 °C).
3. **Cross-Arm & Cross-Era Few-Shot Transfer (The Core ICL Test):** Context from Left arm (or Oct pre-sysid bags) + $K \in \{0, 16, 64, 128, 256\}$ calibration rows from Right arm (or Dec post-sysid bags); evaluate on held-out target-arm/era trajectories.
4. **Cross-Payload / Gain Transfer:** Context from unloaded free-space + $K$ rows from `left-wrist-305g` or varied `Kp/Kd` sweeps (`rt-20261112`).

---

## 5. Proposed Experiment Suite (E1–E6)

### E1 — Environment, Feasibility & Jetson Orin Latency/Memory Profiling (Gate First!)
**Goal:** Confirm Kumo Tabular-S/M (`sdm`) and TabICLv2 run cleanly offline on this Orin GPU within memory limits alongside `evo_orchestrator`, and map the raw ICL latency frontier before investing in distillation.
- **Setup:** Dedicated isolated uv venv (`.venv-icl` in this worktree, Python 3.12/3.13 linked to CUDA PyTorch + `structured-data-models==0.3.0` + `tabicl==2.2.0` + `pyarrow` + `lightgbm`). Download checkpoints once to a local offline cache (e.g. `/data/evo-model-cache/icl/` or `~/.cache/huggingface/hub/`), then enforce `HF_HUB_OFFLINE=1` for all runs.
- **Sweep:**
  - Models: `KumoTabular(small)`, `KumoTabular(medium)`, `TabICLv2` (regressor + classifier).
  - Context size $N_{\text{ctx}} \in \{64, 128, 256, 512, 1024\}$; query batch $B \in \{1, 8, 32\}$; `num_estimators` $\in \{1, 2, 4, 8\}$; dtype `fp16` vs `bf16` vs `fp32`; **uncached vs. KV-cached (`fit`/`predict`)**.
- **Metrics:** Prefill/context-encode time (ms), cached single-query p50/p95/p99 latency (ms), peak unified RAM + GPU memory (MiB), CPU thread contention check.
- **Decision output:** Exact latency/memory Pareto table determining whether raw cached Kumo-S can run directly at 5–20 Hz for supervisory tasks (jaw/contact) and establishing the speedup target for Tier 2 distillation.

---

### E2 — Gravity-Sag Estimation (Residual-over-Physics & Hysteresis Adaptation)
**Goal:** Beat analytical `predict_gravity_sag` across all 7 joints (including POS\_FORCE J1–J2 and approach-direction stiction on J4/J7) and test zero-shot adaptation to new gains/payloads.
- **Datasets:**
  - Controlled holds: `left-wrist-305g/gravity-hold-attended` + `j7-holding-torque-20261115` (`train_a/c` → `test_b`, bidirectional `from_low` / `from_high`).
  - Towel folding low-velocity segments (`|dq| <= 0.025 rad/s`): Oct bags (with wire `command_position` + temps) and Dec 1–2 bags (`controller_state` reference minus feedback).
- **Target:** Per-joint static tracking deflection $e_q = q_{\text{cmd}} - q \in \mathbb{R}^7$ (and resulting Cartesian palm sag $J[:3] e_q$ in mm) — formulated both **directly** and as **residual over analytical sag** $\Delta e_q = e_q - \hat{e}_{q,\text{analytical}}$.
- **Ablations:**
  1. Pure analytical `predict_gravity_sag` vs. Ridge/GBDT/MLP vs. Kumo-S/M vs. TabICLv2.
  2. With vs. without **causal approach-direction / hysteresis features** (quantifies how much of the J4/J7 spread is explained by approach history).
  3. **Few-shot ICL transfer:** Train/context on unloaded Oct runs + $K \in \{0, 16, 64, 128\}$ hold samples from loaded `left-wrist-305g` or Dec 2026 bags.
  4. **Uncertainty calibration:** Coverage & sharpness of Kumo's `[q10, q90]` interval on unseen poses.
- **Success gate:** ≥ 50% reduction in held-out per-joint sag RMSE (especially J3/J4/J5/J7) and Cartesian palm Z-sag error (mm) vs. analytical baseline; correct sign across bidirectional holds; well-calibrated 80% empirical coverage in `[q10, q90]`.

---

### E3 — External Wrench Estimation (Free-Space Torque Nulling + Known-Load Recovery)
**Goal:** Because Evo v3 has no 6-axis F/T sensor, learn an adaptive **unloaded inverse-dynamics / friction / thermal / cable-torque model** $\hat{\tau}_{\text{free}}$ via ICL, then recover external wrench via damped projection $J^T \hat{w}_{\text{ext}} = \tau_{\text{meas}} - \hat{\tau}_{\text{free}}$ (and compare against direct wrench residual prediction).
- **Datasets:**
  - **Specificity (zero-load floor):** Known free-space segments from `towel-free-space-20261119`, `actuator-learning-20261021..23`, and verified hover/withdraw segments of Oct + Dec towel folds (true $w_{\text{ext}} \equiv 0$).
  - **Sensitivity (known physical load):** Unloaded holds/trajectories as context → evaluate on `left-wrist-305g` loaded holds (**known +162.71 g = −1.596 N in base Z**!).
  - **Thermal drift test:** Early cool windows (30–40 °C) in context → late hot windows (55–70 °C) in query on Oct bags (`2026-10-19T23-13Z`, `2026-10-20T23-42Z`).
  - **Exact 6D synthetic stress test:** Inject known 6D wrenches $\tau = \tau_{\text{real\_free}} + J^T w_{\text{true}}$ onto real recorded free-space trajectories to measure exact 6D RMSE and null-space rejection.
- **Ablations:**
  1. Analytical `estimate_external_wrench` (URDF gravity + static Coulomb `tanh`) vs. learned $\hat{\tau}_{\text{free}}$ (GBDT, MLP, Kumo-S, TabICLv2) → $J^{\dagger T}(\tau_{\text{meas}} - \hat{\tau}_{\text{free}})$.
  2. Context selection strategies for ICL: random subsample vs. **k-NN / pose-space coreset** vs. **recent sliding window (last 30–60 s of free-space motion)** to track thermal drift!
  3. With vs. without `T_rotor`/`T_mos` and `q_cmd - q` features.
- **Success gate:** ≥ 50% reduction in free-space false-force RMS (N) on held-out trajectories while recovering the known −1.60 N wrist payload delta within ±0.35 N (≥ 80% sensitivity) and bounded drift under J1 heating.

---

### E4 — Contact-Onset & Slip Detection (Quantile-Residual vs. Supervised ICL)
**Goal:** Replace the brittle fixed `0.5 N` threshold in `identify_contact_impedance` with an uncertainty-aware, pose-normalized contact detector that works reliably during towel table-seating and cloth lifting.
- **Datasets & Labeling:**
  - `towel-retention-20261130` (`2026-11-30T19-18Z_run-0000` + `bare-approach-*` / `bare-seat-hover-*` / `contact-progression.jpg`), `towel-free-space-20261119` (`contact-backoff.json` vs `cloth-hover`), and Dec 1–2 towel seating/lift segments aligned with `mcp.jsonl` action boundaries & `/base/image/compressed` frames.
  - Create a small, clean **gold-labeled contact timeline** (~30–60 approach/contact/withdraw events) by annotating contact onset timestamps from synchronized camera frames + kinematic Z-plane intersection + abrupt velocity/effort inflections, strictly separating annotation sessions from evaluation sessions.
- **Two ICL Formulations to Compare:**
  1. **Zero-label Conformal / Quantile Residual Detector (Unsupervised in target contact domain!):** Use Kumo-S regressor from E3 conditioned *only* on free-space context rows. Compute online normal-projected z-score $z_{\text{contact}}(t) = \frac{F_{z,\text{meas}} - \hat{F}_{z,q50}}{\max(\hat{F}_{z,q90} - \hat{F}_{z,q10}, \epsilon)}$ plus short-window CUSUM / Page-Hinkley trigger. Needs **zero labeled contact examples** to deploy on a new table or cloth!
  2. **Few-shot Supervised ICL Classifier:** Feed 10–30 labeled contact vs. free-space event windows as context to `KumoTabular(classifier)` / `TabICLv2(classifier)` on causal rolling window features (50–250 ms) to predict `free_space | table_contact | cloth_contact | slip`.
- **Metrics:** Event-level PR-AUC, **false-positive rate in free space (FP / minute)**, and **median / p90 onset detection latency (ms)** vs. `identify_contact_impedance` (`|ΔF_z| >= 0.5 N`).
- **Success gate:** ≥ 2× reduction in free-space FP/min at ≤ 50 ms onset latency, and preserved discrimination between soft cloth contact and rigid table contact.

---

### E5 — Jaw-Impedance & Early Grasp-Outcome Classification
**Goal:** Improve `identify_jaw_impedance` to reliably classify `empty | cloth_bite | high_friction_hitch | slip_detected` and estimate continuous jaw compliance—specifically testing **early online detection during jaw closure (before lift)** so RAX can re-grasp immediately instead of lifting empty air.
- **Datasets & Independent Ground Truth:**
  - Dec 1–2 towel campaigns (`2026-12-02T03-29Z_run-0000` joined with campaign ledgers: `left_lift_retained`, `left_pull_retained`, `measured_closed_jaw_rad`, `before_close_id` / `after_lift_id` RGB frames).
  - Oct 19–20 manual & RAX folds (`2026-10-19T22-31-00Z_manual-fold`, `2026-10-19T23-13Z`, `2026-10-20T23-42Z`, which include **30 Hz wrist cameras** directly showing jaw-cloth contact!).
  - Nov 30 `towel-retention-20261130` (explicit bare-table vs. towel retention trials).
- **Tasks:**
  1. **Full-stroke classification & effective stiffness regression:** Predict visually-verified grasp class and apparent stiffness $k_{\text{jaw}}$ (N·m/rad), comparing against the thresholded `identify_jaw_impedance` heuristic (and directly checking the failure modes seen in `run-0000_20.json`).
  2. **Early-prefix online prediction:** Evaluate accuracy/AUROC as a function of elapsed closure fraction ($25\%, 50\%, 75\%, 100\%$ of closing stroke, or $50, 100, 200\text{ ms}$ post-command).
  3. **Few-shot ICL calibration to gripper baseline drift:** Put 5–10 **empty-air calibration closes** from the current session into the ICL context so the model automatically compensates for `empty_baseline_rad` drift, finger-pad wear, and gripper `kp/kd` scaling (`evo_set_impedance`).
- **Metrics:** Macro-F1, balanced accuracy, empty-vs-bite AUROC at 50% and 100% closure, slip detection precision/recall, and jaw stiffness MAE.

---

### E6 — Distillation & Controls Deployment Benchmarking (The Speed-Accuracy Frontier)
**Goal:** Distill the best Tier 1 ICL teacher(s) from E2–E5 into compact, deterministic models fast enough for 100–240 Hz Evo controls and benchmark every deployment target on this Jetson Orin.
- **Distillation Experiments:**
  1. **Offline Knowledge Distillation (KD) with Teacher Data Augmentation:**
     - Use Kumo-S/M teacher to generate soft targets (`q10, q50, q90` for regression; calibrated logits for classification) on real trajectories **plus** physically plausible local perturbations around the workspace manifold (e.g., $\pm \delta q$, $\pm \delta \dot{q}$, varied `kp/kd`).
     - Train **Micro-ResMLP** (10K–40K params), **TabM-tiny** (50K–150K params), and **Compact GBDT** (depth 4–6, 50–150 trees) with pinball / KL distillation loss vs. direct hard-label training (explicitly measuring **distillation gain over direct training**!).
  2. **Two-Timescale Context-Conditioned Distillation (Amortized ICL):**
     - Train a **FiLM-Micro-MLP** whose 16D modulation vector $z_{\text{cal}}$ is inferred from a small set of recent context rows (either via a tiny DeepSets/attention context encoder trained to match Kumo-S's per-session adaptation, or via a frozen-feature online Ridge/Bayesian linear last layer updated at 1–5 Hz).
     - Test on the **Cross-Arm / Cross-Era / Cross-Payload transfer splits** from E2–E3 to verify whether amortized ICL retains Tier 1's few-shot adaptation at Tier 2A's latency!
  3. **Runtime Export & Hardware-in-the-Loop Timing (Jetson Orin):**
     - Export winning students to:
       - **ONNX Runtime CPU** (`onnxruntime 1.24.4`, single-thread & 2-thread)
       - **TensorRT FP16** (`trtexec` on Orin GPU)
       - **Pure Rust `f32` micro-inference** (small standalone crate benchmarked with `cargo bench` — zero Python, zero GIL, zero GPU contention, ready to link into `evo_agent_backend` or `evo_hw`).
     - Measure p50 / p99 / max jitter latency (μs), peak RSS/VRAM, and thermal stability over 10,000 back-to-back ticks.
- **Success gate:** Distilled student retains **≥ 95% of Tier 1 ICL accuracy improvement** over the analytical baseline while hitting **p99 ≤ 1.0 ms** (target **≤ 0.3 ms** in Rust CPU) and **≤ 50 MB RAM**.

---

## 6. Recommended Execution Order & Milestones

| Phase | Deliverables | Exit Gate |
|---|---|---|
| **Phase 1 (E0 + E1)** | Isolated `.venv-icl` with offline Kumo-S/M & TabICLv2 weights; verified vectorized URDF `J(q)`/`τ_g(q)`; Parquet dataset builder over Oct/Nov/Dec bags + 305g holds; Orin latency/memory benchmark table. | `HF_HUB_OFFLINE=1` inference verified; URDF matches `gravity-fit.json` & `finite_difference_jacobian`; clear Orin latency budget established. |
| **Phase 2 (E2 + E3)** | Gravity-sag & free-space wrench benchmarks across LOSO, thermal-drift, cross-arm, and +305g payload splits (Analytical vs. Classical vs. Kumo-S/M vs. TabICLv2). | Clear verdict on whether ICL beats analytical + classical baselines and where few-shot context matters most. |
| **Phase 3 (E4 + E5)** | Contact-onset (quantile-residual vs. supervised ICL) and jaw-impedance / early-grasp classification benchmarks with visually-audited event timelines. | Quantified false-positive reduction, onset latency, and early-grasp accuracy vs. `dynamics_impedance.py`. |
| **Phase 4 (E6)** | Teacher-to-student distillation (Micro-ResMLP, TabM-tiny, FiLM-MLP, GBDT) + ONNX / TRT / pure-Rust timing benchmarks + integration recommendation for `rax` (`dynamics_impedance.py`) and `evo` (`evo_agent_backend/src/dynamics.rs`). | Pareto frontier report showing best accuracy-per-microsecond estimator ready for shadow deployment. |
