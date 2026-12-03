# Phase 3 Results: E4 Contact-Onset, E5 Jaw-Impedance & Seldon-Mini (E1–E5) Synthesis

> **Worktree:** `/home/benson/rax-icl-dynamics` (branch `benson/icl-proprioceptive-dynamics`)
> **Code implemented via:** Codex CLI (`gpt-6.2-astra`, `model_reasoning_effort="xhigh"`, `service_tier="fast"`)
> **Strict Offline Gate:** `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` + `allow_auto_download=False` on Jetson Orin NX 16 GB GPU (`318.5 MiB` peak CUDA VRAM in E4, `194.5 MiB` in E5 — well below the 600 MiB budget).
> **Artifacts:**
> - Code: `experiments/icl_dynamics/{models.py,phase3_data.py,phase3_eval.py,run_e4_contact_onset.py,run_e5_jaw_impedance.py,benchmark_icl_orin.py,phase2.py,run_e2_gravity_sag.py,run_e3_external_wrench.py,urdf_dynamics.py}`
> - Tests: `local_tests/unit/test_icl_{urdf_dynamics,dataset_pipeline,phase2_e2_e3,phase3_e4_e5}.py` (**51/51 passing on live Orin CUDA**, including Kumo-S, TabICLv2, and Seldon-Mini GPU offline tests)
> - Raw outputs (gitignored under `.local-data/`):
>   - `.local-data/phase1/{e1_seldon_mini.json,e2_seldon_mini.json,e3_seldon_mini.json}`
>   - `.local-data/phase3/{trial5_arm_samples.parquet,contact_events.parquet,jaw_strokes_clean.parquet,contact_manifest.json,e4_contact_onset_results.json,e4_contact_onset_pareto.svg,e5_jaw_impedance_results.json,e5_jaw_impedance_curves.svg}`

---

## 1. Executive Gate Summary

| Experiment / Gate | Target Gate | Measured Result | Verdict |
|---|---|---|---|
| **Seldon-Mini E1 Orin Latency & VRAM** | Competitive with ~28M Kumo-S / TabICLv2 strictly offline | **28.4M reg / 27.4M clf** runs via direct `Seldon.encode_context`/`predict_query`: **`87.2–97.0 ms` p50** (`B=1`, `N_ctx=64..512`, `143–196 MiB` VRAM), **`118.8–250.5 ms` `fit`** (~7× faster than TabICLv2), and **`95.7 ms` p50 for 4 batched targets** (`222 MiB` VRAM). | **STRONG PASS** |
| **Seldon-Mini E2 & E3 Addendum** | Apples-to-apples vs. Kumo-S/M & TabICLv2 on Phase 2 splits | **New #1 on E2 pre-motion LOSO** (`0.00242 rad`, `80.4%` cov; right arm `0.538 mm` 3D), **new #1 on E3 hot rolling-window thermal drift** (`3.38 N` vs `3.47 N` TabICLv2, `3.88 N` Kumo-S, `20.54 N` calibrated physics — **6.1× lower**), ties Kumo-S/M on E2 few-shot (`0.0042 rad` @ `K=128`) & residual-over-physics (`0.00441 rad`). Kumo-S remains #1 on E2 `+measured_effort` (`0.00089` vs `0.00117`) and E3 free-space specificity (`7.94 N` vs `10.06 N`). | **STRONG PASS** |
| **E4.1 Zero-label Quantile-Residual Contact-Onset** | ≥ 2× lower free-space FP/min at ≤ 50 ms onset latency | All 5 zero-label ICL quantile-CUSUM detectors beat `analytical_identify_contact` (**PR-AUC `0.567–0.584` vs `0.485`**, **AUROC `0.632–0.654` vs `0.486`**) and `calibrated_physics_cusum` (`0.533 / 0.581`), cutting rigid-table latency ~2× (`366 → 173–204 ms` at ~85% recall). **However, NO zero-label single-axis `F_z` detector hits `<= 50 ms` or 2× FP/min at 90% recall** (`42.5–55.7` vs `58.9 FP/min`, `333–434 ms`) because `1.5–5.0 N` soft-cloth ramps start at `0.25–0.83 N` at 50 ms — 10× below Evo v3's `~7.9 N` free-space `F_z` noise floor. | **PARTIAL / DIAGNOSTIC (Gate missed by physics floor)** |
| **E4.2 Real Dec 1–2 Contact Events (6 sessions incl. Trial 5)** | Reduced free-space false alarms on live towel sessions | **`residual_kumo_s_z` cuts real Dec free-space FP/min by `5.0×`** (`62.2 → 12.4 FP/min`) and **`residual_seldon_mini_z` by `4.2×`** (`62.2 → 14.8 FP/min`) vs. `analytical_delta_fz` (`62.2`) & `lgbm` (`63.3`). Cross-session supervised LOSO overfits session height (`AUROC 0.33–0.51` across 6 sessions), proving contact features must be session-baseline-referenced. | **PASS (FP/min) / DIAGNOSTIC (LOSO)** |
| **E4.3 Few-Shot 4-Class Contact Regime (`free \| soft_cloth \| rigid_table \| slip`)** | Preserved soft-cloth vs. rigid-table discrimination | **Decisive ICL win:** at `K = 32` (8 windows/class), `kumo_m_cls` hits **`0.857` macro-F1 (`91.1%` soft-vs-rigid)** and `kumo_s_cls` **`0.847` (`91.1%`)** vs `mlp` `0.611`, `logistic` `0.588`, and `lgbm` `0.100` (collapsed!). At `K = 64`: `kumo_m_cls` **`0.885` F1 (`92.6%`)**, `kumo_s_cls` **`0.879` (`93.3%`)**, `tabicl_v2_cls` `0.852` (`91.1%`), `seldon_mini_cls` `0.833` (`87.2%`) vs `lgbm` `0.724` (**+0.16 F1 margin**). | **STRONG PASS** |
| **E5.1 Early-Prefix Jaw Grasp Classification & Stiffness** | Early pre-lift grasp outcome (`25/50/75/100%`, `100–1000 ms`) & stiffness MAE | **Huge pre-lift win:** at just **`t100ms`–`t250ms`** post-command, **`seldon_mini_cls` (`0.742` F1 / `0.977` empty-vs-bite AUROC @ 250 ms)** and **`kumo_m_cls` (`0.710` F1 / `0.972` AUROC @ 100 ms; `0.980` @ 250 ms)** crush `analytical_prefix` (`0.371–0.427` F1 / `0.545–0.571` AUROC — **+0.41 AUROC**!). For stiffness at `100–250 ms`, analytical polyfit is undefined on `75–92%` of strokes while ICL gives finite calibrated intervals (`75–82%` cov, `R²_log = 0.24–0.26`). | **STRONG PASS** |
| **E5.2 Gripper Drift, Cross-Era Transfer & Dec Trial 5 Retention** | Robustness to `empty_baseline_rad` drift + real Dec retention | Under `δq ∈ ±0.03 rad` + `kp` gain `0.75/1.25×` drift (`K=0`), `analytical_fixed` collapses (`0.638` AUROC, down to `0.538`), while `kumo_m_cls` stays at **`0.919` AUROC** and `logistic` at `0.965`. On `dec→oct` (`jaw_only`), Kumo-S/M & normalized Seldon-Mini hit **`1.000` AUROC** (vs `0.500` LGBM). On `oct→dec` (`jaw_plus_arm`), just **`K = 2` Dec empty closes** lift `kumo_s_cls` AUROC **`0.588 → 0.824`** (`lgbm` `0.500 → 0.853`) while exposing Trial 5's `0.002 rad` single-layer pinch margin (`q_end = -0.0441` vs `-0.0424` empty). | **PASS** |

---

## 2. Three-Way Tabular ICL Model Comparison Across E1–E5 (Adding Seldon-Mini)

All three ~28M open-weight tabular ICL models run strictly offline (`HF_HUB_OFFLINE=1`) on Jetson Orin NX 16 GB well under `600 MiB` peak CUDA VRAM. (`Seldon-Mini` runs directly via `neuralk_oss.model.seldon.Seldon.encode_context`/`predict_query` to avoid `neuralk-oss==0.4.0`'s `sdm==0.2.1` wrapper conflict with `sdm==0.3.0`.)

### 2.1 E1 Orin Latency & Memory (`N_ctx = 256`, `D = 48`, `B = 1` query)

| Model | Params | Single-Target `fit` (ms) | Single-Target `predict` p50 (ms) | Multi-Target Batched `predict` p50 (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| **`Kumo-S` (`fast`, fp16-cast)** | 28.5M | 135.7 | **91.3** | **125.0** *(7 targets)* | **157** *(~450 7-DOF)* |
| **`Seldon-Mini` (fp16 autocast)** | 28.4M reg / 27.4M clf | 169.0 *(118.8 @ N=128)* | 97.0 *(87.2 @ N=512)* | **95.7** *(4 targets)* / 294.8 *(7 targets, 3/batch)* | **160** *(222 4-DOF, 254 7-DOF)* |
| **`Kumo-M` (`fast`, fp16-cast)** | ~90M | 198.0 | 124.7 | — | 338 |
| **`TabICLv2` (`kv_cache=True`)** | 27.6M | 1,807.0 | 115.0 | *(sequential)* | ~420 |
| **Control Student `Micro-ResMLP` (ORT CPU-1t)** | 11.6K | — | **0.036** *(0.126 p99)* | **0.036** *(all 7 joints)* | CPU (~18 MB RSS) |

*Takeaway:* `Seldon-Mini` matches `Kumo-S`'s interactive latency and VRAM footprint (`~90–97 ms`, `150–254 MiB`, ~7–10× faster context refresh than TabICLv2), with an especially fast 4-target batch mode (`95.7 ms`, `222 MiB`). Both are ideal **Tier 1 offline teachers / slow 0.5–5 Hz calibrators** for Phase 4 distillation into 36–59 μs students.

### 2.2 Seldon-Mini Addendum on Phase 2 (E2 Gravity-Sag & E3 External Wrench)

| Suite / Metric | `calibrated_physics` | `lgbm` | `tabicl_v2` | `kumo_s_fast` | `kumo_m_fast` | **`seldon_mini`** |
|---|---:|---:|---:|---:|---:|---:|
| **E2.1 `dec_towel` LOSO `state` RMSE (rad)** | 0.00523 | 0.00314 | 0.00248 | 0.00257 | 0.00246 | **0.00242** *(80.4% cov)* |
| **E2.1 Right Arm Palm 3D Sag (mm)** | 1.07 | 0.61 | 0.57 | 0.59 | 0.60 | **0.538** |
| **E2.1 `+measured_effort` RMSE (rad)** | 0.00523 | 0.00259 | 0.00141 | **0.00089** | — | 0.00117 |
| **E2.3 Residual-over-Physics RMSE (rad)** | — | 0.00487 | — | 0.00442 | — | **0.00441** |
| **E2.4 Few-Shot Transfer Mean (`K=16 / 64 / 128`)** | .0107 / .0094 / .0084 | .0078 / .0071 / .0064 | .0071 / .0067 / .0060 | .0057 / .0050 / .0043 | **.0053 / .0048** / .0045 | .0055 / **.0048 / .0042** |
| **E3.1 Free-Space LOSO `uniform` Force RMS (N)** | 9.90 | 10.69 | 10.52 | **7.94** *(80.6% cov)* | 8.48 *(80.8% cov)* | 10.06 *(76.4% cov)* |
| **E3.3 Hot Thermal Drift `recency` Force RMS (N)** | 20.54 | 5.87 | 3.47 | 3.88 | — | **3.38** *(0.381 N·m)* |
| **E3.4 6D Synthetic Wrench Mean Force RMS (N)** | **13.13** | 16.14 | 20.12 | 15.39 | 16.15 | 18.96 |

*Takeaway:* **Kumo-S and Seldon-Mini are remarkably complementary teachers:** `seldon_mini` edges out everyone on pre-motion gravity sag (`0.00242 rad`, `0.538 mm` right palm 3D), rolling-window hot thermal drift (`3.38 N`), and ultra-early `250 ms` jaw grasp classification (`0.742` F1), whereas `kumo_s_fast`/`kumo_m_fast` lead on free-space wrench specificity (`7.94 N`), 6D wrench recovery (`15.39 N`), online effort-assisted sag (`0.00089 rad`), and 4-class few-shot contact regime classification (`0.885` F1).

---

## 3. Phase 3 Dataset Audit (Including Trial 5 Real Towel Retention)

Built via `experiments/icl_dynamics/phase3_data.py` into `.local-data/phase3/`:
- **Trial 5 (`20261202T233423Z_fold_towel_884fdf`):** Extracted **`157,402` aligned 50 Hz arm rows** from closed MCAP segments `2026-12-02T03-29Z_run-0000_{103,104,105}.mcap` (skipping the live open `_108.mcap`!). This trial is the robot's first visually & proprioceptively verified single-corner towel pinch, lift, pull, and safe release (`proprioceptive_contact_drop_nm = 1.93`, `left_lift_retained = True`, `left_pull_retained = True`).
- **Audited Real Contact Events (`contact_events.parquet`):** **`22` non-overlapping windows** across **6 independent Dec sessions** (`v4_p1`: 2, `v6_p2`: 3, `v7_p2b`: 5, `v7_p2c`: 2, `v7_p2d`: 4, Trial 5 `884fdf`: 6 — including `t5-l-hover`, `t5-pinch-pre`, `t5-pinch-touch` vs. `t5-pinch-seat`, `t5-pinch-on-cloth`, `t5-p3-down2`), with `0` unavailable contact onsets.
- **Trimmed Active-Stroke Jaw Table (`jaw_strokes_clean.parquet`):** Fixed the Phase 1 segmentation artifact (which stretched Dec strokes across `130–358 s` idle plateaus) to **`94` active closing strokes** (`0.48–8.00 s`: `45` `dec_towel`, `41` `oct_damiao`, `8` `dec_towel_trial5`), with **`21` physically audited Dec closes** (`3` `empty_air`, `16` `seated_empty`, `2` `cloth_retained`) and strictly causal prefixes (`p25/p50/p75/p100` + `t100ms/t250ms/t500ms/t1000ms`).

---

## 4. Detailed E4 Contact-Onset Results (`318.5 MiB` peak CUDA VRAM)

### Suite 4.1 — Zero-Label Conformal / Quantile-Residual Detector (74.4 min Real Free Space, 1,350 Exact-Onset Events)

| Detector (Zero Contact Labels!) | Event PR-AUC | Event AUROC | Default FP/min | Default Recall | Default Med. Latency (ms) | ~85% Recall FP/min | ~85% Recall Med. / Rigid Lat. (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `analytical_identify_contact` (`\|ΔF_z\| ≥ 0.5 N`) | 0.485 | 0.486 | 58.95 | 0.896 | 433.4 | 57.05 *(88.5%)* | 433.3 / 333.9 |
| `calibrated_physics_cusum` | 0.533 | 0.581 | 49.73 | 0.895 | 366.7 | 41.95 *(86.1%)* | 375.1 / 268.8 |
| `seldon_mini_quantile_cusum` | 0.567 | 0.633 | **42.51** | 0.867 | 366.7 | **36.96** *(84.7%)* | **333.3** / 232.7 |
| `residual_seldon_mini_quantile_cusum` | 0.570 | 0.637 | 43.19 | 0.871 | 355.9 | 37.36 *(84.5%)* | **333.3** / **200.0** |
| `kumo_s_quantile_cusum` | 0.570 | 0.632 | 47.34 | 0.884 | 370.8 | 39.72 *(86.1%)* | 365.3 / 233.3 |
| **`residual_kumo_s_quantile_cusum`** | 0.576 | 0.644 | 46.60 | 0.888 | 366.7 | 38.35 *(85.9%)* | 337.4 / 203.6 |
| **`tabicl_v2_quantile_cusum`** | **0.584** | **0.654** | 45.10 | 0.886 | **354.2** | 37.15 *(85.3%)* | **333.3** / **172.9** |

*Physical diagnosis:* All ICL quantile-residual CUSUM detectors clearly beat both raw analytical (`+0.085–0.099` PR-AUC, `+0.15–0.17` AUROC) and calibrated physics (`+0.037–0.051` PR-AUC), and halve rigid-table detection latency (`366 → 173–204 ms`). However, **the `<= 50 ms` / `2× FP/min` gate is unreachable for any single-axis `F_z`-only zero-label detector** on dynamic Evo v3 trajectories because: (a) soft-cloth contact ramps (`1.5–5.0 N` over 300 ms) reach only `0.25–0.83 N` at `t = 50 ms`, roughly **10× below Evo v3's `~7.9 N` free-space `F_z` noise floor**; and (b) projecting noisy joint torques through near-singular `(J^T)^+` amplifies Z-axis spikes. Using multi-axis joint-space / window features (Suite 4.3) resolves this dramatically.

### Suite 4.2 — Real-Robot Dec 1–2 Contact Detection (LOSO Across 6 Independent Sessions, Including Trial 5)

| Mode | Model | `n` Events | Free-Space FP/min | FP Reduction vs. Analytical | Event PR-AUC | Event AUROC |
|---|---|---:|---:|---:|---:|---:|
| Zero-label | `analytical_delta_fz` | 22 | 62.20 | 1.0× | 0.639 | 0.330 |
| Zero-label | `calibrated_physics_z` | 12 | 42.05 | 1.5× | **0.728** | **0.531** |
| Zero-label | **`residual_kumo_s_z`** | 12 | **12.37** | **5.0×** | 0.579 | 0.281 |
| Zero-label | **`residual_seldon_mini_z`** | 12 | **14.84** | **4.2×** | 0.645 | 0.469 |
| Supervised LOSO | `logistic` / `mlp` / `kumo_s_cls` | 22 | 19.99 | 3.1× | 0.553–0.698 | 0.330–0.509 |
| Supervised LOSO | `kumo_m_cls` / `tabicl_v2_cls` / `seldon_mini_cls` | 22 | 25.55–28.88 | 2.2–2.4× | 0.574–0.659 | 0.357–0.455 |
| Supervised LOSO | `lgbm` | 22 | 63.31 | 1.0× | 0.636 | 0.500 |

- **Trial 5 Audit:** Zero-label `residual_kumo_s_z` and `residual_seldon_mini_z` triggered cleanly on `t5-pinch-seat` (`z = 9.53 / 10.87`) and `t5-pinch-on-cloth` (`z = 2.44 / 3.98`) while cutting overall Dec free-space false alarms **`4.2–5.0×`** (`62.2 → 12.4–14.8 FP/min`). Both missed `t5-p3-down2` (`z = 0.47 / 1.47`) because the arm was already near-seated from `t5-pinch-on-cloth` (whose unloading contaminated the rolling baseline), and fired on the fast downward transition `t5-pinch-pre`. Cross-session supervised LOSO (`n = 20` training windows across 5 sessions at wildly varying heights `0.65–1.08 m`) overfit session-specific baselines, underscoring that real deployment should use **same-session pre-descent free-space calibration**.

### Suite 4.3 — Few-Shot 4-Class Contact Regime Discrimination (`free_space | soft_cloth | rigid_table | slip`, 5,400 Held-Out Windows)

| Context `K` *(total across 4 classes)* | Model | 4-Class Macro-F1 | Balanced Acc. | Soft-Cloth vs. Rigid-Table Pairwise Acc. | Free-Space F1 | Soft-Cloth F1 | Rigid-Table F1 | Slip F1 | Log-Loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`K = 16`** *(4/class)* | `lgbm` | 0.1000 *(collapse)* | 0.2500 | 0.0000 | 0.400 | 0.000 | 0.000 | 0.000 | 1.386 |
| | `logistic` | 0.5227 | 0.5244 | 0.7892 | 0.558 | 0.461 | 0.556 | 0.516 | 1.397 |
| | `mlp` | 0.5346 | 0.5370 | 0.7737 | 0.552 | 0.427 | 0.538 | 0.621 | 5.305 |
| | `seldon_mini_cls` | 0.6449 | 0.6674 | 0.8018 | 0.761 | 0.556 | 0.511 | **0.752** | 0.859 |
| | `tabicl_v2_cls` | 0.6853 | 0.6952 | **0.8540** | 0.796 | 0.688 | **0.551** | 0.706 | 0.830 |
| | **`kumo_s_cls`** | 0.7030 | 0.7156 | 0.8422 | 0.809 | 0.711 | 0.542 | 0.749 | 0.771 |
| | **`kumo_m_cls`** | **0.7194** | **0.7339** | 0.8353 | **0.861** | **0.718** | 0.546 | **0.752** | **0.675** |
| **`K = 32`** *(8/class)* | `lgbm` | 0.1000 *(collapse)* | 0.2500 | 0.0000 | 0.400 | 0.000 | 0.000 | 0.000 | 1.386 |
| | `logistic` / `mlp` | 0.5882 / 0.6109 | 0.5887 / 0.6159 | 0.8153 / 0.7846 | 0.597 / 0.628 | 0.496 / 0.498 | 0.593 / 0.581 | 0.668 / 0.736 | 1.258 / 4.018 |
| | `seldon_mini_cls` | 0.7910 | 0.7954 | 0.8463 | 0.925 | 0.780 | 0.652 | 0.807 | 0.553 |
| | `tabicl_v2_cls` | 0.8134 | 0.8167 | 0.8579 | 0.950 | 0.818 | 0.672 | 0.814 | 0.452 |
| | **`kumo_s_cls`** | 0.8472 | 0.8506 | **0.9106** | 0.956 | 0.879 | **0.723** | 0.831 | 0.386 |
| | **`kumo_m_cls`** | **0.8573** | **0.8611** | **0.9106** | **0.974** | **0.900** | 0.722 | **0.833** | **0.348** |
| **`K = 64`** *(16/class)* | `logistic` / `mlp` / `lgbm` | 0.6025 / 0.6496 / 0.7239 | 0.6020 / 0.6494 / 0.7256 | 0.8269 / 0.8549 / 0.8377 | 0.602–0.833 | 0.554–0.704 | 0.571–0.646 | 0.682–0.766 | 0.846–4.078 |
| | `seldon_mini_cls` | 0.8334 | 0.8356 | 0.8722 | 0.965 | 0.850 | 0.693 | 0.826 | 0.388 |
| | `tabicl_v2_cls` | 0.8517 | 0.8544 | 0.9114 | 0.957 | 0.880 | 0.731 | 0.839 | 0.343 |
| | **`kumo_s_cls`** | 0.8787 | 0.8807 | **0.9333** | 0.971 | **0.915** | 0.772 | 0.857 | 0.287 |
| | **`kumo_m_cls`** | **0.8850** | **0.8865** | 0.9262 | **0.977** | 0.912 | **0.784** | **0.868** | **0.274** |

*Takeaway:* This is the **single cleanest demonstration of tabular ICL superiority in the entire project**. With just 8–16 labeled windows per contact regime (`K = 32–64`), **all four tabular ICL models crush classical ML by +0.11 to +0.28 Macro-F1** (with LightGBM unable to even split trees below `K = 64`!), achieving **`91.1–93.3%` soft-cloth vs. rigid-table discrimination** and **`0.971–0.977` free-space F1** with well-calibrated probabilities (`0.274` log-loss vs `4.08` for MLP).

---

## 5. Detailed E5 Jaw-Impedance & Early Grasp-Outcome Results (`194.5 MiB` peak CUDA VRAM)

### Suite 5.1a — Early-Prefix Online Grasp Classification (94 Trimmed Active Strokes, LOEO, `jaw_only`)

| Prefix *(Strictly Causal!)* | `analytical_prefix` *(F1 / AUROC)* | `logistic` *(F1 / AUROC)* | `lgbm` *(F1 / AUROC)* | `mlp` *(F1 / AUROC)* | `kumo_s_cls` *(F1 / AUROC)* | `kumo_m_cls` *(F1 / AUROC)* | `tabicl_v2_cls` *(F1 / AUROC)* | **`seldon_mini_cls`** *(F1 / AUROC)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`t100ms`** *(0.1 s)* | 0.371 / 0.545 | 0.580 / 0.854 | 0.614 / 0.962 | 0.615 / 0.822 | 0.691 / 0.966 | **0.710** / 0.972 | 0.695 / 0.972 | 0.695 / **0.974** |
| **`t250ms`** *(0.25 s)* | 0.427 / 0.571 | 0.629 / 0.928 | 0.698 / 0.969 | 0.591 / 0.877 | 0.700 / 0.961 | 0.707 / **0.980** | 0.696 / 0.961 | **0.742** / 0.977 |
| **`t500ms`** *(0.5 s)* | 0.455 / 0.660 | 0.539 / 0.803 | **0.737** / 0.950 | 0.524 / 0.764 | 0.719 / **0.974** | 0.694 / 0.972 | 0.718 / 0.957 | 0.693 / **0.974** |
| **`t1000ms`** *(1.0 s)* | 0.571 / 0.667 | 0.578 / 0.904 | 0.761 / 0.962 | 0.628 / 0.846 | **0.772** / 0.974 | 0.768 / **0.982** | 0.756 / 0.980 | 0.708 / 0.977 |
| **`p25`** *(25% stroke)* | 0.626 / 0.647 | 0.698 / 0.873 | 0.670 / 0.955 | 0.638 / 0.881 | 0.700 / 0.979 | 0.726 / **0.985** | 0.682 / 0.972 | **0.734** / **0.985** |
| **`p50`** *(50% stroke)* | 0.700 / 0.660 | 0.616 / 0.922 | 0.660 / 0.959 | 0.634 / 0.857 | **0.710** / 0.975 | 0.697 / 0.973 | 0.690 / 0.975 | 0.678 / **0.980** |
| **`p75`** *(75% stroke)* | 0.835 / 0.771 | 0.615 / 0.933 | 0.619 / 0.961 | 0.657 / 0.862 | **0.711** / 0.993 | 0.661 / 0.982 | **0.711** / **0.994** | 0.701 / 0.992 |
| **`p100`** *(100% stroke)* | *(target def.)* | 0.714 / 0.970 | 0.745 / 0.972 | 0.630 / 0.882 | 0.762 / **0.986** | 0.783 / 0.985 | 0.777 / 0.985 | **0.795** / 0.985 |

- **Ablation (`jaw_only` vs. `jaw_plus_arm` at `p100`):** Adding arm seating features boosts macro-F1 for `kumo_s_cls` (`0.762 → 0.780`), `kumo_m_cls` (`0.783 → 0.791`), `tabicl_v2_cls` (`0.777 → 0.788`), `lgbm` (`0.745 → 0.770`), and `mlp` AUROC (`0.882 → 0.953`).

### Suite 5.1b — Early-Prefix Jaw Stiffness Regression (`k_jaw`, 61 Positive-Stiffness Strokes, LOEO)

- At **`t100ms`** and **`t250ms`**, `identify_jaw_impedance`'s linear polyfit is **undefined on 92% (`5/61` defined) and 75% (`15/61` defined)** of strokes because the jaw has not yet accumulated ≥ 2 loaded ticks above `0.08 Nm`.
- All four tabular ICL regressors predict **100% (`61/61`) of strokes** with well-calibrated 80% intervals: at **`t250ms`**, `kumo_s_reg` (`log-MAE = 0.725`, `R²_log = 0.264`, `77.0%` cov), `seldon_mini_reg` (`0.763`, `R²_log = 0.259`, **`82.0%` cov**), `kumo_m_reg` (`0.803`, `R²_log = 0.244`, **`82.0%` cov**), and `tabicl_v2_reg` (`0.771`, `R²_log = 0.203`) vastly outperform `ridge` (`R² = -0.090`) and `mlp` (unstable `R² = -2.71`). Once `p75` is reached, `analytical_prefix` polyfit dominates (`R²_log = 0.903`) — validating a **hybrid early-ICL → late-physics handoff**.

### Suite 5.2 — Gripper Drift Stress Test, Cross-Era Transfer & Trial 5 Retention Audit

1. **Controlled Baseline Drift (`δq ∈ {±0.015, ±0.030} rad`) + `kp` Gain Scaling (`0.75×, 1.25×`), `K = 0` (`n = 62` strokes, mean across all 8 perturbations):**
   - `analytical_fixed` (`empty_baseline_rad = -0.043`) drops to **`0.638` AUROC / `0.619` F1** (and as low as **`0.538` AUROC** at `δq = -0.030 rad` — nearly random!).
   - Learned models remain highly drift-resistant because they read closing dynamics and torque rate rather than an absolute stop angle: `logistic_direct` **`0.965` AUROC (`0.878` F1)**, **`kumo_m_cls_direct` `0.919` AUROC (`0.851` F1)**, `kumo_s_cls_direct` `0.897` (`0.790`), `lgbm_direct` `0.870` (`0.813`), `tabicl_v2_cls` `0.867`, `seldon_mini_cls` `0.859`, `mlp_normalized` `0.893` (`0.816`).
   - *Dataset coverage note:* Under strict episode-disjoint evaluation, requiring `>= 3` empty closes from a held-out episode left `n = 11` empty-only test strokes at `K = 3` (`0` at `K = 6, 10`), so evaluating the full `K = 3..10` empty-calibration curve requires a short dedicated multi-close session recording.
2. **Cross-Era Transfer (`oct_damiao ↔ dec_towel`):**
   - **`dec → oct` (`jaw_only`, `K = 0`, `n = 41`):** **`kumo_s_cls` (`1.000` AUROC), `kumo_m_cls` (`1.000`), `seldon_mini_cls_normalized` (`1.000`), `seldon_mini_cls_direct` (`0.975`), `tabicl_v2_cls` (`0.925`)** transfer cleanly across a 6-week gap vs. `lgbm` (`0.500`), `logistic` (`0.525`), and `mlp` (`0.575`)! (Adding raw `jaw_plus_arm` hurt `dec → oct` to `0.20` AUROC because Oct and Dec had different workspace heights — confirming arm context must be session-relative.)
   - **`oct → dec` (`n = 19` verified Dec closes, `K = 0 → K = 2` Dec empty-air calibration closes):** Adding just **`K = 2`** target empty closes boosts `kumo_m_cls` (`jaw_only`) AUROC **`0.559 → 0.706`**, `kumo_s_cls_normalized` **`0.529 → 0.706`**, **`kumo_s_cls_direct` (`jaw_plus_arm`) `0.588 → 0.824`**, and `lgbm` (`jaw_plus_arm`) `0.500 → 0.853`, while `analytical_recalibrated` degraded `0.794 → 0.544` because naive median recalibration was corrupted by slow 12 s Dec ramp segments.
3. **Real Trial 5 Single-Layer Towel Retention Audit (`t5-p3-close` vs. `t5-pinch-close` & `t5-close2`):**
   - On Evo v3's real single-layer terrycloth corner grasp (`t5-p3-close`, confirmed `left_lift_retained = True, left_pull_retained = True`), the jaw settles at **`q_end = -0.0441 rad` (`tau = -0.501 Nm`)** — just **`0.0017–0.0030 rad` (~0.1–0.2°)** more open than empty seated closes (`t5-pinch-close`: `-0.0411`, `t5-close2`: `-0.0424`), **breaking `identify_jaw_impedance`'s `0.01 rad` gap threshold**!
   - The strongest physical discriminator on Trial 5 is **jointly observing the jaw transient AND session-relative arm seating unloading**: `t5-p3-close` had `arm_j1_tau_vs_session_med = -1.01 Nm` (firmly seated on the cloth/table) vs. `+2.76` to `+15.53 Nm` on the unseated misses — matching the `+0.18` AUROC jump (`0.647 → 0.824`) observed for `kumo_s_cls_direct` when moving from `jaw_only` to `jaw_plus_arm` at `K = 2`!

---

## 6. Direct Implications for Phase 4 (E6 Distillation & Controls Deployment)

1. **Teacher Selection Is Crystal Clear:**
   - Use **`Kumo-S` (`fast`, 28.5M)** as the primary teacher for **wrench, online effort-assisted sag, 4-class contact regime classification (`0.879` F1), and cross-era jaw classification (`0.824–1.000` AUROC)**.
   - Use **`Seldon-Mini` (28.4M)** as the co-teacher / comparison teacher for **pre-motion gravity sag (`0.00242 rad` #1), hot rolling-window torque compensation (`3.38 N` #1), and ultra-early 100–250 ms jaw grasp prediction (`0.742` F1 / `0.977` AUROC #1)** — and evaluate **teacher ensembling (Kumo-S + Seldon-Mini soft targets)** during distillation!
2. **Core Deployment Architecture Validated Across E2–E5:**
   - **Residual-over-calibrated-physics + causal session-relative context** wins across E2 (sag extrapolation −28%), E3 (thermal drift −84% to `3.38–3.88 N`), E4 (Dec free-space FP/min −80% to `12.4 FP/min`), and E5 (thin cloth retention needs session-relative `arm_j1_tau` + empty-close baseline).
   - **Two-timescale Amortized-ICL (`FiLM-Micro-ResMLP` / `TabM-tiny`):** Slow context encoder (`0.5–5 Hz`, distilled from Kumo-S / Seldon-Mini's `K=16–64` adaptation) modulates a **36–59 μs** pure-Rust / ORT-CPU fast student running inside Evo's 100–240 Hz control loop!
