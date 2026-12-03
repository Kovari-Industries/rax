# Two-Model Opt-In Active Proprioceptive Control (1 Small + 1 Large)

> **Draft PRs:**
> - `rax`: [Kovari-Industries/rax#11](https://github.com/Kovari-Industries/rax/pull/11) (`benson/icl-proprioceptive-dynamics`)
> - `evo`: [Kovari-Industries/evo#1462](https://github.com/Kovari-Industries/evo/pull/1462) (`benson/icl-proprioceptive-dynamics`, targeting `benson/v3-impedance-dynamics-tooling`)
> **Code implemented via:** Codex CLI (`gpt-6.2-astra`, `model_reasoning_effort="xhigh"`, `service_tier="fast"`)
> **Strict Offline Gate:** `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` + `local_files_only=True` on Jetson Orin NX 16 GB.

---

## 1. Two-Model Architecture Summary

All four proprioceptive capabilities (**gravity-sag**, **external wrench**, **contact-onset / compliance**, and **pre-lift jaw grasp**) run on **strictly 2 models** capturing **generic robot-arm and gripper mechanics** (workspace/height-invariant, zero towel-specific features):

| Role | Model & Artifact | Runtime & Measured Jetson Orin NX Footprint | Verified Performance |
|---|---|---|---|
| **1 Small Model** *(Continuous, 50–240 Hz)* | **Unified `MicroResMLP` (`99 → 14`, ~28K params) + `OnlineRidgeCalibrator`** (`micro_dynamics_v1.json`) | Pure Rust `f32` in `evo_agent_backend` (`--release`): **`11.10 μs` p50** (`11.46 μs` w/ `OnlineRidge`, `44.6–49.3 μs` p99), **`763 μs`** `K=64` 1 Hz ridge refit → **`< 0.4%` of 1 CPU core @ 240 Hz**, **`3.12 MiB` peak RSS**, **`0%` GPU / `0 MiB` VRAM** | • **LOSO sag (both arms):** **`0.00455 rad` / `2.83 mm` 3D** *(beats `3.85 mm` cal. physics & `66.6 mm` ana.)*, **`85.1%`** conformal 80% cov<br>• **LOSO free-space wrench (both arms):** **`9.48 N`** *(2× better than `18.52 N` direct raw-tau; ties per-arm cal. physics)*, **`87.3%`** cov, **`0.00%`** `\|z\| ≥ 3` free-space FP<br>• **OOD 305g payload + J7 flip (`OnlineRidge`):** `0.0229 → 0.0109 rad` (`2.1×` drop at `K=16`, `75.5%` cov)<br>• **OOD hot thermal drift (`OnlineRidge`):** **`17.86 → 1.73 N` mean at `K=64` (`10.3×` drop; `35.0 → 2.28 N` worst block)**<br>• **Rust↔PyTorch golden parity:** **`3.576e-7`** max abs error across all **2,688** values |
| **1 Large Model** *(Offline Teacher + On-Demand Episodic)* | **`Kumo-S` (28.5M)** (`nvidia/Kumo-Tabular` `v1.0.1`, lazily loaded in `auto_research_agent/api/icl_proprio.py`) | Python Orin GPU: **`0.0 MiB` VRAM before first call**, **`77.4 MiB` peak allocated (`94.0 MiB` reserved)** (~0.6% of 16 GB), **`83.1 ms` p50** (jaw) / **`87.6 ms` p50** (contact) alternating cached calls, **`unload()`** frees weights cleanly | • **Offline teacher:** distills `micro_dynamics_v1.json` across `sysid_unloaded` + `oct_damiao` + `dec_towel` + 2× URDF aug (`345.8 MiB` peak live CUDA)<br>• **Episodic `verify_jaw_grasp` (`t = 250 ms`):** generic classes `empty \| seated_empty \| thin_compliant \| firm_grasp` + `K = 1..4` session empty-close anchoring<br>• **Episodic `classify_contact_regime`:** rotation-invariant arbitrary 3D `normal_axis` → `free_space \| compliant_surface \| rigid_surface \| slip` |

---

## 2. How Each Opt-In Active Control Hook Is Configured & Used

All hooks are **strictly opt-in** (default OFF; omitting config or action flags preserves exact existing behavior).

### Backend Startup (`evo_orchestrator` / `evo_agent_backend` `Settings`)
```yaml
evo_agent_backend:
  micro_dynamics:
    model_path: /abs/path/to/micro_dynamics_v1.json
    max_sag_rad: 0.05          # hard cap <= 0.06 rad (~15 mm)
    ridge_alpha: 1.0
    ridge_buffer_capacity: 64
    ridge_min_samples: 16
    ridge_min_interval_ms: 1000
    ridge_min_new_samples: 8
    ridge_admit_max_z: 2.5
    ridge_admit_max_ddq: 4.0
```
On load, `evo_agent_backend` runs `verify_golden(1e-5)` and checks exact `feature_names == UNIFIED_FEATURE_NAMES` (99 arm-intrinsic features, zero `carriage_m` or `palm_xyz`), `d_out == 14`, and `gravity_scale.len() == 7`.

### Hook 1 — Gravity-Sag Pre-Compensation (All Arm Trajectories)
```python
evo.follow_path("base_link", waypoints, sag_compensation=True)
evo.move_eef("base_link", left=target_pose, sag_compensation=True)
evo.move_pair("base_link", pair_waypoints, sag_compensation=True)
```
- Adds smooth 200 ms quintic-ramped `+clamp(q_err_q50, -max_sag_rad, +max_sag_rad)` on MIT joints (`j3..j7`, leaving `POS_FORCE` `j1..j2` untouched), matching verified sign convention `q_err = q_cmd − q_actual`.
- Re-validates every compensated point against `joint_limits` (vel/accel), `workspace_min/max`, and `model.check_tick(...)` before motion starts.

### Hook 2 — Thermally-Adaptive Surface Force Control (`NormalSlide`)
```python
evo.normal_slide(
    side="left",
    setup="surface_a",
    inward_base=[1.0, 0.0, 0.0],
    travel_m=0.02,
    duration_s=1.0,
    target_n=3.0,
    force_source={
        "kind": "micro_dynamics",
        "range_n": [-2.0, 20.0],
        "max_uncertainty_n": 10.0,
        "on_n": 1.5,
        "off_n": 0.8,
    },
)
```
- Uses the Small Model's thermally-adapted `F_n = ((J^T)^+ (τ_meas − gravity_scale·τ_g − τ_free_res_q50)) · normal_base` inside the existing bounded `normal_update(...)` admittance loop (`max_offset_m ≤ 4 mm`, `max_speed_m_s ≤ 10 mm/s`).
- Excludes slide ticks from `OnlineRidge` (`allow_ridge_ingest = false`) and fails closed on out-of-range force or uncertainty `> max_uncertainty_n`.

### Hook 3 — Guarded Contact Stop Along Any 3D Axis (`FollowPath`)
```python
result = evo.follow_path(
    "base_link",
    waypoints,
    sag_compensation=True,
    contact_stop={
        "side": "left",
        "normal_base": [0.0, 0.0, 1.0],  # any 3D axis (table -Z/+Z, wall/button +X, etc.)
        "max_normal_n": 4.0,
        "min_z_score": 3.0,
        "debounce_ticks": 3,
    },
)
# Returns state == "succeeded", reason == "contact_detected", physical_stop_verified == True
```

### Hook 4 — On-Demand Episodic Reasoner (`Kumo-S` in `rax`)
```python
from auto_research_agent.api.icl_proprio import KumoProprioReasoner

reasoner = KumoProprioReasoner(device="cuda")  # lazy: 0.0 MiB VRAM until first call
grasp = reasoner.verify_jaw_grasp(jaw_samples, session_empty_samples=empty_closes)
# -> {"label": "thin_compliant", "p_grasp": 0.91, "recommended_action": "proceed_lift", "latency_ms": ~83.1}

# Use a prior free-space sample from this arm when the window starts in contact.
regime = reasoner.classify_contact_regime(
    window_samples, normal_axis=(0.0, 0.0, 1.0), free_space_reference=free_sample,
)
# -> {"label": "compliant_surface", "p_compliant": 0.94, "latency_ms": ~87.6}
reasoner.unload()  # frees Kumo-S weights & KV cache cleanly
```

---

For raw contact data, the reference supplies `wrench_base` and `tau_res_nm` in
the same frame as the query. If you omit it, the first sample must be in free
space. The bank builder uses the same subtraction. Precomputed feature rows
must already use this reference.

Check `grasp["supported_classes"]` before interpreting a class probability.
The audited default jaw bank has no verified `firm_grasp` example. Its zero
for that class means the bank cannot identify it. A bank with a verified
example can return that class. Session empty closes also count toward support.

## 3. Verification Summary

The measurements below and in the architecture table describe the original
model and corpus. The revised extractor uses source timestamps for joint
history, records actuator gains and modes at each sample, and assigns stable
row IDs. POS_FORCE joints have zero MIT gain inputs, as in the Evo runtime. Rebuild the Phase 1 tables and dependent data, then retrain and
evaluate before applying those measurements to a new model. Do not reuse
saved row IDs from an older corpus. See the [offline test instructions](../local_tests/README.md#offline-proprioception-research-tests).

- **`rax` (`local_tests/unit/test_icl_*.py`, live Orin CUDA, strictly offline):** **96 passed, 0 failed, 0 skipped**.
- **`rax` (existing Evo & dynamics regression suites):** **96 passed, 0 failed, 0 skipped**.
- **`evo` (`kb generate --check packages/evo_agent_backend packages/evo_orchestrator`):** **PASS**.
- **`evo` (`kb test //packages/evo_agent_backend:evo_agent_backend_test //packages/evo_orchestrator:evo_orchestrator_test`):** **PASS** (8.5 s / 1.7 s).
- **`evo` (`kb build --release //packages/evo_agent_backend:evo_micro_dynamics_bench` on `micro_dynamics_v1.json`):** **PASS** (`3.576e-7` golden error across 2,688 values, `11.10 / 11.46 μs` p50, `3.12 MiB` peak RSS).
