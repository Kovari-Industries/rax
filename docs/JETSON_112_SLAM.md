# jetson-112 room mapping and offline SLAM

Opt-in room-mapping profile for `jetson-112` (Evo v4.3, no physical grippers, front Orbbec Gemini 335Lg RGB-D + optional commissioned ME450 LiDARs, `allowed_actions: [drive]` enforced in both `evo_agent_backend` and `EvoV4Backend`). Do **not** arm the manipulation profile without grippers installed.

## Physical restraints (before startup)

The physical mapping profile fixes carriage at 0.0 m and hip, and simulates arms and neck (Evo does not hold or measure those joints). Before starting Evo, mechanically support the carriage at homed bottom, secure the torso upright, restrain both arms inside the mapping footprint, and secure the head forward and level. Stop the run if any restraint shifts. The exclusive RAX backend owns the base (the standalone Evo keyboard controller cannot drive this profile).

## Operator workflow

1. **Preflight and start Evo** (in the Evo checkout; set `stereo_camera.serial_number` first if multiple Orbbec cameras are attached, and enable ME450 LiDARs only after commissioning):
   ```bash
   cfg="$PWD/packages/evo_orchestrator/config"
   profile=(--manifest "$cfg/agent.mapping.manifest.yaml" --config "$cfg/agent.mapping.config.yaml")
   evo preflight "${profile[@]}" && evo up active "${profile[@]}"
   ```
2. **Verify station health and live Orbbec point cloud** (from this RAX checkout — `scripts/rax health` verifies Waveshare cameras, `allowed_actions`, and live mapping `sensors_fresh` + `scan_count > 0`):
   ```bash
   scripts/rax health
   ```
3. **Arm (once stationary feedback and floor clearance are confirmed) and launch the managed session:**
   ```bash
   scripts/rax run map_room --robot evo-v4
   ```
   See `tasks/map_room/TASK.md` and `prompts/skills/control/evo-v4/room-mapping/SKILL.md` for the agent workflow and exported artifacts (`maps/room_map/`).
4. **Offline loop-closed map build (`evo_slam`, operator on host in Evo checkout):**
   ```bash
   buck2 run //packages/evo_slam:vis_odometry -- -gtsam --with_ins --loop_closure -mcap <recording.mcap>
   buck2 run //packages/evo_slam:map_builder -- -mcap <recording.mcap> -vo <recording>/visual_odometry.csv -o <recording>_map
   ```
   Pass `--odom-only` to `map_builder` for a wheel-odometry-only rebuild. Offline occupancy export requires an upright base frame and static `base_link -> stereo_camera_color_optical_frame` transform.

## Hardware qualification gates

| Stage | Procedure | Gate |
|---|---|---|
| Offline | Replay a compatible MCAP (`mcap_reader`, `vis_odometry`) and run RAX against simulated base with absent grippers (timeout, cancel, stale feedback, disallowed limb call). | Replay produces a trajectory; every fault stops/refuses motion and never resumes on reconnect. |
| Stationary | Record stationary robot facing textured objects at measured distances (drive inhibited). | Bag reopens; calibrations, transforms, depth scale, and color/depth pairing (<= 50 ms) validate; `scripts/rax health` passes. |
| Short drive | Cleared area, spotter + physical e-stop: low-speed straight segment, stop, return over marked floor; test stop & lease expiry. | Expiry and measured stops meet agreed limits; replayed displacement agrees with floor marks. |
| Repeatable loop | Drive the same marked loop twice with turns and return to measured start; compare VO-only vs. loop-closed trajectories. | Endpoint/heading errors, rejected steps, dropouts, and repeatability meet agreed limits (wheel odom is a comparator, not ground truth). |
