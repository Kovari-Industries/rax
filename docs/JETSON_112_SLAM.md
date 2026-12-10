# jetson-112 room mapping and offline SLAM

Opt-in room-mapping profile for `jetson-112` (Evo v4.3, OpenArm grippers installed, front Orbbec Gemini 335Lg RGB-D + optional commissioned ME450 LiDARs, `allowed_actions: [drive]` enforced in both `evo_agent_backend` and `EvoV4Backend`).

## Physical setup before startup

Mechanically support the carriage at its homed bottom. Secure the torso upright and the head forward and level. The mapping profile uses real arm feedback and enables the arm controllers. It does not run the startup pose publishers. Keep the full arm workspace clear before activation. Do not restrain the powered arms. Confirm a stationary travel pose before you arm RAX. This profile allows only agent base motion.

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
3. **Launch the managed session.** The ordinary startup above leaves motion disabled.
   ```bash
   scripts/rax run map_room --robot evo-v4
   ```
   In another host terminal, use `scripts/rax status` to verify the session binding. Confirm stationary feedback and floor clearance. Use `scripts/rax arm` and verify permission. After the run, use `scripts/rax disarm` and confirm the physical stop. See the [operator sequence](../README.md#quickstart).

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
