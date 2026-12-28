# Agent skills

Single source of truth for workspace skills rendered by `rax/workspace/build.py` into each session's `.agents/skills/` (using `SKILL_LAYERS` in `rax/workspace/recipes.py`, `ROBOT_FACTS` and `CAPABILITIES` in `rax/workspace/setup.py`, optional `requires:`/`uses:` skill frontmatter stripped at build time, and Jinja blocks in `prompts/blocks/blocks.toml`).

| Layer | Skills |
| --- | --- |
| `task/` | `manual-robot-control`, `autonomous-control`, `experience-memory`, `continual-learning`, `in-context-action-learning` |
| `perception/common/` | `live-stream`, `camera-inspection`, `object-localization` (profile-rendered for `rgbd` / `rgb-only`), `local-vision` (when staged GPU models are present) |
| `control/evo-v4/` | `robot-interface`, `whole-body-control`, `grasping`, `visual-servoing` |
| `navigation/evo-v4/` | `base-navigation`, `doorway-traversal`, `room-mapping` |
| `manipulation/evo-v4/` | `cloth-handling`, `elevator-button-pressing` |
| `auto-research/` | `gemini` (included quota for managed Neon, or the separate API tool when enabled) |
