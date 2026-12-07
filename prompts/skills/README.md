# Agent skills

Every skill an agent can receive lives here, once. The workspace template
(`auto_research_agent/`) holds only the instructions and the agent-side MCP client;
`rax/workspace/build.py` builds each new session's `.agents/skills/`.

## Layout: by axis

Each workspace takes the layers of its setup, in this order (`SKILL_LAYERS` in
`rax/workspace/recipes.py`); a later layer adds to or replaces files of the same
skill, and an absent layer is skipped:

| Layer | Contents |
| --- | --- |
| `task/` | `manual-robot-control`, `autonomous-control`, `experience-memory`, `continual-learning`, `in-context-action-learning` |
| `perception/common/` | Evo `live-stream`, `camera-inspection`, and `local-vision` (when staged GPU models are present) |
| `perception/depth-evo-v3/` | Evo RGB-D `object-localization` (default `rgbd` observation profile) |
| `perception/rgb-only-evo-v3/` | Evo RGB-only `object-localization` (fallback `rgb-only` observation profile) |
| `control/evo-v3/` | `robot-interface`, `whole-body-control`, `grasping`, `visual-servoing`, `base-navigation`, `elevator-button-pressing`, `doorway-traversal`, `cloth-handling`, `fold-towel-in-half` |
| `auto-research/` | `gemini` when enabled |

Evo sessions default to the `rgbd` observation profile (`evo_observe` delivers RGB JPEGs plus registered 16-bit millimetre depth PNGs for configured RGB-D cameras, and `evo_pixel_to_position` back-projects pixels into `base_link`; `--observation-profile rgb-only` remains available for sessions or cameras without depth). The workspace builder selects its
perception and control layers and puts the skills in `.agents/skills/`. Task
skills link to stable names such as `robot-interface` and `object-localization`.

Robot-specific facts a shared source needs come from `robot.*` (`ROBOT_FACTS` in
`rax/workspace/setup.py`): tool names, cameras, the overview camera.

## Templates

Every `.md` is rendered with Jinja (`rax/workspace/templates.py`) against
`Setup.context()` plus `vocab.*`; unknown names fail the build. Reusable passages are
registered in `prompts/blocks/blocks.toml`. Use the Jinja `block` helper with a registered ID.
