"""The facts a workspace is generated from; roles live in recipes, not here."""
from dataclasses import dataclass
from functools import cached_property
from rax.service.harnesses import CLIS, PROFILES, DEFAULT_OBSERVATION_PROFILE
from rax.vision.tools import VISION_TOOL_NAMES
from rax.vision.discovery import staged_models_ready, staged_vision_menu
from rax.robots.evo_v3.contract import CAMERAS, CLIENT_TOOLS as EVO_TOOLS, CORE_TOOL_NAMES as EVO_CORE_TOOLS

# Words shared sources use for the robot instead of branching on it. Tool names are the
# backend's MCP tools. Evo names come from the checked-in contract.
ROBOT_FACTS = {
    'evo-v3': {'name': 'Kovari Evo v3', 'status': 'evo_status', 'observe': 'evo_observe',
             'move': 'evo_follow_path', 'gripper': 'evo_set_grip',
             'pixel': 'evo_pixel_to_position', 'ray': 'evo_camera_ray',
             'calibrated_rays': True,
             'tools': tuple(t['name'] for t in EVO_TOOLS),
             'core_tools': tuple(sorted(EVO_CORE_TOOLS)),
             'overview_camera': 'base', 'overview': 'head camera (`base`)',
             'cameras': CAMERAS,
             'body': 'mobile two-arm robot with carriage, swerve base, and neck', 'move_joints': 'evo_move_joints',
             'neutral': 'read measured joints; no automatic home command',
             'motion_example': 'Evo(ctx).execute("evo_follow_path", frame="base_link", waypoints=[...])',
             'grasp_example': 'Evo(ctx).execute("evo_set_grip", side="left", position_rad=close_rad, retain=True)',
             'stream': 'evo_history', 'look_around': 'Use the head camera (base) and a wrist camera on an empty arm. Inspect fresh observations.',
             'safety': ('Evo owns motion. A supervised Evo start authorizes the run. Check live permission and the client lease. A stop request is not proof of physical stop.',),
             'first_reads': (('robot-interface', 'tools, frames, action results and model limits'), ('whole-body-control', 'carriage, arms, neck, base and reach planning')),
             'read_tools': ('evo_capabilities', 'evo_status', 'evo_observe', 'evo_history', 'evo_fk', 'evo_ik', 'evo_preview', 'evo_action_status', 'rax_wait_action', 'evo_camera_ray', 'evo_pixel_to_position', 'evo_camera_geometry', 'rax_scene', 'rax_base_preview', 'rax_camera_ray', 'rax_detect_buttons', 'evo_dynamics', 'evo_sam_segment', 'evo_sam_track', 'evo_sam_result', 'evo_sam_cancel')},
    'mock': {'name': 'mock robot', 'status': 'status', 'observe': 'mock_observe', 'move': 'mock_move',
             'gripper': 'mock_move', 'pixel': 'mock_observe', 'ray': None, 'calibrated_rays': False, 'tools': ('mock_observe', 'mock_move'),
             'core_tools': ('mock_observe', 'mock_move'),
             'overview_camera': 'none', 'overview': 'no camera', 'cameras': (),
             'body': 'simulated arm', 'move_joints': 'mock_move', 'neutral': 'the mock at rest',
             'motion_example': 'ctx.value("mock_move", position=[x, y, z])', 'grasp_example': None,
             'stream': None, 'look_around': None, 'safety': (), 'first_reads': (), 'read_tools': ('mock_observe',)},
}


CAPABILITIES = {
    'cameras': lambda setup: bool(ROBOT_FACTS[setup.robot]['cameras']),
    'stream': lambda setup: bool(ROBOT_FACTS[setup.robot]['stream']),
    'local_vision': lambda setup: bool(setup.local_vision),
    'gemini_or_agy': lambda setup: bool(setup.gemini or setup.cli == 'agy'),
    'depth': lambda setup: bool(setup.camera_geometry),
    'allow_network': lambda setup: bool(setup.allow_network),
    'navigation': lambda setup: (
        'drivetrain' not in setup.fixed_sim_joints
        and 'base' not in setup.fixed_sim_joints
        and setup.task != 'fold_towel'
    ),
}


@dataclass(frozen=True)
class Setup:
    robot: str = 'evo-v3'
    task: str | None = None
    cli: str = 'codex'
    observation_profile: str | None = None
    subagents: int = 0
    gemini: bool = True
    local_vision: bool = False
    fixed_sim_joints: tuple[str, ...] = ()
    joint_bounds: tuple[tuple[str, float, float], ...] = ()
    allow_network: bool = False

    def __post_init__(self):
        if self.robot not in ROBOT_FACTS:
            raise ValueError(f'Unknown robot {self.robot!r}')
        if self.cli not in CLIS:
            raise ValueError('Unknown agent CLI')
        if self.observation_profile is None:
            object.__setattr__(self, 'observation_profile', DEFAULT_OBSERVATION_PROFILE)
        if self.observation_profile not in PROFILES:
            raise ValueError('Unknown observation profile')

    @classmethod
    def from_config(cls, config, *, gemini=True, local_vision=None):
        has_vision = staged_models_ready() if local_vision is None else bool(local_vision)
        options = getattr(config, 'backend_options', None) or {}
        raw_fixed = options.get('fixed_sim_joints') or ()
        fixed = tuple(sorted(str(j) for j in raw_fixed)) if isinstance(raw_fixed, (list, tuple)) else ()
        raw_bounds = options.get('joint_bounds') or {}
        bounds = (
            tuple(
                (str(j), float(lim[0]), float(lim[1]))
                for j, lim in sorted(raw_bounds.items())
                if isinstance(lim, (list, tuple)) and len(lim) == 2
            )
            if isinstance(raw_bounds, dict)
            else ()
        )
        local = config.agent_cli == 'opencode'
        allow_network = bool(getattr(config, 'allow_network', False)) and not local
        return cls(config.robot, config.task, config.agent_cli, config.observation_profile,
                   0 if local else config.subagents, gemini and not local, has_vision,
                   fixed, bounds, allow_network)

    @property
    def camera_geometry(self):
        return self.observation_profile == 'rgbd'

    @property
    def tools(self):
        """Every MCP tool the session exposes, sorted."""
        robot_tools = ROBOT_FACTS[self.robot]['tools']
        return tuple(sorted({'status', 'request_operator', 'skill_library_merge', *robot_tools,
                             *(('rax_wait_action',) if 'evo_action_status' in robot_tools else ()),
                             *(VISION_TOOL_NAMES if self.local_vision else ()),
                             *(('gemini_generate',) if self.gemini else ())}))

    @property
    def mcp_tools(self):
        """Eager MCP tools/list surface advertised directly to the LLM harness, sorted."""
        robot_tools = ROBOT_FACTS[self.robot]['tools']
        core_robot = ROBOT_FACTS[self.robot]['core_tools']
        return tuple(sorted({'status', 'request_operator', 'skill_library_merge', *core_robot,
                             *(('rax_wait_action',) if 'evo_action_status' in robot_tools else ())}))

    def axes(self):
        """Which skill layers a workspace takes: the robot it controls and how it perceives."""
        return {'robot': self.robot, 'perception': 'depth' if self.camera_geometry else 'rgb-only'}

    def satisfies(self, capability: str) -> bool:
        """Whether this workspace setup satisfies a skill frontmatter `requires` capability."""
        predicate = CAPABILITIES.get(capability)
        if predicate is None:
            raise ValueError(f'Unknown skill capability requirement: {capability!r}')
        return bool(predicate(self))

    @cached_property
    def vision_menu(self):
        """Use the same manifest snapshot for all templates in this workspace."""
        return staged_vision_menu() if self.local_vision else []

    def context(self):
        """Template variables: facts only, named for readability in the sources."""
        return {
            'agent_cli': self.cli,
            'task': self.task,
            'observation_profile': self.observation_profile,
            'camera_geometry': self.camera_geometry,
            'subagent_cap': self.subagents,
            'gemini': self.gemini,
            'local_vision': self.local_vision,
            'allow_network': self.allow_network,
            'navigation': self.satisfies('navigation'),
            'vision_menu': self.vision_menu,
            'robot': ROBOT_FACTS[self.robot],
        }
