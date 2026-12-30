"""MCP_CONTRACT.json and MCP_SESSION.md: the session's tool list in the workspace."""
import json
from pathlib import Path


def describe(setup) -> str:
    hardware = 'simulated' if setup.robot == 'mock' else 'real hardware'
    if setup.robot == 'mock':
        geometry = 'The mock backend supplies simulated state without camera images.'
    elif setup.camera_geometry:
        geometry = (
            'RGB images, depth and camera calibration are supplied; '
            'assume robot kinematics and cameras with `geometry_validated: true` are pre-calibrated '
            '(do not spend session time re-calibrating mounts).'
        )
    elif setup.context()['robot'].get('calibrated_rays'):
        geometry = 'RGB images, measured robot state, and calibrated camera rays (when configured) are supplied.'
    else:
        geometry = 'Only RGB images and measured robot state are supplied.'
    listing = ('Tools: ' + ', '.join(f'`{name}`' for name in setup.tools)
               + '. These names describe the session at build time. '
               'Check capabilities and status for availability and permission. `status` reports the session budgets '
               'and the live robot; `request_operator` asks the human operator for help or a scene reset.')
    mcp_set = set(setup.mcp_tools)
    cli_only = [name for name in setup.tools if name not in mcp_set]
    surface_block = ''
    if cli_only:
        direct = ', '.join(f'`{name}`' for name in setup.mcp_tools)
        surface_block = (
            f'\n\nDirect MCP tools (`tools/list`): {direct}. '
            'Remaining session tools stay out of eager MCP schemas to save context; '
            'discover and invoke them over `RAX_MCP_SOCKET` with `python -m api.tool list`, '
            '`python -m api.tool schema <name>`, `python -m api.tool call <name> ...`, or `api.runtime.Context`.'
        )
    guards = []
    if setup.fixed_sim_joints:
        joints = ', '.join(f'`{j}`' for j in setup.fixed_sim_joints)
        guards.append(f'Fixed/simulated (refused on motion/preview): {joints}.')
    if setup.joint_bounds:
        bounds = ', '.join(f'`{j}` in `[{lo:+.3f}, {hi:+.3f}]`' for j, lo, hi in setup.joint_bounds)
        guards.append(f'Configured joint bounds (enforced on motion/preview): {bounds}.')
    guard_block = ('\n\n' + ' '.join(guards)) if guards else ''
    return (f'# Session tools\n\nRobot: {setup.context()["robot"]["name"]} ({hardware}). '
            f'Observation profile: {setup.observation_profile}.\n\n{geometry}\n\n{listing}{surface_block}{guard_block}\n')


def manifest(setup):
    data = {'robot': setup.robot, 'observation_profile': setup.observation_profile,
            'subagents': setup.subagents, 'tools': list(setup.tools),
            'mcp_tools': list(setup.mcp_tools)}
    if setup.fixed_sim_joints:
        data['fixed_sim_joints'] = list(setup.fixed_sim_joints)
    if setup.joint_bounds:
        data['joint_bounds'] = {j: [lo, hi] for j, lo, hi in setup.joint_bounds}
    return data


def write_contract(workspace, setup):
    workspace = Path(workspace)
    (workspace / 'MCP_CONTRACT.json').write_text(json.dumps(manifest(setup), indent=2) + '\n')
    (workspace / 'MCP_SESSION.md').write_text(describe(setup))
