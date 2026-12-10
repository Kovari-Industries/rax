"""Read status and capabilities from the operator's Evo socket."""
import os

from rax.robots.evo_v4.options import DEFAULTS
from rax.robots.evo_v4.client import EvoReader


class EvoTelemetry:
    def __init__(self, socket=None):
        self.socket = str(socket or os.environ.get('EVO_AGENT_SOCKET') or DEFAULTS['control_socket'])

    def snapshot(self):
        try:
            client = EvoReader({'control_socket': self.socket, 'socket_timeout_s': 0.5})
            status = client.read('status')
            caps = client.read('capabilities')
            joints = status['state']['positions']
            result = {'kind': 'evo-v4', 'ok': True,
                      **{k: caps[k] for k in ('robot', 'simulated', 'depth', 'depth_cameras')},
                      **{k: status[k] for k in ('armed', 'feedback_fresh', 'recording', 'owner', 'active_action')},
                      'joint_count': len(joints), 'positions': joints}
            if 'allowed_actions' in caps:
                result['allowed_actions'] = caps['allowed_actions']
            if isinstance(caps.get('mapping'), dict):
                result['mapping_configured'] = bool(caps['mapping'].get('configured'))
            return result
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {'kind': 'evo-v4', 'ok': False, 'error': str(exc)}
