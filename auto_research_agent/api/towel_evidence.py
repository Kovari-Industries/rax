"""Geometric fold evidence from measured material landmarks in base_link."""
import numpy as np

ARMS = ('left', 'right')
SITES = ('left', 'mid', 'right')


def landing_gaps(first, points):
    """Signed metres along the towel normal. An unobserved middle stays unknown."""
    a, b = (np.asarray(points.get('far_' + side, first['far_' + side])[:2]) for side in ARMS)
    edge = b - a
    if np.linalg.norm(edge) < .001:
        raise ValueError("Stationary hem endpoints coincide")
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    forward = np.mean([np.subtract(first['far_' + side], first['near_' + side])[:2] for side in ARMS], axis=0)
    if forward @ normal < 0:
        normal *= -1
    goals = {'left': a, 'right': b, 'mid': (a + b) / 2}
    gaps = {}
    for site in SITES:
        point = points.get('near_' + site)
        target = points.get('far_' + site, goals[site])
        gaps[site] = None if point is None else float((np.asarray(point[:2]) - target[:2]) @ normal)
    return gaps


class ReleaseEvidence:
    """Observe the same material sites before opening and through withdrawal."""
    def __init__(self):
        self.baseline = {}
        self.windows = {}

    def observe(self, phase, obs):
        if phase not in ('release', 'withdraw'):
            return
        points = obs['points']
        if not self.windows:
            self.baseline = {'near_' + site: float(points['near_' + site][2])
                             for site in SITES if 'near_' + site in points}
        window = self.windows.setdefault(phase, dict(first=obs['id'], last=None, samples=0,
                                                      peak_rise_m=None, site_peak_m=dict.fromkeys(SITES), missing_sites=[]))
        if window['last'] == obs['id']:
            return
        window['last'] = obs['id']
        window['samples'] += 1
        for site in SITES:
            name = 'near_' + site
            if name not in points or name not in self.baseline:
                if site not in window['missing_sites']:
                    window['missing_sites'].append(site)
            else:
                rise = float(points[name][2]) - self.baseline[name]
                window['site_peak_m'][site] = max(0., window['site_peak_m'][site] or 0., rise)
                if rise > (window['peak_rise_m'] or 0.):
                    window['peak_observation'] = obs['id']
                window['peak_rise_m'] = max(0., window['peak_rise_m'] or 0., rise)

    def verdict(self):
        if any((w['peak_rise_m'] or 0.) > .005 for w in self.windows.values()):
            return 'hem_followed_pad'
        if set(self.windows) != {'release', 'withdraw'} or any(
                w['samples'] < 2 or any(site in w['missing_sites'] for site in ARMS) for w in self.windows.values()):
            return 'release_unconfirmed'
        return 'clear'
