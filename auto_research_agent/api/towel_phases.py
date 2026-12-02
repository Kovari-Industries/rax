"""Per-cycle allowances shared by every visit to a physical phase."""
import time

# Wall seconds from the first entry. The host also enforces its physical clocks.
SECONDS = dict(observe=45, grasp=360, fold_place=240, release_withdraw=120,
               score=30, reset=600, verify_start=45)


class PhaseExpired(TimeoutError):
    pass


class PhaseBudget:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.visits = {}
        self.phase = 'observe'

    def enter(self, phase):
        self.phase = phase
        self.visits.setdefault(phase, dict(deadline=self.clock()+SECONDS[phase], ambiguity=0, retry=0))
        self.check()

    def remaining(self):
        deadline = self.visits[self.phase]['deadline']
        if self.phase == 'verify_start':
            deadline = min(deadline, self.visits['reset']['deadline'])
        return deadline - self.clock()

    def check(self):
        if self.remaining() <= 0:
            raise PhaseExpired(self.phase)

    def take(self, kind):
        self.check()
        if self.visits[self.phase][kind]:
            return False
        self.visits[self.phase][kind] = 1
        return True


def fold_phase(candidate):
    if not candidate.initial:
        return 'observe'
    step = candidate.steps[candidate.phase][1]
    if step == 'carry':
        return 'fold_place'
    if step in ('release', 'withdraw'):
        return 'release_withdraw'
    if step == 'inspect':
        return 'score'
    return 'grasp'
