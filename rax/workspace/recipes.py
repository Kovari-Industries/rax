"""The workspace recipe for the agent that controls the real robot."""
from .recipe import PROJECT, Recipe, SkillRule, Vocab
from .setup import ROBOT_FACTS

VOCAB = Vocab(memory='memory', notes='memory/PROGRESS.md', frames='runtime/frames/', inventory='status')

# Skill sources by axis. Every workspace takes the task skills, the perception skills of
# its observation mode ('depth' or 'rgb-only') and robot, the control, navigation, and
# manipulation skills of its robot, and the auto-research skills. Agents see one flat
# set with robot-neutral names.
SKILL_LAYERS = ('task', 'perception/common', 'perception/{perception}', 'perception/{perception}-{robot}',
                'control/common', 'control/{robot}',
                'navigation/common', 'navigation/{robot}',
                'manipulation/common', 'manipulation/{robot}',
                'auto-research')

# The Gemini skill renders subscription and API instructions independently.
# Likewise a robot without a live recording does not get that skill.
AGENT = Recipe('real-robot/agent', PROJECT / 'prompts', SKILL_LAYERS, vocab=VOCAB,
               sdk=PROJECT / 'sdk',
               omit_skills=(SkillRule('gemini', lambda setup: not (setup.gemini or setup.cli == 'agy')),
                            SkillRule('local-vision', lambda setup: not setup.local_vision),
                            SkillRule('object-localization', lambda setup: not ROBOT_FACTS[setup.robot]['cameras']),
                            SkillRule('camera-inspection', lambda setup: not ROBOT_FACTS[setup.robot]['cameras']),
                            SkillRule('live-stream', lambda setup: not ROBOT_FACTS[setup.robot]['stream'])))


def recipe_for(options=frozenset()):
    return AGENT
