"""The workspace recipe for the agent that controls the real robot."""
from .recipe import PROJECT, Recipe, Vocab

VOCAB = Vocab(memory='memory', notes='memory/PROGRESS.md', frames='runtime/frames/', inventory='status')

# Skill sources by axis. Every workspace takes the task skills, the perception skills of
# its observation mode ('depth' or 'rgb-only') and robot, the control, navigation, and
# manipulation skills of its robot, and the auto-research skills. Agents see one flat
# set with robot-neutral names. Per-skill capability gating (`requires:`) and skill
# dependencies (`uses:`) live canonically in each skill's SKILL.md YAML frontmatter.
SKILL_LAYERS = ('task', 'perception/common', 'perception/{perception}', 'perception/{perception}-{robot}',
                'control/common', 'control/{robot}',
                'navigation/common', 'navigation/{robot}',
                'manipulation/common', 'manipulation/{robot}',
                'auto-research')

AGENT = Recipe('real-robot/agent', PROJECT / 'prompts', SKILL_LAYERS, vocab=VOCAB, sdk=PROJECT / 'sdk')


def recipe_for(options=frozenset()):
    return AGENT
