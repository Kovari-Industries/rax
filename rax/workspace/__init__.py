"""Agent workspace generation: recipe + setup facts -> files."""
from .build import build, install_skills
from .contract_files import describe, write_contract
from .recipes import recipe_for
from .setup import CAPABILITIES, ROBOT_FACTS, Setup
from .templates import parse_skill_frontmatter, render, strip_build_frontmatter

__all__ = [
    'CAPABILITIES', 'ROBOT_FACTS', 'Setup', 'build', 'describe', 'install_skills',
    'parse_skill_frontmatter', 'recipe_for', 'render', 'strip_build_frontmatter', 'write_contract',
]
