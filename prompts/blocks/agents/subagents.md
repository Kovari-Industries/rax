{% if agent_cli == 'codex' %}
Use your CLI's subagents for parallel perception and analysis. Give each Codex subagent a saved frame or log and a specific question. Keep one agent commanding the robot at a time.
{% elif agent_cli == 'agy' %}
Use your CLI's subagents through Antigravity's `invoke_subagent`. Use `research` for read-only analysis of saved frames and logs. Keep one agent commanding the robot at a time.
{% else %}
Use your CLI's subagents (Claude Code's `Agent` tool) for parallel perception and analysis: fast model (`haiku`) for structured perception checks, stronger model (`sonnet`/`opus`) for open-ended diagnosis or code review. Keep one agent commanding the robot at a time.
{% endif %}
