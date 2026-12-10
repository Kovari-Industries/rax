# Maintaining agent instructions

Read the [workspace lifecycle](../docs/ARCHITECTURE.md#workspace-lifecycle) for the source of each file. The agent reads `START_PROMPT.md` inside the prepared workspace. The builder generates `MCP_SESSION.md` and `MCP_CONTRACT.json` for that session. The launcher writes `TASK.md`.

Keep workspace instructions self-contained. Link to [skills](skills/README.md) using their installed paths in templates. Use the [offline checks](../tests/README.md#documentation-checks) to verify the rendered result.
