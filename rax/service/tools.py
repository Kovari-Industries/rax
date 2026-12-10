"""Static MCP schemas for session-owned tools."""

def tool(name, description, properties=None, required=()):
    return {'name': name, 'description': description, 'inputSchema': {'type': 'object',
            'properties': properties or {}, 'required': list(required), 'additionalProperties': False}}


STATUS = tool('status', 'Session task, wall-clock and Gemini budgets, and the live robot summary.')
WAIT_ACTION = tool(
    'rax_wait_action',
    'Wait up to wait_s seconds (default 5.0, max 10.0) for an Evo or RAX base/mapping action to reach a terminal '
    'state (succeeded, blocked, failed, cancelled), polling evo_action_status internally on a dedicated wait lane '
    'without blocking evo_observe, evo_status, or evo_cancel. Never cancels or stops the robot on timeout: '
    'returns the latest status with timed_out=true if still running so you can wait again, observe, or cancel.',
    {
        'action_id': {'type': 'string', 'minLength': 1, 'maxLength': 1024,
                      'description': 'Action ID returned by an evo_* motion tool, rax_move_base, or rax_map_move.'},
        'wait_s': {'type': 'number', 'minimum': 0.1, 'maximum': 10.0,
                   'description': 'Maximum seconds to wait before returning the latest status (default 5.0).'},
    },
    ['action_id'],
)
OPERATOR = tool('request_operator',
    'Ask the human operator for help or for a scene reset, and wait for the answer. kind "reset": the '
    'operator rearranges the scene (e.g. after a cube fell off the table or to start a new attempt) and '
    'replies when done; "help": a genuine external block you cannot solve through the tools (stuck or '
    'unreachable object, unclear task, robot fault) — do not call help for strategy hints, grasp angles, '
    'or optional calibration while the robot is healthy and session budget remains. Say exactly what you '
    'need. The robot does nothing while you wait; observe again after the answer, because the scene may '
    'have changed. If the request times out with no reply and the robot is healthy, re-observe and '
    'continue autonomously with a different approach rather than ending the session.',
    {'kind': {'type': 'string', 'enum': ['help', 'reset']},
     'message': {'type': 'string', 'maxLength': 4000},
     'timeout_s': {'type': 'number', 'minimum': 30, 'maximum': 3600,
                   'description': 'How long to wait for the answer (default 900).'}},
    ['kind', 'message'])
SKILL_MERGE = tool('skill_library_merge',
    "Merge your session branch of the skill library (the clone in skill-library/) into the library's main, so "
    'later sessions get your skills. Only committed changes count (git add, git commit first). The harness '
    'checks the format and evidence of every skill you changed (see the continual-learning skill) and merges; '
    'it returns problems to fix, or conflicts to resolve by merging origin/main, or the merged commit.',
    {'message': {'type': 'string', 'maxLength': 500,
                 'description': 'What this merge adds or changes, one line.'}}, ['message'])
GEMINI = {
    'name': 'gemini_generate',
    'description': ('OpenRouter-style chat completion via Gemini 4 Neon: text/images, JSON schema output and '
                    'client function calling. Returns the complete assistant message plus usage/cost/API budget; '
                    'Gemini spending is capped for the session. Per-request size/output limits apply. Preserve '
                    'assistant messages including reasoning_details when sending tool results. Tool calls are '
                    'data only: your script validates and executes functions. Images: {type: image, mimeType: '
                    'image/png or image/jpeg, data: base64}, or image_url with an inline data URL. No paths, '
                    'remote URLs or server tools. See the gemini skill references/api.md.'),
    'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['messages'], 'properties': {
        'messages': {'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': {'type': 'object'},
                     'description': 'Chat messages: system/user/assistant/tool. Tool results use tool_call_id '
                                    'and string content; preserve complete assistant messages.'},
        'max_tokens': {'type': 'integer', 'minimum': 1, 'maximum': 16384},
        'temperature': {'type': 'number', 'minimum': 0, 'maximum': 2},
        'response_format': {'type': 'object', 'description': 'text, json_object, or json_schema with {name, strict, schema}.'},
        'tools': {'type': 'array', 'maxItems': 64, 'items': {'type': 'object'},
                  'description': 'Client function declarations: {type: function, function: {name, description, parameters, strict?}}.'},
        'tool_choice': {'oneOf': [{'type': 'string', 'enum': ['auto', 'none', 'required']}, {'type': 'object'}],
                        'description': 'Or {type: function, function: {name: declared_name}}.'},
        'reasoning': {'type': 'object', 'description': 'OpenRouter reasoning options: effort or max_tokens, optionally enabled/exclude.'},
    }},
}
