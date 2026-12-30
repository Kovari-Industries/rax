"""Static MCP schemas for session-owned tools."""


def tool(name, description, properties=None, required=()):
    schema = {'type': 'object', 'properties': properties or {}, 'additionalProperties': False}
    if required:
        schema['required'] = list(required)
    return {'name': name, 'description': description, 'inputSchema': schema}


STATUS = tool('status', 'Session task, budgets, and live robot summary.')
WAIT_ACTION = tool(
    'rax_wait_action',
    'Wait up to wait_s (default 5, max 10) for an Evo/RAX action to finish on a non-blocking lane. '
    'Never cancels on timeout; returns latest status with timed_out=true.',
    {
        'action_id': {'type': 'string', 'minLength': 1, 'maxLength': 1024},
        'wait_s': {'type': 'number', 'minimum': 0.1, 'maximum': 10.0},
    },
    ['action_id'],
)
OPERATOR = tool(
    'request_operator',
    'Ask the human operator for a scene reset ("reset") or genuine external block ("help": fault, '
    'disarmed, stuck/dropped object, unclear task — never strategy hints). In interactive chat, '
    'report directly in chat instead of blocking. Re-observe after reply. On timeout while healthy, '
    're-observe and continue autonomously.',
    {
        'kind': {'type': 'string', 'enum': ['help', 'reset']},
        'message': {'type': 'string', 'maxLength': 4000},
        'timeout_s': {'type': 'number', 'minimum': 30, 'maximum': 3600},
    },
    ['kind', 'message'],
)
SKILL_MERGE = tool(
    'skill_library_merge',
    'Validate and merge committed skill-library/ branch changes into main.',
    {'message': {'type': 'string', 'maxLength': 500}},
    ['message'],
)
GEMINI = {
    'name': 'gemini_generate',
    'description': (
        'OpenRouter-style Gemini 4 Neon chat completion (text, inline base64 images, json_schema, '
        'client tool declarations; metered budget). See gemini skill references/api.md.'
    ),
    'inputSchema': {
        'type': 'object',
        'additionalProperties': False,
        'required': ['messages'],
        'properties': {
            'messages': {'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': {'type': 'object'}},
            'max_tokens': {'type': 'integer', 'minimum': 1, 'maximum': 16384},
            'temperature': {'type': 'number', 'minimum': 0, 'maximum': 2},
            'response_format': {'type': 'object'},
            'tools': {'type': 'array', 'maxItems': 64, 'items': {'type': 'object'}},
            'tool_choice': {'oneOf': [{'type': 'string', 'enum': ['auto', 'none', 'required']}, {'type': 'object'}]},
            'reasoning': {'type': 'object'},
        },
    },
}
