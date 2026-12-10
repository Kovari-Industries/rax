"""Qwen action loop. This entry point runs only inside the managed Bubblewrap session."""
import base64
import json
from pathlib import Path
import socket
import subprocess
import sys

RULES = """Complete TASK.md under the workspace instructions below. Return exactly one JSON object per turn.
{"schema":"tool_name"} reads an MCP input schema.
{"tool":"tool_name","arguments":{}} calls one listed tool. Use the pixel observations returned with the latest result.
{"image":"relative/file.jpg"} inspects a JPEG or PNG saved in this workspace.
{"python":"code"} runs Python inside this workspace. You may read skills, write files and import api.
{"done":"short report"} ends the session. Inspect receipts and existing workspace files when resuming.
Only request an image file when a real workspace filename is known. A pixel observation means that image was already inspected.
Never repeat an action with an unknown outcome. Only RAX tools may interact with the robot.
"""


def infer(payload):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect('/run/model.sock')
        sock.sendall(json.dumps(payload).encode() + b'\n')
        with sock.makefile('rb') as reader:
            result = json.loads(reader.readline(1 << 16))
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result['text']


def parse_action(text):
    text = text.strip()
    if text.startswith('```json\n') and text.endswith('\n```'):
        text = text[8:-4]
    action = json.loads(text)
    if not isinstance(action, dict):
        raise ValueError('Expected one JSON action')
    return action


def run(ctx, predict, prompt, workspace):
    schemas = {t['name']: t for t in ctx.request('tools/list', {})['tools']}
    system = RULES + (workspace / 'AGENTS.md').read_text()
    task = (workspace / 'TASK.md').read_text()
    history, images = [], []
    while True:
        # Keep task, instructions, and tools in every turn. Keep latest receipts within context.
        head = f'{prompt}\nTASK.md:\n{task}\nAvailable MCP tools: {", ".join(schemas)}\n'
        if images:
            # Inspect pixels before selecting the next action. Keep that evidence in history.
            visual = predict({
                'system': ('Describe the attached pixels for the stated task in one or two sentences. '
                           'Report only what is visible. Do not issue commands or infer metric clearance.'),
                'prompt': task + '\nMost recent action and result:\n' + history[-1][:1200],
                'images': images,
            })
            history[-1] += '\nPixel observation (already inspected): ' + visual[:2000]
        evidence = '\n'.join(history)[-5500:]
        reply = predict({'system': system, 'prompt': head + evidence, 'images': []})
        action = parse_action(reply)
        images = []
        if set(action) == {'done'} and isinstance(action['done'], str):
            print(action['done'], flush=True)
            return
        if set(action) == {'schema'} and action['schema'] in schemas:
            result = json.dumps(schemas[action['schema']])
        elif set(action) == {'image'} and isinstance(action['image'], str):
            image = (workspace / action['image']).resolve(strict=True)
            if not image.is_relative_to(workspace) or not image.is_file() or image.stat().st_size > 5 << 20:
                raise ValueError('Expected a workspace image of at most 5 MiB')
            formats = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
            images = [{'mimeType': formats[image.suffix.lower()],
                       'data': base64.b64encode(image.read_bytes()).decode()}]
            result = f'Image from {action["image"]} attached.'
        elif set(action) == {'python'} and isinstance(action['python'], str):
            # An exception or timeout may follow a submitted command. End this attempt.
            out = subprocess.run([str(workspace / '.venv/bin/python'), '-c', action['python']],
                                 cwd=workspace, capture_output=True, text=True, timeout=300, check=True)
            result = out.stdout[-3500:]
        elif set(action) == {'tool', 'arguments'} and action['tool'] in schemas and isinstance(action['arguments'], dict):
            blocks = ctx.call(action['tool'], **action['arguments'])['content']
            result = '\n'.join(b['text'] for b in blocks if b['type'] == 'text')
            images = [{'mimeType': b['mimeType'], 'data': b['data']} for b in blocks if b['type'] == 'image']
            if len(images) > 2:
                result += f'\nShowing first two of {len(images)} images.'
                images = images[:2]
        else:
            raise ValueError('Unknown model action')
        history = [*history[-4:], reply[:1100] + '\n' + result[:3500]]


if __name__ == '__main__':
    sys.path.insert(0, '/runtime')
    from runtime import Context
    with Context() as context:
        run(context, infer, sys.argv[1], Path.cwd())
