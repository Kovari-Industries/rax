"""Operator-only Thor export and warm HTTP serving, using the pinned NVIDIA runtime."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import time
import tomllib

with (Path(__file__).resolve().parents[2]/'rax/service/harnesses.toml').open('rb') as source:
    catalog = tomllib.load(source)
_qwen_preset = catalog['aliases'].get('qwen', 'qwen')
MODEL = catalog['presets'][_qwen_preset]['model']
THOR, LOCAL = catalog['thor'], catalog['local']
PROFILE = dict(max_input_len=LOCAL['input_tokens'], max_kv_cache_capacity=LOCAL['input_tokens'] + LOCAL['output_tokens'],
               max_batch_size=1, max_image_tokens=THOR['max_image_tokens'],
               max_image_tokens_per_image=THOR['max_image_tokens_per_image'])


def smoke_test(llm):
    from experimental.server import SamplingParams
    from PIL import Image
    timings = []
    for color in ('red', 'blue', 'green', 'red'):
        buffer = io.BytesIO()
        Image.new('RGB', (224, 224), color).save(buffer, format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
        messages = [{'role': 'system', 'content': 'Answer in one word.'},
                    {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                                 {'type': 'text', 'text': 'What color is this square?'}]}]
        start = time.perf_counter()
        reply = llm.chat(messages, SamplingParams(max_tokens=16, temperature=0, enable_thinking=False)).text
        timings.append(round(1000 * (time.perf_counter() - start), 1))
        if color not in reply.lower():
            raise RuntimeError(f'Vision smoke test expected {color}, got {reply!r}')
    return dict(first_image_ms=timings[0], warm_image_ms=timings[1:],
                benchmark='224x224 synthetic PNG, one-word color response')


def run(mode, home, port):
    from importlib.metadata import version
    from experimental.server.runtime.engine_build import BuildOptions, _is_ready, bundle_cache_path
    import tensorrt
    if version('tensorrt-edgellm') != THOR['edge_version']:
        raise RuntimeError('Run scripts/models/export_qwen_thor.sh to install the pinned Edge-LLM release')
    model, cache = str(home/'checkpoint'), str(home/'engines')
    if mode == 'export':
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=THOR['revision'], local_dir=model,
                          allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
    options = BuildOptions(**PROFILE)
    bundle = Path(bundle_cache_path(model, cache, options))
    stamp = dict(model=MODEL, revision=THOR['revision'], profile=PROFILE, edge=THOR['edge_version'],
                 tensorrt=tensorrt.__version__, bundle=str(bundle))
    manifest = home/'ready.json'
    if mode == 'export':
        from experimental.server import LLM
        llm = LLM(model=model, cache_dir=cache, **PROFILE)
        if not all(any(bundle.rglob(name)) for name in ('llm.engine', 'visual.engine')):
            raise RuntimeError('Missing language or visual TensorRT engine')
        stamp.update(smoke_test(llm))
        temp = manifest.with_suffix(f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(stamp, indent=2) + '\n')
        temp.replace(manifest)
        print(manifest.read_text())
        return
    saved = json.loads(manifest.read_text())
    if any(saved.get(k) != v for k, v in stamp.items()) or not _is_ready(model, str(bundle), options):
        raise RuntimeError('Re-export on this Thor before serving')
    from experimental.server.cli import main
    flags = [item for k, v in PROFILE.items() for item in ('--' + k.replace('_', '-'), str(v))]
    key = os.environ.get('RAX_LOCAL_MODEL_API_KEY')
    main([model, '--cache-dir', cache, '--host', '127.0.0.1', '--port', str(port), '--served-model-name', MODEL,
          '--enable-auto-tool-choice', '--tool-call-parser', THOR['tool_call_parser'], *flags,
          *(['--api-key', key] if key else [])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('requirement', 'export', 'serve'))
    parser.add_argument('--home', type=Path, default=Path(os.environ.get('RAX_QWEN_HOME', Path.home()/'.cache/rax/qwen')))
    parser.add_argument('--port', type=int, default=LOCAL['port'])
    args = parser.parse_args()
    if args.mode == 'requirement':
        print(f"tensorrt-edgellm[server]=={THOR['edge_version']}")
    else:
        run(args.mode, args.home, args.port)
