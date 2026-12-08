"""Build and serve the pinned model with the operator's dedicated Thor interpreter."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import socket
import time

MODEL = 'Qwen/Qwen3.5-4B'
REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
EDGE_VERSION = '0.11.1'
PROFILE = dict(max_input_len=8192, max_kv_cache_capacity=9216, max_batch_size=1,
               max_image_tokens=1024, max_image_tokens_per_image=512)
WIRE_LIMIT = 16 << 20


def messages(request):
    """Accept text and inline pixels only. Never pass client paths or URLs to the runtime."""
    from PIL import Image
    if not isinstance(request, dict) or set(request) != {'system', 'prompt', 'images'}:
        raise ValueError('invalid request')
    for field, limit in [('system', 20000), ('prompt', 16000)]:
        if not isinstance(request[field], str) or len(request[field]) > limit:
            raise ValueError('invalid ' + field)
    images = request['images']
    if not isinstance(images, list) or len(images) > 2:
        raise ValueError('too many images')
    parts = []
    for item in images:
        mime, data = item['mimeType'], item['data']
        types = {'image/jpeg': 'JPEG', 'image/png': 'PNG'}
        if mime not in types or not isinstance(data, str) or len(data) > 7 << 20:
            raise ValueError('invalid image')
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=[types[mime]]) as img:
            if img.width * img.height > 12_000_000:
                raise ValueError('oversized image')
            img.verify()
        parts.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}})
    parts.append({'type': 'text', 'text': request['prompt']})
    return [{'role': 'system', 'content': request['system']}, {'role': 'user', 'content': parts}]


def load(home, build):
    from importlib.metadata import version
    from experimental.server import LLM
    from experimental.server.runtime.engine_build import BuildOptions, _is_ready, bundle_cache_path
    import tensorrt
    if version('tensorrt-edgellm') != EDGE_VERSION:
        raise RuntimeError('Install the pinned TensorRT Edge-LLM release')
    model, cache = str(home / 'checkpoint'), str(home / 'engines')
    options = BuildOptions(**PROFILE)
    bundle = Path(bundle_cache_path(model, cache, options))
    stamp = dict(model=MODEL, revision=REVISION, profile=PROFILE, edge=EDGE_VERSION,
                 tensorrt=tensorrt.__version__, bundle=str(bundle))
    if not build:
        manifest = json.loads((home / 'ready.json').read_text())
        if any(manifest.get(k) != v for k, v in stamp.items()) or not _is_ready(model, str(bundle), options):
            raise RuntimeError('Export Qwen again on this Thor before launch')
    llm = LLM(model=model, cache_dir=cache, **PROFILE)
    if not all(any(bundle.rglob(name)) for name in ('llm.engine', 'visual.engine')):
        raise RuntimeError('Missing language or visual TensorRT engine')
    return llm, stamp


def generate(llm, payload, limit):
    from experimental.server import SamplingParams
    return llm.chat(messages(payload), SamplingParams(max_tokens=limit, temperature=0,
                                                       enable_thinking=False)).text


def export(home):
    from huggingface_hub import snapshot_download
    from PIL import Image
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    snapshot_download(MODEL, revision=REVISION, local_dir=str(home / 'checkpoint'),
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
    llm, stamp = load(home, True)
    buffer = io.BytesIO()
    Image.new('RGB', (224, 224), 'red').save(buffer, format='PNG')
    sample = dict(system='Answer in one word.', prompt='What color is this square?', images=[
        dict(mimeType='image/png', data=base64.b64encode(buffer.getvalue()).decode())])
    timings = []
    for _ in range(4):
        start = time.perf_counter()
        reply = generate(llm, sample, 16)
        timings.append(round(1000 * (time.perf_counter() - start), 1))
        if 'red' not in reply.lower():
            raise RuntimeError(f'Vision smoke test failed: {reply!r}')
    stamp.update(cold_image_ms=timings[0], warm_image_ms=timings[1:])
    tmp = home / f'.ready-{os.getpid()}.json'
    tmp.write_text(json.dumps(stamp, indent=2) + '\n')
    tmp.replace(home / 'ready.json')
    print(json.dumps(stamp, indent=2))


def serve(home, address, ledger, budget):
    llm, _ = load(home, False)
    remaining = budget - (int(ledger.read_text()) if ledger.exists() else 0)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(address))
        os.chmod(address, 0o600)
        sock.listen(1)
        while True:
            conn, _ = sock.accept()
            with conn, conn.makefile('rb') as stream:
                conn.settimeout(60)
                try:
                    raw = stream.readline(WIRE_LIMIT + 1)
                    if len(raw) > WIRE_LIMIT or not raw.endswith(b'\n'):
                        raise ValueError('invalid frame')
                    if remaining <= 0:
                        raise ValueError('session model call budget exhausted')
                    remaining -= 1
                    tmp = ledger.with_suffix('.tmp')
                    tmp.write_text(str(budget - remaining))
                    tmp.replace(ledger)
                    result = {'text': generate(llm, json.loads(raw), 768)}
                except Exception as exc:
                    result = {'error': str(exc)[:512]}
                try:
                    conn.sendall(json.dumps(result).encode() + b'\n')
                except OSError:
                    pass


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['export', 'serve'])
    p.add_argument('home', type=Path)
    p.add_argument('--address', type=Path)
    p.add_argument('--ledger', type=Path)
    p.add_argument('--budget', type=int)
    args = p.parse_args()
    if args.mode == 'export':
        export(args.home)
    else:
        serve(args.home, args.address, args.ledger, args.budget)
