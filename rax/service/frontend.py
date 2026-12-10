"""Host-owned robot/API MCP server: the agent's only path to the robot and to Gemini.

One process per session owns the robot backend (rax.robots.registry). It speaks
newline-delimited JSON-RPC (MCP tools) on a private Unix socket, multiplexing the
agent CLI's stdio bridge (rax/harness/mcp_bridge.py) and the agent's own
Python scripts (sdk/runtime.py). Ordinary calls share one
dispatcher, so two clients never start motion at once. Backends can declare
status tools that use a separate dispatcher. Stop tools bypass both dispatchers
and frontend audit I/O; the backend records their execution. Socket reads and image
writes do not occupy a dispatcher. Without --socket it serves one client on stdin/stdout.
"""
import argparse
import os
import signal
import socket
import sys
from pathlib import Path

from rax.robots.registry import make_backend
from rax.vision.client import LocalVisionService

from .config import Configuration
from .dispatch import MCP_SURFACES, ToolDispatcher
from .gemini.openrouter import GeminiRouter, load_key
from .plugins import load_task_plugin
from .session import Session
from .transport import MCPTransport


class Frontend(ToolDispatcher):
    """Own the components of one trusted session and expose them through MCP."""

    def __init__(self, session, backend, gemini=None, *, started_at=None, read_only=False, vision=None,
                 mcp_surface='core'):
        super().__init__(session, backend, gemini, started_at=started_at, read_only=read_only,
                         mcp_surface=mcp_surface)
        self.plugin = load_task_plugin(session.config, backend)
        if self.plugin and self.plugin.disables_gemini:
            self.gemini = None
        self.check_tool_names()
        self.vision = vision if vision is not None else LocalVisionService.try_create(self.workspace)
        self.transport = MCPTransport(self)

    def handle(self, request):
        return self.transport.handle(request)

    def serve_socket(self, listener, stop=None):
        return self.transport.serve_socket(listener, stop)

    def serve(self, reader, writer):
        return self.transport.serve(reader, writer)

    def close(self):
        self.closing.set()
        try:
            if self.vision:
                self.vision.close()
            if self.plugin:
                self.plugin.close()
            self.backend.close()
        finally:
            self.s.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--socket', type=Path, help='Serve this private Unix socket instead of stdio')
    parser.add_argument('--gemini-provider', choices=('openrouter', 'google'), default='openrouter')
    parser.add_argument('--key-file', type=Path, help='OpenRouter key for gemini_generate (optional)')
    parser.add_argument('--started-at', type=float, help='Launch wall-clock start (epoch seconds)')
    parser.add_argument('--read-only', action='store_true')
    parser.add_argument('--mcp-surface', choices=MCP_SURFACES, default='core',
                        help='MCP tools/list surface: core (progressive discovery via api.tool) or full')
    args = parser.parse_args()
    config = Configuration.load(args.config)
    key = load_key(args.key_file) if args.key_file else None
    session = Session(config)
    try:
        backend = make_backend(config)
    except BaseException:
        session.close()
        raise
    if hasattr(backend, 'probe_capabilities'):
        backend.probe_capabilities()
    from .gemini.google import GoogleGeminiRouter
    router = GoogleGeminiRouter if args.gemini_provider == 'google' else GeminiRouter
    frontend = Frontend(session, backend, router(key) if key else None,
                        started_at=args.started_at, read_only=args.read_only,
                        mcp_surface=args.mcp_surface)
    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.socket:
            args.socket.unlink(missing_ok=True)
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(args.socket))
                os.chmod(args.socket, 0o600)
                listener.listen(16)
                print(f'MCP listening on {args.socket}', flush=True)
                frontend.serve_socket(listener)
        else:
            frontend.serve(sys.stdin, sys.stdout)
    finally:
        frontend.close()
        if args.socket:
            args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
