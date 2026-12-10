"""Small pieces the local model relay uses: call counting and bounded Unix server."""
import json
import os
from pathlib import Path
import socketserver
import threading


class _Bounded:
    """At most eight concurrent requests; extra connections are closed at once."""
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class UnixHTTPServer(_Bounded, socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    pass


class CallCounter:
    """Model calls of a session, persisted so the cap spans every launch (resume)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.value = 0
        if self.path is not None and self.path.is_file():
            self.value = int(json.loads(self.path.read_text()).get('calls', 0))

    def admit(self, maximum):
        """Reserve one call before forwarding. The budget persists across process restarts."""
        with self.lock:
            if self.value >= maximum:
                return False
            self.value += 1
            if self.path is not None:
                temporary = self.path.with_suffix('.tmp')
                temporary.write_text(json.dumps({'calls': self.value}))
                os.replace(temporary, self.path)
            return True
