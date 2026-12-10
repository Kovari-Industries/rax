"""Exclusive Evo session ownership, heartbeat, and recovery evidence."""
import threading
import time
import uuid

from . import run_binding
from .client import send_request


class EvoLease:
    def __init__(self, root, options):
        self.root, self.options = root, options
        self.session_id = None
        self._stop_owner = None
        self.closed = False
        self._session_lock = threading.Lock()
        self._stop = threading.Event()
        self._heartbeat_thread = None
        self._failure = None
        self._lease_lost = None
        self._lost_session_id = None
        self._motion_run = None
        self.last_action_id = None

    def rpc(self, method, params, **kwargs):
        owner = self.session_id
        if owner is None and method in ("hold", "cancel", "close_session"):
            owner = self._stop_owner
        return send_request(self.options, method, params, owner=owner, **kwargs)

    @property
    def has_stop_owner(self):
        return bool(self.session_id or self._stop_owner)

    def withdraw(self, reason=None):
        """Stop renewing the lease. An uncertain motion outcome is a permanent failure."""
        if reason is not None:
            self._failure = reason
        self._stop.set()

    def note_missing_session(self, error):
        with self._session_lock:
            if self.session_id:
                self._lost_session_id = self.session_id
                self._lease_lost = str(error)
                self.session_id = None
                self._stop.set()

    @property
    def stopped(self):
        return self._stop.is_set()

    @staticmethod
    def _session_action_sequence(action_id, session_id):
        if not isinstance(action_id, str) or not isinstance(session_id, str) or not session_id:
            return None
        prefix = session_id + "-"
        if not action_id.startswith(prefix):
            return None
        suffix = action_id[len(prefix):]
        if not suffix.isascii() or not suffix.isdigit():
            return None
        return int(suffix)

    def _is_own_lease_expiry_stop(self, last):
        """Accept Evo's verified synthetic stop action created when a retained-grip lease expires."""
        owner = self._lost_session_id or self._stop_owner
        if not isinstance(last, dict) or not owner:
            return False
        if last.get("state") != "failed" or last.get("reason") != "client lease expired":
            return False
        if last.get("physical_stop_verified") is not True:
            return False
        last_seq = self._session_action_sequence(last.get("action_id"), owner)
        if last_seq is None:
            return False
        prev_seq = self._session_action_sequence(self.last_action_id, owner)
        if prev_seq is not None and last_seq <= prev_seq:
            return False
        return True

    def _probe_reopen_after_lease_loss(self):
        """Confirm Evo is idle, armed, healthy, and unowned before re-opening a lost lease."""
        try:
            status = self.rpc("status", {}, timeout=1.0)
        except Exception as error:
            return False, f"status probe failed: {error}", None
        if not self._motion_run or status.get("motion_run") != self._motion_run:
            return False, "cannot verify the original Evo motion run", None
        if "active_action" not in status or status["active_action"] is not None:
            return False, "active action still running", None
        if "owner" not in status or status["owner"] is not None:
            return False, f"session owned by {status.get('owner')}", None
        if status.get("armed") is not True:
            return False, "robot is not armed", None
        if status.get("feedback_fresh") is not True:
            return False, "robot feedback is not fresh", None
        if status.get("motion_blocked") is not False:
            return False, "motion is blocked", None
        state = status.get("state")
        if not isinstance(state, dict) or "fault" not in state or state["fault"] is not None:
            return False, "cannot verify fault-free feedback", None
        last = status.get("last_action")
        if "last_action" not in status or (last is not None and not isinstance(last, dict)):
            return False, "missing action history", None
        if self.last_action_id and (
            last is None
            or (
                last.get("action_id") != self.last_action_id
                and not self._is_own_lease_expiry_stop(last)
            )
        ):
            return False, "missing stop evidence for the last accepted action", None
        if last is not None and last.get("physical_stop_verified") is not True:
            return False, "last action physical stop is not verified", None
        verified_id = last.get("action_id") if isinstance(last, dict) else None
        return True, "", verified_id

    def ensure(self):
        with self._session_lock:
            if self._failure:
                raise ConnectionError(
                    f"Evo session lost; start a new session: {self._failure}"
                )
            verified_last_id = None
            if self._lease_lost:
                thread = self._heartbeat_thread
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=0.5)
                    if thread.is_alive():
                        raise ConnectionError("previous heartbeat has not exited")
                ok, detail, verified_last_id = self._probe_reopen_after_lease_loss()
                if not ok:
                    raise ConnectionError(
                        f"Evo session lost ({self._lease_lost}); cannot reconnect yet: {detail}"
                    )
            elif self.session_id:
                return
            operator = self.root / "operator"
            operator.mkdir(mode=0o700, exist_ok=True)
            ident = uuid.uuid4().hex
            value = self.rpc(
                "open_session",
                {"session_id": ident, "directory": str(self.root.resolve()),
                 "motion_scope": "evo_run"},
            )
            if value.get("robot", "evo-v3") != "evo-v3" or value.get("session_id") != ident or value.get("lease_s") != 0.5:
                raise ValueError("unexpected Evo session contract")
            if self._lease_lost and value.get("motion_run") != self._motion_run:
                raise ConnectionError("Evo motion run changed during lease recovery")
            run_binding.bind_evo_run(self.root, self.options["control_socket"], value.get("motion_run"))
            if self._failure or self.closed:
                raise ConnectionError("Evo adapter stopped during session open")
            self._motion_run = value["motion_run"]
            self.session_id = ident
            if self._lease_lost and isinstance(verified_last_id, str):
                self.last_action_id = verified_last_id
            self._stop_owner = None
            self._lost_session_id = None
            self._lease_lost = None
            self._stop.clear()
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat, name="evo-session-lease", daemon=True
            )
            self._heartbeat_thread.start()

    def _heartbeat_lost(self, error):
        if not self._stop.is_set():
            # A lost reply does not prove Evo released the owner. Keep its ID
            # exclusively for priority stops while the watchdog expires.
            self._stop_owner = self.session_id
            self._lost_session_id = self.session_id
            self._lease_lost = str(error) or type(error).__name__
            self.session_id = None
            self._stop.set()

    def _heartbeat(self):
        sequence = 0
        while not self._stop.is_set():
            sequence += 1
            sent = time.monotonic()
            try:
                # Schedule from transmission. Leave time for Evo to receive the
                # next heartbeat inside its 500 ms lease after a delayed reply.
                self.rpc("heartbeat", {"sequence": sequence}, timeout=0.48)
            except TimeoutError:
                if self._stop.is_set():
                    return
                # Confirm directly with Evo whether the lease survived a transient socket stall.
                sequence += 1
                try:
                    self.rpc("heartbeat", {"sequence": sequence}, timeout=0.48)
                except Exception as retry_error:
                    self._heartbeat_lost(retry_error)
                    return  # Evo's own lease watchdog withdraws motion.
            except Exception as error:
                self._heartbeat_lost(error)
                return  # Evo's own lease watchdog withdraws motion.
            self._stop.wait(max(0.0, 0.1 - (time.monotonic() - sent)))

    def idle_after_timeout(self, request_id, last_id, before_us):
        try:
            status = self.rpc("status", {"discard_preparation": request_id}, timeout=1.0)
            last = status["last_action"]
            if (status["active_action"] is not None or status["motion_blocked"] is not False
                    or status["feedback_fresh"] is not True or status["state"].get("fault") is not None):
                return False
            if last is None:
                return True
            if last.get("physical_stop_verified") is False:
                return False
            if last_id is not None:
                return last["action_id"] == last_id
            return 0 < last["start_source_us"] < before_us - 500_000
        except Exception:
            # Missing evidence or an accepted request leaves the outcome unknown.
            return False

    def close(self):
        try:
            if self.session_id or self._stop_owner:
                self.rpc("close_session", {}, timeout=0.2)
        except Exception as error:
            self._failure = self._failure or str(error)
        finally:
            self._stop.set()
            if self._heartbeat_thread:
                self._heartbeat_thread.join(timeout=0.5)
