"""Host operator controls for Evo sessions (`scripts/rax arm|disarm|status|requests|reply|ship`).

Commands:
    arm [minutes]       enable the run bound to the newest Evo session (asks to confirm e-stop)
    disarm              disarm every session
    status              arming state and open requests of recent sessions
    requests            list open agent requests awaiting the operator
    reply [text]        answer the oldest open request ("done" for a reset)
    ship [--dry-run]    zip and ship finished sessions now (needs RAX_SHIP_DEST)
"""
from __future__ import annotations

import sys
import time

from rax.operator import arming, shipping
from rax.service import requests as operator_requests
from rax.storage_root import artifact_root

USAGE = 'usage: scripts/rax arm [minutes] | disarm | status | requests | reply [text] | ship [--dry-run]'


def _ask(prompt: str) -> str:
    """Prompt directly on the controlling terminal."""
    try:
        with open('/dev/tty', 'w') as out, open('/dev/tty') as tty:
            out.write(prompt)
            out.flush()
            return tty.readline().strip()
    except OSError:
        sys.exit('no terminal to confirm on')


def _sessions(action: str):
    found = sorted(
        (p.parent for p in (artifact_root() / 'sessions').glob('*/operator-input.json')),
        key=lambda p: (p / 'operator-input.json').stat().st_mtime,
    )
    if action != 'disarm':
        found = [root for root in found if arming.configured_robot(root) == 'evo-v3']
    return found


def main(argv: list[str] | None = None, *, prompt_fn=_ask) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else 'status'
    rest = args[1:]

    if action == 'ship':
        prev_argv = sys.argv
        try:
            sys.argv = ['rax.operator.shipping', '--sweep', *rest]
            shipping.main()
        finally:
            sys.argv = prev_argv
        return 0

    sessions = _sessions(action)

    if action == 'disarm':
        failed = False
        for root in sessions:
            try:
                if arming.arm_file(root).is_file():
                    arming.write(root, False, reason='disarmed by the operator')
            except FileNotFoundError:
                continue  # The Evo run ended or the session has no binding yet.
            except (OSError, ValueError) as error:
                print(f'Disarm unconfirmed for {root.name}: {error}', file=sys.stderr)
                failed = True
        if failed:
            sys.exit('Confirm the stop on Evo.')
        print('All sessions disarmed. Confirm the stop on Evo.')
        return 0

    if action == 'arm':
        if not sessions:
            sys.exit('no Evo v3 sessions')
        root = sessions[-1]
        minutes = float(rest[0]) if rest else None
        print(f'session: {root.name}')
        answer = prompt_fn(
            'Enable motion for this Evo run, including later sessions on it? '
            'With a person at the emergency stop and the workspace clear, type ARM: '
        )
        if answer != 'ARM':
            sys.exit('not armed')
        arming.arm_evo_session(root, minutes=minutes)
        print(arming.format_status_line(root))
        return 0

    if action == 'status':
        for root in sessions[-5:]:
            print(arming.format_status_line(root))
            for request in operator_requests.pending(root):
                print(f"   OPEN {request['kind'].upper()} {request['id']}: {request['message']}")
        return 0

    if action in ('requests', 'reply'):
        open_requests = sorted(
            ((r['created'], root, r) for root in sessions for r in operator_requests.pending(root)),
            key=lambda item: item[0],
        )
        if not open_requests:
            sys.exit('no open requests')
        if action == 'requests':
            for _, root, r in open_requests:
                stamp = time.strftime('%H:%M:%S', time.localtime(r['created']))
                print(f"{r['kind'].upper():5s} {stamp} {root.name}\n  {r['message']}")
            return 0
        _, root, r = open_requests[0]
        text = ' '.join(rest) or ('Scene reset done.' if r['kind'] == 'reset' else '')
        if not text:
            text = prompt_fn(f"{r['kind'].upper()}: {r['message']}\nYour answer: ")
        operator_requests.reply(root, r['id'], text, by='rax-operator')
        print(f"answered {r['kind']} request {r['id']}")
        return 0

    sys.exit(USAGE)


if __name__ == '__main__':
    raise SystemExit(main())
