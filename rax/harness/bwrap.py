"""Shared Bubblewrap sandbox flags, preflight probe, and Ubuntu AppArmor diagnostics."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from rax.storage_root import PROJECT

_APPARMOR_USERNS_SYSCTL = Path('/proc/sys/kernel/apparmor_restrict_unprivileged_userns')
_BWRAP_PROFILE_SRC = Path('/usr/share/apparmor/extra-profiles/bwrap-userns-restrict')
_BWRAP_PROFILE_DST = Path('/etc/apparmor.d/bwrap-userns-restrict')


def isolation(*, label: str = 'Bubblewrap', which=None) -> list[str]:
    finder = shutil.which if which is None else which
    bwrap = finder('bwrap')
    if not bwrap:
        verb = 'require' if label.endswith('s') else 'requires'
        raise RuntimeError(f'{label} {verb} Bubblewrap (bwrap)')
    return [
        bwrap, '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent',
        '--new-session', '--cap-drop', 'ALL', '--clearenv', '--proc', '/proc', '--dev', '/dev',
    ]


def apparmor_hint(
    *,
    sysctl: Path = _APPARMOR_USERNS_SYSCTL,
    profile_src: Path = _BWRAP_PROFILE_SRC,
    profile_dst: Path = _BWRAP_PROFILE_DST,
) -> str:
    """Return Ubuntu 24.04 AppArmor remediation when unprivileged userns restriction is active."""
    try:
        restricted = sysctl.read_text(encoding='utf-8').strip() == '1'
    except OSError:
        return ''
    if not restricted:
        return ''
    if not profile_dst.exists():
        return (
            'Ubuntu AppArmor restricts unprivileged userns and '
            f'{profile_dst} is missing. Enable the packaged profile with:\n'
            '  sudo apt-get install --no-install-recommends apparmor-profiles && '
            f'sudo ln -sT {profile_src} {profile_dst} && '
            f'sudo /usr/sbin/apparmor_parser -r {profile_dst}'
        )
    return (
        f'Ubuntu AppArmor restricts unprivileged userns ({profile_dst} exists); '
        'check `sudo aa-status | grep -E "bwrap|unpriv_bwrap"` and '
        '`sudo journalctl -k --since "5 minutes ago" -g "apparmor.*(bwrap|userns)" --no-pager`.'
    )


def preflight(*, label: str = 'Bubblewrap', which=None, run=None) -> None:
    """Verify Bubblewrap namespace creation before acquiring any robot lease."""
    args = isolation(label=label, which=which)
    for path in ('/usr', '/bin', '/lib', '/lib64'):
        if Path(path).exists():
            args.extend(['--ro-bind', path, path])
    runner = subprocess.run if run is None else run
    result = runner([*args, '--', '/usr/bin/true'], capture_output=True, text=True, timeout=10)
    if result.returncode:
        parts = [f'{label} sandbox unavailable.']
        stderr = (result.stderr or '').strip()
        if stderr:
            parts.append(stderr)
        hint = apparmor_hint()
        if hint:
            parts.append(hint)
        parts.append(f'See "Bubblewrap namespace setup" in {PROJECT / "docs/AGENT_HARNESSES.md"}.')
        raise RuntimeError(' '.join(parts))


if __name__ == '__main__':
    preflight(label='Qwen')
    print('PASS: Bubblewrap sandbox')
