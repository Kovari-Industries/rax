import pytest

from rax.harness import bwrap


def test_sandbox_preflight_rejects_namespace_failure(monkeypatch):
    import subprocess
    monkeypatch.setattr(bwrap.shutil, 'which', lambda _: '/usr/bin/bwrap')
    monkeypatch.setattr(bwrap, 'apparmor_hint', lambda: '')
    def failed(argv, **kwargs):
        assert '--unshare-all' in argv
        return subprocess.CompletedProcess(argv, 1, '', 'namespace denied')
    monkeypatch.setattr(subprocess, 'run', failed)
    with pytest.raises(RuntimeError, match='sandbox unavailable.*namespace denied.*Bubblewrap namespace setup'):
        bwrap.preflight()


def test_bwrap_apparmor_hint_and_preflight_surface_remediation(tmp_path, monkeypatch):
    import subprocess

    sysctl = tmp_path / 'sysctl'
    src = tmp_path / 'extra-bwrap'
    dst = tmp_path / 'etc-bwrap'
    sysctl.write_text('0\n')
    assert bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst) == ''
    sysctl.write_text('1\n')
    missing_hint = bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst)
    assert 'apparmor_parser -r' in missing_hint and str(dst) in missing_hint
    dst.write_text('profile bwrap')
    present_hint = bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst)
    assert 'aa-status' in present_hint and 'journalctl' in present_hint

    monkeypatch.setattr(bwrap, 'apparmor_hint', lambda: missing_hint)
    with pytest.raises(RuntimeError, match='apparmor_parser -r'):
        bwrap.preflight(
            label='OpenCode',
            which=lambda _: '/usr/bin/bwrap',
            run=lambda argv, **kw: subprocess.CompletedProcess(argv, 1, '', 'uid map denied'),
        )
