"""The Windows bundle has no vendor/ (app/release.ps1): only Linux-only modules may use it."""

import os
import tomllib

MODULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modules')


def test_only_linux_modules_use_vendor():
    users = []
    for d, _, files in os.walk(MODULES):
        if any('LOOM_VENDOR' in open(os.path.join(d, f), encoding='utf-8').read() for f in files if f.endswith(('.py', '.sh'))):
            users.append(os.path.relpath(d, MODULES).split(os.sep)[:2])
    assert users  # the search works
    for u in users:
        with open(os.path.join(MODULES, *u, 'module.toml'), 'rb') as f:
            assert tomllib.load(f)['module'].get('os') == 'linux', '/'.join(u)
