"""scripts/test_gpu.py: its report is sent to others, so it must not name the user, the computer or folders."""

import getpass
import importlib.util
import socket
from pathlib import Path

spec = importlib.util.spec_from_file_location('test_gpu_script', Path(__file__).parent.parent / 'scripts' / 'test_gpu.py')
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_report_names_nobody(monkeypatch):
    monkeypatch.setattr(getpass, 'getuser', lambda: 'annika')
    monkeypatch.setattr(socket, 'gethostname', lambda: 'annikas-pc')
    for text, want in [
        (
            f'{script.ROOT}/lib/x.py by annika on annikas-pc, GPU-1a2b3c4d-55aa \x1b[31mred\x1b[0m',
            '<sensorloom>/lib/x.py by <name> on <name>s-pc, GPU-<id> red',
        ),
        ('File "/home/annika/Acme Corp/venvs/3dgs/lib/python3.12/site-packages/torch/x.py", line 3', 'File "<folder>/site-packages/torch/x.py", line 3'),
        ('see /mnt/acme/run/a.log: failed', 'see <folder>/a.log: failed'),
        (r'File "C:\Users\Annika B\venvs\3dgs\a.py", line 3', 'File "<folder>/a.py", line 3'),
        (r'cannot open D:\acme\data\b.jpg', 'cannot open <folder>/b.jpg'),
        ('[12/160] 3 it/s, 1/2 done', '[12/160] 3 it/s, 1/2 done'),
    ]:
        assert script.scrub(text) == want


def test_a_container_without_user_names(monkeypatch):
    def none():
        raise KeyError('uid not found')

    monkeypatch.setattr(getpass, 'getuser', none)
    assert script.scrub('ok') == 'ok'
