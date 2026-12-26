"""Helpers for entry scripts to report to the runner (docs/MODULES.md, "Reporting to the runner").

    import loom
    loom.stage('matching')
    for img in loom.track(images, label='images'): ...
    loom.metric('psnr', 27.4)

They only print `@loom ...` lines on stdout, so any language can do the same.
"""

import os
import shutil
import sys
import time

_last = 0.0


def link(src, dst):
    """Make `dst` stand for the file or folder `src` without copying it: a symbolic link; on
    Windows, where those need special rights, a junction (folder) or hard link (file)."""
    src = os.path.realpath(src)
    if sys.platform != 'win32':
        os.symlink(src, dst)
    elif os.path.isdir(src):
        import _winapi

        _winapi.CreateJunction(src, os.path.abspath(dst))
    else:
        try:
            os.link(src, dst)
        except OSError:  # another drive
            shutil.copy2(src, dst)


def stage(label):
    print(f'@loom stage {label}', flush=True)


def progress(done, total, label='', every=1.0):
    """Throttled: at most one line per `every` seconds, plus the final one."""
    global _last
    now = time.monotonic()
    if done < total and now - _last < every:
        return
    _last = now
    print(f'@loom progress {done} {total}' + (f' {label}' if label else ''), flush=True)


def metric(key, value):
    print(f'@loom metric {key} {value}', flush=True)


def warn(text):
    """The step goes on, but its result may not be what was wanted: shown with the run, not only in its log."""
    print(f'@loom warn {" ".join(text.split())}', flush=True)


def track(iterable, total=None, label=''):
    """Yield from `iterable`, reporting progress as it goes."""
    total = len(iterable) if total is None else total
    i = 0
    for i, x in enumerate(iterable):
        progress(i, total, label)
        yield x
    progress(total, total, label)
