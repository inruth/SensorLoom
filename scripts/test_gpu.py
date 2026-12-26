"""Tests Sensorloom on this computer's graphics card and writes a short report to send back.

    ~/venvs/3dgs/bin/python scripts/test_gpu.py          quick: COLMAP and 1000 steps of every trainer (5 to 10 minutes)
    ... scripts/test_gpu.py --full                       then full trainings with two profiles, compared (hours)
    Windows: venvs\\3dgs\\Scripts\\python scripts\\test_gpu.py     (or %USERPROFILE%\\venvs\\3dgs\\Scripts\\python)

    --profiles A,B     profiles that --full compares (default rtx4090,vram32)
    --trainers A,B     trainers that --full uses (default gsplat,inria3dgs)
    --iterations N     training steps in --full (default 30000)
    --photos N         photos in --full (default 160)

Everything goes to data/out/gputest_*; the report is data/out/gputest_report.txt. It names the hardware,
versions, times, memory and scores, no user, computer or folder names. The photos are the public sample
of scripts/get-sample.sh; --full gets the same photos in full size (18 MB each; CC BY 4.0, Matthew Guertin).
On a rented computer, scripts/test-gpu.sh installs everything first and then runs this.
"""

import argparse
import concurrent.futures
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'lib'))
OUT = ROOT / 'data' / 'out'
SAMPLE = ROOT / 'data' / 'in' / 'sample-tree'
SAMPLE_URL = 'https://github.com/inruth/sensorloom/releases/download/sample-tree-v1/sample-tree-v1.tar.gz'
SAMPLE_SHA = '49b7943a82ed5e3c2e5157fa2c11541c10a136b156d8c0a7678220336cd0ce64'
PHOTO_URL = 'https://huggingface.co/datasets/Matt1up/tree-minnetonka-photogrammetry/resolve/main/images/'
WIN = os.name == 'nt'
LOOM = [str(ROOT / 'bin' / ('loom.cmd' if WIN else 'loom'))]
report, problems = [], []


def names():
    """Of this user and computer; a container may have none."""
    for ask_name in (getpass.getuser, socket.gethostname):
        try:
            name = ask_name()
        except (KeyError, OSError, ImportError):
            continue
        if len(name) > 2 and name != 'root':
            yield name


def scrub(s):
    """Folder, user and computer names do not belong in the report: of a path outside Sensorloom only the end stays."""
    s = re.sub(r'\x1b\[[0-9;?]*[A-Za-z]', '', s)
    for p in (str(ROOT), str(ROOT).replace('\\', '/'), str(ROOT).replace('\\', '\\\\')):
        s = s.replace(p, '<sensorloom>')

    def short(m):
        parts = re.split(r'[\\/]+', m[0])
        keep = next((i for i, x in enumerate(parts) if x in ('site-packages', 'dist-packages')), len(parts) - 1)
        return '<folder>/' + '/'.join(parts[keep:])

    # a quoted path to its closing quote (it can have spaces), any other to the next space
    s = re.sub(r"""(?<=")(?:[A-Za-z]:[\\/]|/)[^"\n]*[\\/][^"\n]*(?=")|(?<=')(?:[A-Za-z]:[\\/]|/)[^'\n]*[\\/][^'\n]*(?=')""", short, s)
    s = re.sub(r"""(?<![\w.<>/\\-])(?:[A-Za-z]:[\\/]+|/)[^\s"':,;()<>|\\/]+(?:[\\/]+[^\s"':,;()<>|\\/]+)+[\\/]?""", short, s)
    s = re.sub(r'GPU-[0-9a-f-]{8,}', 'GPU-<id>', s)
    for name in names():
        s = re.sub(re.escape(name), '<name>', s, flags=re.I)
    return s


def say(line=''):
    print(scrub(line), flush=True)
    report.append(scrub(line))


def ask(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=120)
        return (r.stdout.strip() or r.stderr.strip()) if r.returncode == 0 else ''
    except (OSError, subprocess.TimeoutExpired):
        return ''


def first(s):
    return s.splitlines()[0].strip() if s else 'not found'


def ram_gb():
    if WIN:
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(f'x{i}', ctypes.c_ulonglong) for i in range(7)]

        m = M()
        m.n = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.x0 / 2**30
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30


def machine():
    say(f'Sensorloom test, {time.strftime("%Y-%m-%d")}, version {first(ask("git", "-C", str(ROOT), "log", "-1", "--format=%h of %cs"))}')
    name = platform.platform()
    if not WIN:
        name = f'{platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")}, kernel {platform.release()}'
    say(f'system    {name}{", in a container" if os.path.exists("/.dockerenv") else ""}')
    say(f'computer  {os.cpu_count()} threads, {ram_gb():.0f} GB RAM, {shutil.disk_usage(ROOT).free / 2**30:.0f} GB disk free')
    if not WIN and os.path.isdir('/dev/shm'):
        say(f'          shared memory {shutil.disk_usage("/dev/shm").total / 2**30:.1f} GB, {first(ask("gcc", "--version"))}')
    for line in ask('nvidia-smi', '--query-gpu=name,memory.total,memory.used,compute_cap,driver_version', '--format=csv,noheader').splitlines() or [
        'none found'
    ]:
        say(f'card      {line}')
        driver = re.search(r'(\d+)\.\d+(\.\d+)?$', line)
        if driver and int(driver[1]) < 580:
            problems.append(f'driver {driver[0]} is too old for CUDA 13: it needs 580 or newer')
    code = 'import torch; print("torch", torch.__version__, "sees", torch.cuda.get_device_name() if torch.cuda.is_available() else "NO CARD", torch.cuda.get_arch_list())'
    say(f'python    {platform.python_version()}, {first(ask(sys.executable, "-c", code))}')


def doctor():
    r = subprocess.run([*LOOM, 'doctor', '--json'], capture_output=True, text=True, errors='replace', cwd=ROOT)
    try:
        d = json.loads(r.stdout[r.stdout.index('{') :])
    except ValueError:
        problems.append('loom doctor did not answer: ' + scrub(r.stderr)[-300:])
        return {}
    say(f'profile   {d.get("profile") or d.get("profile_error")} ({d.get("profile_how", "")})')
    mods = d['modules']
    say('parts     missing: ' + (', '.join(k for k, v in mods.items() if not v['ok']) or 'none'))
    return mods


def loom(name, *args):
    """Run bin/loom, its output into a file; (worked, seconds)."""
    t = time.time()
    log = OUT / f'gputest_{name}.log'
    print(f'  running {name} ...', flush=True)
    with open(log, 'w', encoding='utf-8', errors='replace') as f:
        rc = subprocess.run([*LOOM, *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    return rc == 0, time.time() - t


def failure(name):
    problems.append(f'{name} failed')
    say(f'--- {name} failed; the end of its log:')
    for line in (OUT / f'gputest_{name}.log').read_text(encoding='utf-8', errors='replace').splitlines()[-25:]:
        say('    ' + scrub(line)[:300])


def read(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def train(name, dataset, trainer, *more):
    out = OUT / f'gputest_{name}'
    ok, _ = loom(name, 'pipeline', 'pipelines/colmap_to_splat.toml', '--input', f'dataset={dataset}', '--name', out.name, '--select', f'trainers={trainer}',
                 '--enable', 'split', '--enable', 'render', '--enable', 'eval', *more)  # fmt: skip
    if not ok:
        failure(name)
        return None
    s, e = read(out / 'train' / 'main.status.json'), read(out / 'eval' / 'summary.json').get('all', {})
    m = s.get('metrics', {})
    row = {'name': name, 'min': s.get('seconds', 0) / 60, 'vram': m.get('peak_vram_mb', 0), 'ram': m.get('peak_ram_mb', 0), 'n': gaussians(out / 'train' / 'splat.ply'),
           'psnr': e.get('psnr', 0), 'ssim': e.get('ssim', 0), 'lpips': e.get('lpips', 0), 'fit': m.get('fit', ''), 'out': out}  # fmt: skip
    say(f'{name:<22}{row["min"]:6.1f} min  VRAM {row["vram"]:6} MiB  RAM {row["ram"]:6} MiB  {row["n"]:9,} Gaussians  '
        f'PSNR {row["psnr"]:.2f}  SSIM {row["ssim"]:.3f}  LPIPS {row["lpips"]:.3f}{"  fitted: " + row["fit"] if row["fit"] else ""}')  # fmt: skip
    if not (out / 'train' / 'splat.ply').exists() or row['psnr'] < 10:
        problems.append(f'{name}: no usable splat (PSNR {row["psnr"]:.1f})')
    return row


def gaussians(ply):
    try:
        with open(ply, 'rb') as f:
            return int(re.search(rb'element vertex (\d+)', f.read(4000))[1])
    except (OSError, TypeError):
        return 0


def sfm(name, images, *more):
    out = OUT / f'gputest_{name}'
    ok, sec = loom(name, 'run', 'sfm.colmap', '--in', f'images={images}', '--out', out, *more)
    if not ok:
        failure(name)
        return None
    m = read(out / 'main.status.json').get('metrics', {})
    say(f'{name:<22}{sec / 60:6.1f} min  ' + ', '.join(f'{k} {v}' for k, v in m.items()))
    if 2 * m.get('registered', 0) < m.get('images', 0):
        problems.append(f'{name}: only {m.get("registered", 0)} of {m.get("images", 0)} photos placed')
    return out / 'dataset'


def fetch(url, to):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(to, 'wb') as f:
                shutil.copyfileobj(r, f)
                if f.tell() != int(r.headers.get('Content-Length') or f.tell()):
                    raise OSError('the download broke off')  # urllib does not say so itself
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3)


def sample():
    if (SAMPLE / 'sparse' / '0').is_dir():
        return
    print('  downloading the sample photos (130 MB) ...', flush=True)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    t = SAMPLE.parent / 'sample.tar.gz'
    fetch(SAMPLE_URL, t)
    if hashlib.sha256(t.read_bytes()).hexdigest() != SAMPLE_SHA:
        raise SystemExit('the sample download is damaged; try again')
    with tarfile.open(t) as f:
        f.extractall(SAMPLE.parent, filter='data')
    t.unlink()


def photos(n, width=2560):
    """The sample's photos from the original dataset, `width` pixels wide."""
    from loom_cv import cv2

    to = ROOT / 'data' / 'in' / f'gputest-photos-{n}' / 'images'
    to.mkdir(parents=True, exist_ok=True)
    names = sorted((p.name for p in (SAMPLE / 'images').iterdir()), key=lambda s: int(re.sub(r'\D', '', s) or 0))[:n]

    def one(name):
        if (to / name).exists():
            return
        raw = to / (name + '.part')
        fetch(PHOTO_URL + name, raw)
        im = cv2.imread(str(raw))
        raw.unlink()
        cv2.imwrite(
            str(to / name), cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

    print(f'  downloading {len(names)} photos in full size (up to {len(names) * 19 / 1000:.1f} GB) ...', flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        list(ex.map(one, names))
    return to.parent


def detail(row):
    """PSNR against the test photos in their full size: renders of a smaller training are enlarged."""
    from loom_cv import cv2
    import numpy as np

    test, ren, got = row['out'] / 'split' / 'test' / 'images', row['out'] / 'render' / 'renders', []
    for p in sorted(test.rglob('*.jpg')):
        a, b = cv2.imread(str(p)), cv2.imread(str(ren / p.relative_to(test).with_suffix('.png')))
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
        got.append(-10 * np.log10(max(((a / 255.0 - b / 255.0) ** 2).mean(), 1e-10)))
    return sum(got) / max(len(got), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--profiles', default='rtx4090,vram32')
    ap.add_argument('--trainers', default='gsplat,inria3dgs')
    ap.add_argument('--iterations', type=int, default=30000)
    ap.add_argument('--photos', type=int, default=160)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob('gputest_*'):  # of an earlier test
        shutil.rmtree(old) if old.is_dir() and not old.is_symlink() else old.unlink()
    try:
        machine()
        mods = doctor()
        sample()
        say('\nQuick test: does every part work on this card?')
        sfm('colmap', SAMPLE, '--set', 'fov_deg=68.8')
        for t in ('gsplat', 'inria3dgs', '3dgut'):
            m = mods.get(f'trainers.{t}')
            if m is None or not m['ok']:
                say(f'{t:<22}not installed' if m else f'{t:<22}not for this system')
                continue
            train(t, SAMPLE, t, '--set', 'train.iterations=1000')
        if a.full:
            say(f'\nFull trainings: {a.iterations} steps, {a.photos} photos of 2560 px; scores at 1920 px, "detail" is the PSNR at 2560 px')
            data = sfm('colmap_full', photos(a.photos), '--set', 'fov_deg=68.8')
            for t in a.trainers.split(',') if data else []:
                for p in a.profiles.split(','):
                    row = train(f'{t}_{p}', data, t, '--profile', p, '--set', f'train.iterations={a.iterations}', '--set', 'eval.max_width=1920')
                    if row:
                        say(f'{"":<22}detail {detail(row):.2f}')
    except KeyboardInterrupt:
        problems.append('stopped by the user')
    except Exception as e:
        problems.append(f'the test itself stopped: {type(e).__name__}: {e}')
    say('\nResult: ' + ('everything works' if not problems else f'{len(problems)} problem(s)'))
    for p in problems:
        say('  - ' + p)
    to = OUT / 'gputest_report.txt'
    to.write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'\nThe report to send back: {to}')
    sys.exit(bool(problems))


if __name__ == '__main__':
    main()
