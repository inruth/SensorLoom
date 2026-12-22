"""Sanity check of the CUDA 13 platform: toolkit, driver, and the torch build of each runtime."""

import os
import shutil
import subprocess

E = os.environ
print(f'CUDA_HOME={E.get("CUDA_HOME", "unset")}  TORCH_CUDA_ARCH_LIST={E.get("TORCH_CUDA_ARCH_LIST", "unset")}')


def run(*cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        print(f'{cmd[0]} missing')
        return
    out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True)
    lines = (out.stdout.strip() or out.stderr.strip()).splitlines()
    print(lines[-1] if lines else f'{cmd[0]}: exit {out.returncode}')


run('nvcc', '--version')
run('nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader')
for rt in ('GS', 'GRUT'):
    py = E.get(f'LOOM_PY_{rt}', '')
    if not os.path.exists(py):
        print(f'missing runtime: {py}')
        continue
    run(
        py,
        '-c',
        'import torch,sys; print(sys.executable, "torch", torch.__version__, "cuda", torch.version.cuda, "ok" if torch.cuda.is_available() else "NO GPU")',
    )
