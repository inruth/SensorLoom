"""Do all programs in an installed Sensorloom find their DLLs on a Windows without Microsoft's Visual C++ runtime?

    python dll_imports.py SPARE PROGRAM_FOLDER TOOLS_FOLDER VENV...

For CI, in the container of test-clean-windows.ps1. That Windows has no desktop, so it lacks DLLs every
other Windows has (opengl32, d3d11, ...): those are copied from SPARE, the System32 of the machine around
it, and listed. The runtime (msvcp140.dll, ...) must be where the program that needs it looks for it.
"""

import os
import re
import shutil
import struct
import sys

RUNTIME = re.compile(r'(msvcp|vcruntime|vcomp|concrt|vccorlib|vcamp|mfc)\d+\w*\.dll')
SYSTEM = os.path.join(os.environ['SystemRoot'], 'System32')


def imports(path):
    """Names of the DLLs a program cannot start without."""
    with open(path, 'rb') as f:
        b = f.read()
    if b[:2] != b'MZ':
        return []
    pe = struct.unpack_from('<I', b, 0x3C)[0]
    n, opt = struct.unpack_from('<H', b, pe + 6)[0], struct.unpack_from('<H', b, pe + 20)[0]
    o = pe + 24
    if struct.unpack_from('<H', b, o)[0] != 0x20B:
        return []  # 32 bits: installers in setuptools and the like
    sections = [struct.unpack_from('<IIII', b, o + opt + 40 * i + 8) for i in range(n)]

    def at(rva):
        return next(rva - va + raw for size, va, rawsize, raw in sections if va <= rva < va + max(size, rawsize))

    rva, out = struct.unpack_from('<I', b, o + 112 + 8)[0], []
    p = at(rva) if rva else None
    while p is not None:
        name = struct.unpack_from('<I', b, p + 12)[0]
        if not name:
            break
        q = at(name)
        out.append(b[q : b.index(b'\0', q)].decode('latin1').lower())
        p += 20
    return out


def programs(folder):
    for d, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(('.exe', '.dll', '.pyd')) and not f.endswith('_test.exe'):  # COLMAP's own tests
                yield os.path.join(d, f)


def main():
    spare, program, tools, *venvs = sys.argv[1:]
    bad, copied, unknown = [], set(), {}

    def windows(name, user):
        """A DLL of Windows itself: there, or copied with what it needs in turn."""
        dst = os.path.join(SYSTEM, name)
        if name.startswith(('api-ms-', 'ext-ms-')) or os.path.exists(dst):
            return
        src = os.path.join(spare, name)
        if not os.path.exists(src):
            unknown.setdefault(name, user)
            return
        shutil.copyfile(src, dst)
        copied.add(name)
        for x in imports(src):
            windows(x, name)

    checked = 0
    for root in (program, tools, *venvs):
        files = list(programs(root))
        assert files, f'nothing in {root}'
        have = {os.path.basename(p).lower() for p in files}
        if root in venvs:  # python.exe is there only to start the one it was made from
            have |= {f.lower() for f in os.listdir(sys.base_prefix)}
        for p in files:
            checked += 1
            for name in imports(p):
                if RUNTIME.fullmatch(name):
                    if not (name in have if root in venvs else os.path.exists(os.path.join(os.path.dirname(p), name))):
                        bad.append(f'{p} needs {name}')
                elif name not in have:
                    windows(name, p)
    print(f'{checked} programs; DLLs a Windows with a desktop has, copied: {" ".join(sorted(copied)) or "none"}')
    for name, user in sorted(unknown.items()):
        print(f'note: {name} not found, for {user}')
    if bad:
        print('\n'.join(bad[:40]))
        sys.exit(f"error: FAILED: {len(bad)} programs would not start on a Windows without Microsoft's Visual C++ runtime")


main()
