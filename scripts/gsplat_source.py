"""Fetch gsplat's source into a folder, ready to compile on Windows: python gsplat_source.py DIR

Its build script asks for C++17, which PyTorch's headers no longer accept (2.14 needs C++20). On Linux
gsplat compiles itself at first use with PyTorch's own flags, so only Windows needs this.
"""

import hashlib
import io
import os
import sys
import tarfile
import urllib.request

VERSION = '1.5.3'
URL = f'https://files.pythonhosted.org/packages/6d/94/a0963873708223385ac926112dc3e40ab08297784ac53d95309b4cb5a801/gsplat-{VERSION}.tar.gz'
SHA256 = '343f080c470e891ba3c697c03bdf0952cb982d1d535fdc24adb23c2cb4fba906'

dst = sys.argv[1]
data = urllib.request.urlopen(URL, timeout=120).read()
if hashlib.sha256(data).hexdigest() != SHA256:
    raise SystemExit('the gsplat download is damaged (checksum); try again')
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    t.extractall(dst, filter='data')
src = os.path.join(dst, f'gsplat-{VERSION}')
p = os.path.join(src, 'setup.py')
with open(p, encoding='utf-8') as f:
    s = f.read()
if s.count('-std=c++17') != 1:
    raise SystemExit('gsplat setup.py is not as expected')
with open(p, 'w', encoding='utf-8') as f:
    f.write(s.replace('-std=c++17', '-std=c++20'))
print(src)
