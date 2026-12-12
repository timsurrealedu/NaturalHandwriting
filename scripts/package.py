"""Build a dated, data-free release and a checksummed ZIP using the standard library."""
import hashlib
import json
import shutil
import zipfile
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
version=json.loads((ROOT/'package.json').read_text())['version']
name=f'{date.today().isoformat()}-natural-handwriting-{version}'
directory=ROOT/'releases'/name
if directory.exists():
    raise SystemExit(f'Release already exists: {directory}. Keep dated releases immutable; choose another version to package again.')
if not (ROOT/'dist'/'index.html').is_file():raise SystemExit('Run npm run build first.')
directory.mkdir(parents=True)
entries=('dist','backend','scripts','third_party','src','public','tests','.gitignore','.gitattributes','index.html','package.json','tsconfig.json','vite.config.ts',
         'vitest.config.ts','playwright.config.ts','requirements.txt','requirements-verification.txt','README.md','PROJECT.md','AGENTS.md','VERIFICATION.md',
         'THIRD_PARTY_NOTICES.txt')
for entry in entries:
    source=ROOT/entry;target=directory/entry
    if source.is_dir():shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    elif source.is_file():shutil.copy2(source,target)
(directory/'START_HERE.txt').write_text('NaturalHandwriting\n\nWindows: run scripts\\launch.ps1\nLinux: run bash scripts/launch.sh\nOpen http://127.0.0.1:8765\n\nFor the neural pen and local chat, install uv and Ollama, then run scripts/setup.ps1 or bash scripts/setup.sh.\nSee README.md for setup and verification status.\n',encoding='utf-8')
checksums=[]
for file in sorted(directory.rglob('*')):
    if file.is_file():checksums.append(f'{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.relative_to(directory).as_posix()}')
(directory/'SHA256SUMS.txt').write_text('\n'.join(checksums)+'\n')
archive=directory.parent/(directory.name+'.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as output:
    for file in sorted(directory.rglob('*')):
        if file.is_file():output.write(file,f'{name}/{file.relative_to(directory).as_posix()}')
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n')
print(f'Release: {directory}\nZIP: {archive}\nSHA256: {digest}')
