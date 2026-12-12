import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
const python = process.platform === 'win32' ? (existsSync('.venv/Scripts/python.exe') ? '.venv/Scripts/python.exe' : 'python') : (existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3');
execFileSync(python, ['scripts/package.py'], { stdio: 'inherit' });
