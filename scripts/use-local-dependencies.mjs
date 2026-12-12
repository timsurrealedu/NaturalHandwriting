// Reuse installed packages during restricted, offline development. No sibling files are changed.
import { readFile, cp, mkdir, realpath } from 'node:fs/promises';
import { resolve, join, dirname } from 'node:path';
import { createRequire } from 'node:module';
const source = resolve(process.argv[2] || '../Slate/node_modules');
const target = resolve('node_modules');
await mkdir(target, { recursive: true });
const manifest = JSON.parse(await readFile('package.json', 'utf8'));
const seen = new Set();
async function copy(name, required = true, from = source, parent = target) {
  const destination = join(parent, name);
  if (seen.has(destination)) return;
  seen.add(destination);
  let info, directory = join(source, name);
  try {
    try { directory = resolve(createRequire(join(from, 'package.json')).resolve(name + '/package.json'), '..'); }
    catch {
      try {
        directory = dirname(createRequire(join(from, 'package.json')).resolve(name));
        while (JSON.parse(await readFile(join(directory, 'package.json'), 'utf8').catch(() => '{}')).name !== name) {
          if (dirname(directory) === directory) throw new Error('Package root not found');
          directory = dirname(directory);
        }
      } catch { directory = join(source, name); }
    }
    directory = await realpath(directory);
    info = JSON.parse(await readFile(join(directory, 'package.json'), 'utf8'));
  }
  catch (error) { if (required) throw new Error(`Local dependency missing: ${name}`, { cause: error }); return; }
  await cp(directory, destination, { recursive: true, dereference: true, force: false, errorOnExist: false });
  for (const dep of Object.keys({ ...info.dependencies, ...info.optionalDependencies })) {
    let entry;
    try { entry = await realpath(createRequire(join(directory, 'package.json')).resolve(dep + '/package.json')); }
    catch {
      try {
        let root = dirname(await realpath(createRequire(join(directory, 'package.json')).resolve(dep)));
        while (JSON.parse(await readFile(join(root, 'package.json'), 'utf8').catch(() => '{}')).name !== dep) root = dirname(root);
        entry = join(root, 'package.json');
      } catch { await copy(dep, false, directory); continue; }
    }
    const actual = JSON.parse(await readFile(entry, 'utf8'));
    const installed = JSON.parse(await readFile(join(target, dep, 'package.json'), 'utf8').catch(() => '{}'));
    await copy(dep, false, directory, installed.version && installed.version !== actual.version ? join(destination, 'node_modules') : target);
  }
}
for (const name of Object.keys({ ...manifest.dependencies, ...manifest.devDependencies })) await copy(name);
await mkdir(join(target, '.bin'), { recursive: true });
console.log(`Checked ${seen.size} local dependency trees in this workspace.`);
