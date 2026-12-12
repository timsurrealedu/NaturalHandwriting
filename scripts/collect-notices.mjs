import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
const packages = ['react', 'react-dom', 'scheduler', 'katex', 'pdf-lib', '@pdf-lib/standard-fonts', '@pdf-lib/upng', 'pako', '@fontsource-variable/dm-sans', '@fontsource/source-serif-4'];
const output = ['Third-party software and font notices for the bundled browser app.\nThe original handwriting model license is also included at third_party/luhman/LICENSE.'];
for (const name of packages) {
  const directory = join('node_modules', name);
  const info = JSON.parse(await readFile(join(directory, 'package.json'), 'utf8'));
  output.push(`\n${name} ${info.version}\nLicense: ${info.license || 'See notice below'}`);
  const files = (await readdir(directory)).filter(file => /^(LICENSE|COPYING|OFL|NOTICE)([.-]|$)/i.test(file));
  if (!files.length) throw new Error(`Check the distribution license for ${name}.`);
  for (const file of files) output.push(await readFile(join(directory, file), 'utf8'));
}
await writeFile('THIRD_PARTY_NOTICES.txt', output.join('\n\n') + '\n');
console.log('Collected browser and font distribution notices.');
