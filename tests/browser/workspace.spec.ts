import { test, expect } from '@playwright/test';
import { writeFile, mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { existsSync } from 'node:fs';
import { PDFDocument } from 'pdf-lib';
import { renderPdfPage } from '../../scripts/render-pdf.mjs';

test('image profile, graph notebook, playback, precise regeneration, and editable exports', async ({ page }) => {
  const failures: string[] = [];
  page.on('pageerror', error => failures.push(error.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.hostname !== '127.0.0.1' && url.hostname !== 'localhost') { failures.push(`External request: ${url.href}`); return route.abort(); }
    return route.continue();
  });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'A page in your own hand' })).toBeVisible();
  await page.getByRole('button', { name: 'Create handwriting profile', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Create a handwriting profile' });
  await dialog.getByLabel('Profile name').fill(`Browser pen ${Date.now()}`);
  await dialog.getByRole('button', { name: 'Create profile', exact: true }).click();
  await page.getByRole('button', { name: 'Add images', exact: true }).click();
  await page.getByLabel('Reference image', { exact: true }).setInputFiles(resolve('tests/fixtures/sample.png'));
  await expect(page.getByRole('img', { name: 'Drag to crop your handwriting' })).toBeVisible();
  await page.getByRole('button', { name: 'Save reference', exact: true }).click();
  await expect(page.getByText('1 reference.', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Compose', exact: true }).click();
  await page.getByLabel('What should the pen write?').fill('/plot sin(x)');
  await page.getByRole('button', { name: 'Compose page', exact: true }).click();
  await expect(page.getByLabel('Function of x')).toHaveValue('sin(x)');
  await page.getByLabel('Add content').selectOption('diagram');
  const title = `Graph and arrow ${Date.now()}`;
  await page.getByLabel('Notebook title').fill(title);
  await page.getByRole('button', { name: 'Write in my handwriting', exact: true }).click();
  await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
  await expect(page.getByText('Saved revision 1', { exact: true })).toBeVisible();
  await expect(page.locator('.paper path')).not.toHaveCount(0);
  await page.getByRole('button', { name: 'Play handwriting playback' }).click();
  await expect(page.getByRole('button', { name: 'Pause handwriting playback' })).toBeVisible();
  await page.getByRole('button', { name: 'Pause handwriting playback' }).click();
  await page.getByRole('button', { name: 'Skip', exact: true }).click();

  async function exported(format: string) {
    await page.getByLabel('Export format').selectOption(format);
    const event = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Export', exact: true }).click();
    const download = await event;
    const stream = await download.createReadStream();
    const chunks: Buffer[] = []; for await (const chunk of stream!) chunks.push(chunk);
    return Buffer.concat(chunks);
  }
  const original = JSON.parse((await exported('slate')).toString());
  // Validate with Slate's real schema, using its existing source without modifying it.
  if (existsSync(resolve('../Slate/src/slate/core/storage.ts'))) {
    const { docSchema } = await import('../../../Slate/src/slate/core/storage');
    expect(docSchema.safeParse(original).success).toBe(true);
  }
  expect(original.spec).toBeUndefined(); expect(original.pages[0].strokes[0].rendering).toBe('direct');
  await page.getByLabel('Select block').selectOption({ index: 1 });
  await page.getByRole('button', { name: 'Regenerate selected block', exact: true }).click();
  await expect(page.getByText('Saved revision 2', { exact: true })).toBeVisible();
  const regenerated = JSON.parse((await exported('slate')).toString());
  const originalLast = original.pages[0].strokes.slice(-2);
  expect(regenerated.pages[0].strokes.slice(-2)).toEqual(originalLast);
  expect(regenerated.pages[0].strokes[0].points).not.toEqual(original.pages[0].strokes[0].points);
  const svg = (await exported('svg')).toString(); expect(svg).toContain('<svg'); expect(svg).not.toMatch(/<text|NaN|Infinity/);
  const png = await exported('png'); expect(png.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
  const pdfBytes = await exported('pdf'); const pdf = await PDFDocument.load(pdfBytes); expect(pdf.getPageCount()).toBe(1);
  expect(pdf.getPage(0).getWidth()).toBe(595.5);
  await mkdir('.local/verification', { recursive: true });
  await writeFile('.local/verification/export.pdf', pdfBytes); await writeFile('.local/verification/export.png', png);
  if (existsSync(resolve('../Slate/node_modules/pdfjs-dist/build/pdf.mjs'))) {
    const verification = await page.context().newPage();
    try { await renderPdfPage(verification); } finally { await verification.close(); }
  }
  await writeFile('.local/verification/export.slate-notebook', JSON.stringify(regenerated));
  await page.getByRole('button', { name: 'Saved', exact: true }).click();
  await page.getByRole('button', { name: title, exact: false }).click();
  expect(JSON.parse((await exported('slate')).toString()).pages).toEqual(regenerated.pages);
  await page.screenshot({ path: '.local/verification/desktop.png', fullPage: true });
  expect(failures).toEqual([]);
});

test('mobile controls, digital recording, and honest model readiness', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  await page.goto('/');
  await expect(page.getByRole('button', { name: 'Paper preview', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Create handwriting profile', exact: true }).click();
  await page.getByRole('dialog').getByLabel('Profile name').fill(`Mobile pen ${Date.now()}`);
  await page.getByRole('dialog').getByRole('button', { name: 'Create profile', exact: true }).click();
  await page.getByRole('button', { name: 'Record sample', exact: true }).click();
  const pad = page.getByRole('img', { name: 'Write your handwriting sample here' });
  const bounds = (await pad.boundingBox())!;
  await page.mouse.move(bounds.x + 20, bounds.y + 30); await page.mouse.down();
  for (let i = 1; i <= 30; i++) await page.mouse.move(bounds.x + 20 + i * 6, bounds.y + 40 + Math.sin(i / 4) * 18);
  await page.mouse.up();
  await page.getByLabel('What does it say?', { exact: false }).fill('∫');
  await page.getByLabel('Reference type').selectOption('symbol');
  await page.getByRole('button', { name: 'Save reference', exact: true }).click();
  await expect(page.getByText('Includes recorded motion.', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Compose', exact: true }).click();
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption('lined');
  await page.getByRole('button', { name: 'Paper preview', exact: true }).click();
  await expect(page.getByRole('img', { name: 'Empty notebook paper' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '.local/verification/mobile.png', fullPage: true });
  const health = await (await page.request.get('/api/health')).json();
  await page.getByRole('banner').getByRole('button').click();
  await expect(page.locator('.model-status div').filter({ hasText: 'Handwriting engine' })).toContainText(health.handwriting.ready ? 'Ready' : 'Setup required');
  await expect(page.locator('.model-status div').filter({ hasText: 'Local chat & vision' })).toContainText(health.chat.ready ? 'Ready' : health.chat.connected ? 'Download qwen3-vl:4b' : 'Start Ollama');
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await page.getByRole('button', { name: 'Controls', exact: true }).click();
  await page.getByLabel('What should the pen write?').fill('/math \\int');
  await page.getByRole('button', { name: 'Compose page', exact: true }).click();
  await page.getByRole('button', { name: 'Write in my handwriting', exact: true }).click();
  await page.getByRole('button', { name: 'Paper preview', exact: true }).click();
  await expect(page.getByText('Saved revision 1', { exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Equation, page 1' })).toBeVisible();
});

test('formula geometry, keyboard dialogs, dark theme, and reduced motion', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark', reducedMotion: 'reduce' });
  await page.goto('/');
  await page.getByRole('button', { name: 'Create handwriting profile', exact: true }).click();
  await expect(page.getByRole('dialog').getByLabel('Profile name')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Create handwriting profile', exact: true })).toBeFocused();
  await page.getByLabel('What should the pen write?').fill('/math \\frac{x^2}{\\theta} + \\sqrt{x} + \\int_0^1 x \\, dx');
  await page.getByRole('button', { name: 'Compose page', exact: true }).click();
  await expect(page.locator('.formula-preview .katex')).toBeVisible();
  const submitted = page.waitForRequest(request => request.url().endsWith('/api/jobs') && request.method() === 'POST');
  await page.getByRole('button', { name: 'Write in my handwriting', exact: true }).click();
  const spec = (await submitted).postDataJSON().spec;
  const formula = spec.blocks[0];
  expect(formula.tokens.some((token: { rule: boolean }) => token.rule)).toBe(true);
  expect(formula.tokens.some((token: { text: string }) => token.text === '√')).toBe(true);
  expect(formula.tokens.some((token: { text: string }) => token.text.includes('∫'))).toBe(true);
  for (const token of formula.tokens) {
    expect(token.x).toBeGreaterThanOrEqual(0); expect(token.y).toBeGreaterThanOrEqual(0);
    expect(token.x + token.width).toBeLessThanOrEqual(formula.width + .1);
    expect(token.y + token.height).toBeLessThanOrEqual(formula.height + .1);
  }
  await page.screenshot({ path: '.local/verification/dark.png', fullPage: true });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('flexcil pdf import, batch line slicing, table/tree editors, and colab bundle export', async ({ page }) => {
  const doc = await PDFDocument.create();
  for (let p = 0; p < 2; p++) {
    const pdfPage = doc.addPage([400, 300]);
    for (const y of [220, 160, 100]) {
      pdfPage.drawLine({ start: { x: 40, y }, end: { x: 340, y: y + 6 }, thickness: 3 });
    }
  }
  const pdfPath = resolve('.local/verification/flexcil-sample.pdf');
  await mkdir('.local/verification', { recursive: true });
  await writeFile(pdfPath, await doc.save());

  await page.goto('/');
  await page.getByRole('button', { name: 'Create handwriting profile', exact: true }).click();
  await page.getByRole('dialog').getByLabel('Profile name').fill(`PDF pen ${Date.now()}`);
  await page.getByRole('dialog').getByRole('button', { name: 'Create profile', exact: true }).click();
  await page.getByRole('button', { name: 'Add images', exact: true }).click();
  await page.getByLabel('Reference image', { exact: true }).setInputFiles(pdfPath);
  const refDialog = page.getByRole('dialog');
  await expect(refDialog.getByText('Page 1 of 2', { exact: true })).toBeVisible();
  await refDialog.getByRole('button', { name: 'Next page', exact: true }).click();
  await expect(refDialog.getByText('Page 2 of 2', { exact: true })).toBeVisible();
  await expect(refDialog.getByRole('img', { name: 'Drag to crop your handwriting' })).toBeVisible();
  await refDialog.getByRole('button', { name: 'Save reference', exact: true }).click();
  await expect(page.getByText('3 references.', { exact: false })).toBeVisible();

  await page.getByText('Profile & layout options', { exact: true }).click();
  const bundleEvent = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export Colab dataset', exact: true }).click();
  const bundleDownload = await bundleEvent;
  expect(bundleDownload.suggestedFilename()).toContain('-colab-bundle.zip');

  await page.getByRole('button', { name: 'Compose', exact: true }).click();
  await page.getByRole('button', { name: 'Edit directly', exact: true }).click();
  await page.getByLabel('Add content').selectOption('table');
  await page.getByLabel('Add content').selectOption('tree');
  await expect(page.getByRole('img', { name: 'Tree preview: Main Idea' })).toBeVisible();
  await expect(page.getByLabel('Borders')).toHaveValue('open');
  await expect(page.getByLabel('Orientation')).toHaveValue('top-down');
});
