import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: 'tests/browser', timeout: 45000, fullyParallel: false, workers: 1,
  reporter: [['list']], use: { baseURL: 'http://127.0.0.1:8765', headless: true, trace: 'retain-on-failure' },
  webServer: { command: 'python -m backend.server --port 8765', url: 'http://127.0.0.1:8765', reuseExistingServer: true,
    env: { NATURAL_HANDWRITING_DATA: '.local/browser-data' }, timeout: 15000 },
});
