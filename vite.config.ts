import { defineConfig } from 'vite';
export default defineConfig({
  esbuild: { jsx: 'automatic' },
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8765' } },
  build: { target: 'es2022' },
});
