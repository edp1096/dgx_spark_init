import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  server: { proxy: { '/api': 'http://127.0.0.1:8585' } },
  // Public assets include the placeholder required by go:embed on a fresh checkout.
  // Clean prior bundles so obsolete workers and model names cannot ship in the binary.
  build: { outDir: 'dist', emptyOutDir: true },
});
