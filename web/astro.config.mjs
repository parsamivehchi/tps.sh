import { defineConfig } from 'astro/config';

// One build, three addresses: tps.sh/, tps.sh/tps/ and mivehchi.app/tps (which forwards only /tps
// and /tps/*). So every file the page loads is asked for under /tps/, and the upload holds it twice.
export default defineConfig({
  site: 'https://mivehchi.app',
  base: '/tps',
  build: { inlineStylesheets: 'always' },
  compressHTML: true,
  devToolbar: { enabled: false },
  server: { allowedHosts: ['.localhost'] },
});
