# IL-014 · Browser performance lab

[Story](../stories.md#il-014-inspect-performance-and-compare-runs-in-a-browser) ·
[Implementation plan](../plans/il-014-browser-lab.md) ·
[Quickstart](../../docs/getting-started.md#open-the-performance-lab)

Implementation is on `feature/il-014-browser-lab` from `96064be`. Build with
`npm --prefix frontend ci` and `npm --prefix frontend run build`. Start the
server from the same checkout and open `/lab`. FastAPI serves the build and
`GET /api/lab/metrics` from one origin. The JSON feed is schema v1 and reuses
the Prometheus recorder. Live mean latency and output throughput cover the
latest uninterrupted sample interval.

The reference and candidate pickers accept schema-v1 benchmark exports. They
read the files in browser memory. The results table uses the measurement
window, and the settings table shows differences and unavailable values. A
failed replacement preserves the last valid file.

## Verification

- `PYTHONPATH=src python -m unittest discover -s tests` passed 124 tests,
  including the snapshot and Prometheus comparison and the headless route.
- `npm --prefix frontend test` passed 9 tests. A clean lockfile install and
  the type-checked Vite build passed on Node.js 24.
- The 2 Playwright smoke checks passed with installed Chrome and the
  deterministic FastAPI server. They exercised live updates, stale data,
  disconnection and recovery, local fixture imports, and the original
  M2 Max exports at desktop and phone widths.

## IL-013 pickup

Follow the quickstart with a real profile on the M2 Max and open the original
concurrency 1 and 4 exports. The browser smoke uses existing baseline files and
a fake serving backend. The end-to-end real-hardware release check belongs to
IL-013. Keep the progress row open until the IL-014 changes merge.
