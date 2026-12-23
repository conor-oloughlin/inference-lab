# IL-014 · Browser performance lab

[Story](../stories.md#il-014-inspect-performance-and-compare-runs-in-a-browser) · [Serving metrics decision](../decisions/0005-shared-serving-metrics.md) · [Benchmark export decision](../decisions/0006-benchmark-export.md)

Work on `feature/il-014-browser-lab`. GitHub main at `96064be` includes IL-009 metrics, IL-010 benchmark exports, and the IL-011 M2 Max baseline. The browser feature owns the versioned JSON representation and uses the existing API factory to serve the lab.

## User workflow

- Open `/lab` on the local inference server. See the status and last update beside current queue depth, generated tokens per second, and recent mean request latency. Use adjacent trend charts and exact outcome counts to tell whether the server is idle, keeping up, or accumulating work.
- Jump to **Compare runs** and choose a reference JSON file and a candidate JSON file. Show their filenames and let either file be replaced independently. Keep the previous comparison visible when a replacement fails, with a specific recovery message next to the affected picker.
- Read throughput, latency, and outcome counts side by side. Show settings that changed and flag missing metadata. Flag differing workload digests even if the workload names match. Express percentage changes relative to the reference only when both values exist and the reference is nonzero. Keep the file picker usable when live metrics are disconnected.
- Use plain language for waiting, stale, disconnected, and idle states. Give tables meaningful headers, keep file controls usable by keyboard, and let the page reflow on narrow screens.

## Implementation sequence

1. Add a same-origin `GET /api/lab/metrics` route over the IL-009 recorder. Send a version, instance ID, timestamps, queue depth, cumulative counters, and cumulative request-duration count and sum in seconds. Use count and sum deltas to show the mean latency across the latest sample interval. Serve the Vite build at `/lab` and expose build instructions there when assets are absent.
2. Add a typed frontend client and a bounded polling series. Calculate rates from server sample times and reset the series on a recorder restart, changed counter shape, or counter decrease. Break the series across polling interruptions. Show the last successful update and resume automatically when the feed recovers.
3. Parse schema-v1 exports in the browser with the IL-010 fixtures. Use the measured phase for results, retain the run configuration and measurement window, and surface unavailable values and useful differences. Keep imports in memory for the current page.
4. Document building and opening the lab and comparing the two recorded M2 Max runs. Record the verified commands and integration handoff for IL-013.

## Acceptance checks

- Exercise the snapshot route against the existing metrics recorder and compare its values to the Prometheus scrape. Verify a server with no frontend build still serves its existing API.
- Test polling math, fresh and missing values, repeated samples, counter resets, import validation, and comparison deltas with deterministic fixtures.
- Open the built page through FastAPI in a real browser. Exercise polling and recovery, compare both fixture exports and both baseline exports, and verify that imports generate no upload. Check the layout at desktop and narrow viewport sizes.
