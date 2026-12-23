# 0007 · Use interval measurements and local imports in the browser lab

**Status** Accepted

## Context

The lab answers two questions. Live metrics describe the activity of one local
server. A benchmark export describes a fixed workload and its client-observed
results. The two sources use different measurement windows and count request
outcomes differently.

## Decision

Serve the built frontend and the versioned live feed from the existing API
origin. The feed copies cumulative duration counts and sums from the recorder.
The browser calculates mean latency and generated-token throughput between
consecutive samples and labels the interval. It clears history across recorder
resets and leaves a gap across interrupted polling. Benchmark files are opened
in memory by the browser, with an explicit reference and candidate.

## Alternatives

Lifetime latency aggregates include work that may predate the current
experiment by hours. Percentile estimates from histogram buckets would expose
more latency detail with coarser precision and extra chart controls. A
server-side benchmark import would require another endpoint and a policy for
retaining or discarding uploaded results.

## Consequences

The same recorder supports both Prometheus and the lab. The optional build
keeps Node.js out of the serving runtime. Short live intervals can show no
latency value, and run comparisons remain usable when the feed is unavailable.
