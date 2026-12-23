# 0005 · Share serving metrics between consumers

**Status** Accepted

## Context

IL-009 exposes aggregate serving measurements to Prometheus and gives IL-014 a
typed source for browser snapshots. The API event loop observes the response
lifecycle. The scheduler observes the queue and backend-reported token counts.

## Decision

Use a recorder per server instance and hold a short lock while updating or taking
a snapshot. Store count and sum plus fixed buckets for request and queue wait
durations. Render the Prometheus response from one copied view. Queue depth is
updated under the scheduler condition so concurrent removals and insertions
cannot publish stale depth. Backend tokens count when the scheduler observes
them, even if the response later fails or the client disconnects.

## Alternatives

An independent registry for each consumer would duplicate lifecycle accounting
and could make the two views disagree. Retaining observations for exact
percentiles would require a separate eviction policy and more memory.

## Consequences

Metrics occupy bounded memory and reset when the recorder is recreated. Clients
can estimate a percentile from bucket deltas over a chosen sample window. The
typed snapshot includes UTC timestamps and a recorder identity so consumers can
recognize new instances and compare samples. IL-014 owns the JSON route and wire
serialization.
