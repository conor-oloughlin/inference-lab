import assert from "node:assert/strict";
import { test } from "node:test";
import { acceptSnapshot, initialLiveState, parseSnapshot, pollSettings } from "./metrics";

function sample(seconds: number, changes = {}) {
  return parseSnapshot({
    schema_version: 1,
    instance_id: "fixture",
    started_at: "2026-01-01T00:00:00Z",
    collected_at: new Date(Date.UTC(2026, 0, 1, 0, 0, seconds)).toISOString(),
    queue_depth: 0,
    generated_tokens_total: 0,
    request_outcomes: { success: 0, timeout: 0 },
    request_duration_seconds: { count: 0, sum_seconds: 0 },
    ...changes,
  });
}

test("uses elapsed server time and keeps idle zero distinct from unavailable measurements", () => {
  const first = acceptSnapshot(initialLiveState, sample(1), 0);
  assert.equal(first.points[0].queueDepth, 0);
  assert.equal(first.points[0].tokensPerSecond, null);

  const loaded = acceptSnapshot(first, sample(5, {
    generated_tokens_total: 12,
    request_outcomes: { success: 2, timeout: 1 },
    request_duration_seconds: { count: 3, sum_seconds: 0.6 },
  }), 1000);
  assert.equal(loaded.points[1].tokensPerSecond, 3);
  assert.equal(loaded.points[1].intervalSeconds, 4);
  assert.equal(loaded.points[1].meanLatencyMs, 200);
  assert.equal(loaded.snapshot?.outcomes.success, 2);

  const idle = acceptSnapshot(loaded, { ...loaded.snapshot!, collectedAt: sample(7).collectedAt }, 2000);
  assert.equal(idle.points[2].tokensPerSecond, 0);
  assert.equal(idle.points[2].meanLatencyMs, null);
});

test("keeps a stale sample, then inserts a gap on recovery", () => {
  const first = acceptSnapshot(initialLiveState, sample(1), 0);
  assert.equal(acceptSnapshot(first, sample(1), 2000), first);
  const stale = acceptSnapshot(first, sample(1), pollSettings.staleAfterMs);
  assert.equal(stale.status, "stale");
  assert.equal(stale.points.length, 1);

  const recovered = acceptSnapshot(stale, sample(9, { queue_depth: 3, generated_tokens_total: 7 }), 8000);
  assert.equal(recovered.status, "live");
  assert.equal(recovered.points[1].queueDepth, null);
  assert.equal(recovered.points[2].queueDepth, 3);
  assert.equal(recovered.points[2].tokensPerSecond, null);
  assert.equal(acceptSnapshot(recovered, sample(11, { generated_tokens_total: 9 }), 10000).points[3].tokensPerSecond, 1);
});

test("drops history on recorder restarts and independent counter resets", () => {
  const first = acceptSnapshot(initialLiveState, sample(5, {
    generated_tokens_total: 10,
    request_outcomes: { success: 2, timeout: 0 },
  }), 0);
  const restart = acceptSnapshot(first, sample(3, { instance_id: "new recorder" }), 2000);
  assert.equal(restart.points.length, 1);
  assert.equal(restart.points[0].tokensPerSecond, null);
  const reset = acceptSnapshot(first, sample(7, { generated_tokens_total: 12 }), 2000);
  assert.equal(reset.points.length, 1);
  assert.equal(reset.points[0].tokensPerSecond, null);
});

test("bounds the retained samples and accepts an explicitly unavailable duration", () => {
  let state = initialLiveState;
  for (let second = 0; second < 2 * pollSettings.retainedPoints + 10; second += 2) {
    state = acceptSnapshot(state, sample(second, { request_duration_seconds: null }), second * 1000);
  }
  assert.equal(state.points.length, pollSettings.retainedPoints);
  assert.equal(state.points.at(-1)?.meanLatencyMs, null);
});

test("rejects unusable timestamps, counters, and unknown versions", () => {
  assert.throws(() => sample(1, { collected_at: "yesterday" }), /collected_at/);
  assert.throws(() => sample(1, { generated_tokens_total: -4 }), /generated_tokens_total/);
  assert.throws(() => sample(1, { schema_version: 2 }), /version 2 is unsupported/);
});

test("reads live slot and cache usage, rejecting over-capacity readings", () => {
  const engine = {
    scheduler: "fixed", max_batch_size: 4, batch_window_ms: 2, prefill_chunk_tokens: 0,
    kv_allocated_bytes: 188743680, active_sequences: 3, kv_used_tokens: 2048, kv_capacity_tokens: 8192,
  };
  assert.equal(sample(1, { engine }).engine?.active, 3);
  assert.equal(sample(1, { engine }).engine?.used, 2048);
  engine.active_sequences = 5;
  assert.throws(() => sample(1, { engine }), /exceeds capacity/);
});
