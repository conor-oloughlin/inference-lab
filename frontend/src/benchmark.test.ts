import assert from "node:assert/strict";
import { test } from "node:test";
import referenceFixture from "../../tests/fixtures/benchmark/run-concurrency-1.json";
import candidateFixture from "../../tests/fixtures/benchmark/run-concurrency-4.json";
import baselineOne from "../../benchmarks/baselines/m2-max-smollm2-135m/concurrency-1.json";
import baselineFour from "../../benchmarks/baselines/m2-max-smollm2-135m/concurrency-4.json";
import { parseBenchmark, percentChange } from "./benchmark";

test("reads CLI fixture exports and preserves units, zero counts, and unavailable values", () => {
  const reference = parseBenchmark(JSON.stringify(referenceFixture));
  const candidate = parseBenchmark(JSON.stringify(candidateFixture));
  assert.equal(reference.server.device, "cpu");
  assert.equal(candidate.server.precision, null);
  assert.equal(reference.workload.digest, candidate.workload.digest);
  assert.equal(reference.measurement.latency.p95, 1000);
  assert.equal(candidate.measurement.tokensPerSecond, null);
  assert.deepEqual(candidate.measurement.outcomes, { success: 2, rejected: 12, timeout: 1, failed: 1 });
  assert.equal(reference.measurement.outcomes.rejected, 0);
  assert.equal(percentChange(reference.measurement.requestsPerSecond, candidate.measurement.requestsPerSecond), -50);
});

test("reads both original M2 Max recordings", () => {
  const runs = [baselineOne, baselineFour].map(value => parseBenchmark(JSON.stringify(value)));
  assert.deepEqual(runs.map(run => run.concurrency), [1, 4]);
  assert.ok(runs.every(run => run.server.device === "mps" && run.server.precision === "float16"));
  assert.equal(runs[0].workload.digest, runs[1].workload.digest);
});

test("explains malformed JSON, an unsupported version, and an invalid measurement", () => {
  assert.throws(() => parseBenchmark("{"), /invalid JSON/);
  assert.throws(() => parseBenchmark(JSON.stringify({ ...referenceFixture, schema_version: 2 })), /version 2 is unsupported/);
  const broken = structuredClone(referenceFixture);
  broken.measurement.latency_ms.p95 = -100;
  assert.throws(() => parseBenchmark(JSON.stringify(broken)), /measurement.latency_ms.p95/);
});

test("skip a change for unavailable values or zero references", () => {
  assert.equal(percentChange(0, 4), null);
  assert.equal(percentChange(null, 4), null);
  assert.equal(percentChange(3, null), null);
  assert.equal(percentChange(3, 0), -100);
});

test("rejects contradictory outcome totals, timing ranks, rates and sample counts", () => {
  for (const change of [
    { usage_samples: 20 },
    { latency_ms: { ...referenceFixture.measurement.latency_ms, p50: 1010 } },
    { time_to_first_content_ms: { ...referenceFixture.measurement.time_to_first_content_ms, samples: 200 } },
    { outcomes: { ...referenceFixture.measurement.outcomes, failed: 1 } },
    { request_throughput_rps: 10 },
    { output_throughput_tokens_per_second: 100 },
  ]) {
    const measurement = { ...referenceFixture.measurement, ...change };
    assert.throws(() => parseBenchmark(JSON.stringify({ ...referenceFixture, measurement })));
  }
});

test("imports opt-in scheduler data and preserves legacy absence", () => {
  const engine = {
    scheduler: "continuous", max_batch_size: 4, batch_window_ms: 0, prefill_chunk_tokens: 128,
    kv_allocated_bytes: 188743680, mean_kv_utilization: 0.25, mean_batch_size: 2.5,
    mean_first_token_ms: 21, mean_inter_token_ms: 10, mean_queue_wait_ms: 1,
    prefill_tokens_per_second: 55, decode_tokens_per_second: 86,
  };
  const read = () => parseBenchmark(JSON.stringify({
    ...referenceFixture, measurement: { ...referenceFixture.measurement, engine },
  }));
  assert.equal(read().measurement.engine?.cachePercent, 25);
  assert.equal(read().measurement.engine?.batchSize, 2.5);
  assert.equal(parseBenchmark(JSON.stringify(referenceFixture)).measurement.engine, null);
  engine.mean_batch_size = 5;
  assert.throws(read, /exceeds capacity/);
});
