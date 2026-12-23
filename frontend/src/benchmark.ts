import { count, nonnegative, record, text, timestamp, versionOne } from "./validation";

export const outcomeLabels = {
  success: "Successful",
  rejected: "Rejected",
  timeout: "Timed out",
  failed: "Failed",
} as const;

const missingText = (value: unknown, field: string) => value === null ? null : text(value, field);
const missingNumber = (value: unknown, field: string) => value === null ? null : nonnegative(value, field);

function setting(value: unknown, field: string): boolean {
  if (typeof value !== "boolean") throw new Error(`${field} must be true or false.`);
  return value;
}

function positiveCount(value: unknown, field: string) {
  const result = count(value, field);
  if (result === 0) throw new Error(`${field} must be greater than zero.`);
  return result;
}

function versions(value: unknown, field: string) {
  if (value === null) return null;
  return Object.fromEntries(Object.entries(record(value, field))
    .map(([key, version]) => [key, missingText(version, `${field}.${key}`)]));
}

function phase(value: Record<string, unknown>, field: string) {
  const outcomes = record(value.outcomes, `${field}.outcomes`);
  const startedAt = timestamp(value.started_at, `${field}.started_at`);
  const endedAt = timestamp(value.ended_at, `${field}.ended_at`);
  if (endedAt < startedAt) throw new Error(`${field}.ended_at must follow started_at.`);
  return {
    startedAt,
    endedAt,
    durationSeconds: nonnegative(value.duration_seconds, `${field}.duration_seconds`),
    outcomes: {
      success: count(outcomes.success, `${field}.outcomes.success`),
      rejected: count(outcomes.rejected, `${field}.outcomes.rejected`),
      timeout: count(outcomes.timeout, `${field}.outcomes.timeout`),
      failed: count(outcomes.failed, `${field}.outcomes.failed`),
    },
  };
}

function timings(value: unknown, field: string) {
  const timing = record(value, field);
  const samples = count(timing.samples, `${field}.samples`);
  const p50 = missingNumber(timing.p50, `${field}.p50`);
  const p95 = missingNumber(timing.p95, `${field}.p95`);
  const p99 = missingNumber(timing.p99, `${field}.p99`);
  if (samples === 0 ? [p50, p95, p99].some(value => value !== null) : [p50, p95, p99].some(value => value === null)) {
    throw new Error(`${field} percentiles must agree with the sample count.`);
  }
  return { samples, p50, p95, p99 };
}

export function parseBenchmark(source: string) {
  let value: unknown;
  try {
    value = JSON.parse(source);
  } catch {
    throw new Error("This file contains invalid JSON.");
  }
  const report = record(value, "Benchmark export");
  versionOne(report.schema_version, "Benchmark export");
  const model = record(report.model, "model");
  const server = record(report.server, "server");
  const client = record(report.client, "client");
  const workload = record(report.workload, "workload");
  const generation = record(report.generation, "generation");
  const streamOptions = record(generation.stream_options, "generation.stream_options");
  const measurement = record(report.measurement, "measurement");
  const digest = text(workload.sha256, "workload.sha256").toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(digest)) throw new Error("workload.sha256 must contain 64 hexadecimal characters.");
  const timeoutSeconds = nonnegative(report.timeout_seconds, "timeout_seconds");
  if (timeoutSeconds === 0) throw new Error("timeout_seconds must be greater than zero.");
  return {
    model: {
      alias: text(model.alias, "model.alias"),
      checkpoint: missingText(model.checkpoint_id, "model.checkpoint_id"),
      revision: missingText(model.revision, "model.revision"),
    },
    server: {
      hardware: missingText(server.hardware, "server.hardware"),
      backend: missingText(server.backend, "server.backend"),
      device: missingText(server.device, "server.device"),
      precision: missingText(server.precision, "server.precision"),
      versions: versions(server.software_versions, "server.software_versions"),
    },
    clientVersions: versions(client.software_versions, "client.software_versions"),
    workload: {
      name: text(workload.name, "workload.name"),
      digest,
      promptCount: positiveCount(workload.prompt_count, "workload.prompt_count"),
    },
    concurrency: positiveCount(report.concurrency, "concurrency"),
    timeoutSeconds,
    generation: {
      maxTokens: positiveCount(generation.max_tokens, "generation.max_tokens"),
      stream: setting(generation.stream, "generation.stream"),
      includeUsage: setting(streamOptions.include_usage, "generation.stream_options.include_usage"),
    },
    warmup: phase(record(report.warmup, "warmup"), "warmup"),
    measurement: {
      ...phase(measurement, "measurement"),
      requestsPerSecond: missingNumber(measurement.request_throughput_rps, "measurement.request_throughput_rps"),
      tokensPerSecond: missingNumber(measurement.output_throughput_tokens_per_second, "measurement.output_throughput_tokens_per_second"),
      usageSamples: count(measurement.usage_samples, "measurement.usage_samples"),
      latency: timings(measurement.latency_ms, "measurement.latency_ms"),
      firstContent: timings(measurement.time_to_first_content_ms, "measurement.time_to_first_content_ms"),
    },
  };
}

export type Benchmark = ReturnType<typeof parseBenchmark>;

export function percentChange(reference: number | null, candidate: number | null) {
  if (reference === null || candidate === null || reference === 0) return null;
  const change = (candidate - reference) / reference * 100;
  return Number.isFinite(change) ? change : null;
}
