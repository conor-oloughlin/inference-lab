import { count, nonnegative, record, text } from "./validation";

function settings(data: Record<string, unknown>) {
  const scheduler = text(data.scheduler, "engine.scheduler");
  const slots = count(data.max_batch_size, "engine.max_batch_size");
  if (!["serial", "fixed", "continuous"].includes(scheduler) || !slots || (scheduler === "serial" && slots !== 1)) {
    throw new Error("Invalid scheduler or slot count.");
  }
  return {
    scheduler,
    slots,
    chunk: count(data.prefill_chunk_tokens, "engine.prefill_chunk_tokens"),
    windowMs: nonnegative(data.batch_window_ms, "engine.batch_window_ms"),
    cacheBytes: count(data.kv_allocated_bytes, "engine.kv_allocated_bytes"),
  };
}

export function liveEngine(value: unknown) {
  if (value === undefined) return null;
  const data = record(value, "engine");
  const policy = settings(data);
  const active = count(data.active_sequences, "engine.active_sequences");
  const used = count(data.kv_used_tokens, "engine.kv_used_tokens");
  const capacity = count(data.kv_capacity_tokens, "engine.kv_capacity_tokens");
  if (active > policy.slots || used > capacity) throw new Error("Engine utilization exceeds capacity.");
  return { ...policy, active, used, capacity };
}

export function benchmarkEngine(value: unknown) {
  if (value === undefined) return null;
  const data = record(value, "measurement.engine");
  const policy = settings(data);
  const metric = (key: string) => data[key] === null ? null : nonnegative(data[key], `measurement.engine.${key}`);
  const utilization = metric("mean_kv_utilization");
  const batchSize = metric("mean_batch_size");
  if ((utilization !== null && utilization > 1) ||
      (batchSize !== null && (batchSize < 1 || batchSize > policy.slots))) {
    throw new Error("Mean engine utilization exceeds capacity.");
  }
  return {
    ...policy,
    batchSize,
    cachePercent: utilization === null ? null : utilization * 100,
    firstToken: metric("mean_first_token_ms"),
    interToken: metric("mean_inter_token_ms"),
    queueWait: metric("mean_queue_wait_ms"),
    prefillRate: metric("prefill_tokens_per_second"),
    decodeRate: metric("decode_tokens_per_second"),
  };
}
