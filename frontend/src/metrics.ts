import { liveEngine } from "./engine";
import { count, nonnegative, record, text, timestamp, versionOne } from "./validation";

export const pollSettings = {
  intervalMs: 2_000,
  timeoutMs: 4_000,
  staleAfterMs: 6_000,
  retainedPoints: 60,
} as const;

export function parseSnapshot(value: unknown) {
  const snapshot = record(value, "Metrics snapshot");
  versionOne(snapshot.schema_version, "Metrics schema");
  const outcomes = record(snapshot.request_outcomes, "request_outcomes");
  const duration = snapshot.request_duration_seconds === null
    ? null
    : record(snapshot.request_duration_seconds, "request_duration_seconds");
  return {
    engine: liveEngine(snapshot.engine),
    instanceId: text(snapshot.instance_id, "instance_id"),
    startedAt: timestamp(snapshot.started_at, "started_at"),
    collectedAt: timestamp(snapshot.collected_at, "collected_at"),
    queueDepth: count(snapshot.queue_depth, "queue_depth"),
    generatedTokens: count(snapshot.generated_tokens_total, "generated_tokens_total"),
    outcomes: Object.fromEntries(Object.entries(outcomes).map(([key, value]) => [key, count(value, `request_outcomes.${key}`)])),
    duration: duration && {
      count: count(duration.count, "request_duration_seconds.count"),
      seconds: nonnegative(duration.sum_seconds, "request_duration_seconds.sum_seconds"),
    },
  };
}

export async function fetchSnapshot(signal: AbortSignal) {
  const response = await fetch("/api/lab/metrics", { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`Metrics endpoint returned HTTP ${response.status}.`);
  return parseSnapshot(await response.json());
}

type Snapshot = ReturnType<typeof parseSnapshot>;

export type LivePoint = {
  time: number;
  queueDepth: number | null;
  tokensPerSecond: number | null;
  meanLatencyMs: number | null;
  intervalSeconds: number | null;
};

export type LiveState = {
  status: "connecting" | "live" | "stale" | "disconnected";
  snapshot: Snapshot | null;
  points: LivePoint[];
  receivedAt: number | null;
};

export const initialLiveState: LiveState = {
  status: "connecting",
  snapshot: null,
  points: [],
  receivedAt: null,
};

function countersReset(previous: Snapshot, next: Snapshot) {
  if (next.generatedTokens < previous.generatedTokens) return true;
  if (Object.keys(previous.outcomes).length !== Object.keys(next.outcomes).length) return true;
  if (Object.entries(previous.outcomes).some(([key, value]) =>
    !Object.hasOwn(next.outcomes, key) || next.outcomes[key] < value
  )) return true;
  return Boolean(previous.duration && next.duration &&
    (next.duration.count < previous.duration.count || next.duration.seconds < previous.duration.seconds));
}

export function acceptSnapshot(state: LiveState, next: Snapshot, receivedAt: number): LiveState {
  const previous = state.snapshot;
  const sameInstance = previous?.instanceId === next.instanceId && previous.startedAt === next.startedAt;
  if (sameInstance && next.collectedAt <= previous.collectedAt) {
    const waitedTooLong = state.receivedAt !== null && receivedAt - state.receivedAt >= pollSettings.staleAfterMs;
    const stale = state.status === "disconnected" || waitedTooLong;
    return stale ? { ...state, status: "stale" } : state;
  }

  const reset = !sameInstance || countersReset(previous, next);
  const elapsedMs = previous ? next.collectedAt - previous.collectedAt : 0;
  const interrupted = !reset && (
    state.status !== "live" ||
    elapsedMs > pollSettings.staleAfterMs ||
    (state.receivedAt !== null && receivedAt - state.receivedAt > pollSettings.staleAfterMs)
  );
  const consecutive = !reset && !interrupted;
  const intervalSeconds = consecutive ? elapsedMs / 1000 : null;
  let meanLatencyMs = null;
  if (consecutive && previous?.duration && next.duration) {
    const requests = next.duration.count - previous.duration.count;
    if (requests > 0) meanLatencyMs = (next.duration.seconds - previous.duration.seconds) * 1000 / requests;
  }

  const points = reset ? [] : [...state.points];
  if (interrupted && previous) {
    points.push({
      time: previous.collectedAt + elapsedMs / 2,
      queueDepth: null,
      tokensPerSecond: null,
      meanLatencyMs: null,
      intervalSeconds: null,
    });
  }
  points.push({
    time: next.collectedAt,
    queueDepth: next.queueDepth,
    tokensPerSecond: intervalSeconds && previous ? (next.generatedTokens - previous.generatedTokens) / intervalSeconds : null,
    meanLatencyMs,
    intervalSeconds,
  });

  return { status: "live", snapshot: next, points: points.slice(-pollSettings.retainedPoints), receivedAt };
}
