import { lazy, Suspense } from "react";
import { formatClock, formatNumber } from "./format";
import type { LivePoint } from "./metrics";
import { useLiveMetrics } from "./useLiveMetrics";

const statusLabels = {
  connecting: "Connecting",
  live: "Live",
  stale: "Stale",
  disconnected: "Disconnected",
};

const outcomeLabels: Record<string, string> = {
  success: "Successful",
  overloaded: "Overloaded",
  timeout: "Timed out",
  cancelled: "Cancelled",
  invalid: "Invalid request",
  model_not_found: "Model not found",
  not_ready: "Server not ready",
  backend_error: "Backend error",
};

const TrendChart = lazy(() => import("./TrendChart"));

function Trend({ points, metric, label, unit }: {
  points: LivePoint[];
  metric: "queueDepth" | "tokensPerSecond";
  label: string;
  unit: string;
}) {
  const hasHistory = points.filter(point => point[metric] !== null).length >= 2;
  return (
    <div className="trend">
      <h4>{label} <span>{unit}</span></h4>
      {hasHistory ? (
        <Suspense fallback={<div className="chart-empty">Loading chart…</div>}>
          <TrendChart points={points} metric={metric} label={label} unit={unit} />
        </Suspense>
      ) : <div className="chart-empty">Waiting for samples</div>}
    </div>
  );
}

function Readout({ label, value, unit, detail }: {
  label: string;
  value: number | null;
  unit: string;
  detail: string;
}) {
  return (
    <div className="panel readout">
      <dt>{label}</dt>
      <dd className="readout-value">
        {value === null ? <span aria-label="Unavailable">—</span> : <>{formatNumber(value)} <span>{unit}</span></>}
      </dd>
      <dd className="readout-detail">{detail}</dd>
    </div>
  );
}

export function LiveMetrics() {
  const { status, snapshot, points } = useLiveMetrics();
  const current = points.at(-1);
  const outcomes = Object.entries(snapshot?.outcomes ?? {});
  const interval = current?.intervalSeconds ? `Last ${formatNumber(current.intervalSeconds)} s` : null;
  const latencyDetail = interval && current?.meanLatencyMs == null ? "No latency in the last interval" : interval;
  const showStatusMessage = status === "stale" || status === "disconnected";

  return (
    <section id="live" aria-labelledby="live-title">
      <div className="section-head">
        <h2 id="live-title">Live metrics</h2>
        <div className="feed">
          {snapshot && <span>Last sample <time dateTime={new Date(snapshot.collectedAt).toISOString()}>{formatClock(snapshot.collectedAt)}</time></span>}
          <span className={`status status-${status}`} role="status"><span aria-hidden="true" />{statusLabels[status]}</span>
        </div>
      </div>
      {showStatusMessage && (
        <p className="notice" role="status">
          {status === "stale" ? "The server has stopped sending fresh samples." : "The lab can’t reach the metrics feed."}{" "}
          {snapshot ? "Showing the last recorded values. " : ""}
          {status === "disconnected" && "Check that the local server is running. "}
          The lab will retry automatically.
        </p>
      )}

      <dl className="readouts">
        <Readout label="Queue depth" value={current?.queueDepth ?? null} unit="requests" detail="Waiting for the worker" />
        <Readout label="Output throughput" value={current?.tokensPerSecond ?? null} unit="tok/s"
          detail={interval ?? "Needs two fresh samples"} />
        <Readout label="Mean request latency" value={current?.meanLatencyMs ?? null} unit="ms"
          detail={latencyDetail ?? "Needs two fresh samples"} />
      </dl>

      <div className="live-grid">
        <section className="panel trends" aria-labelledby="trends-title">
          <h3 id="trends-title">Recent activity</h3>
          <Trend points={points} metric="queueDepth" label="Queue depth" unit="requests" />
          <Trend points={points} metric="tokensPerSecond" label="Output throughput" unit="tok/s" />
        </section>
        <section className="panel outcomes" aria-labelledby="outcomes-title">
          <h3 id="outcomes-title">Request outcomes</h3>
          <p className="muted">Since the server started</p>
          {outcomes.length ? (
            <table aria-labelledby="outcomes-title">
              <thead><tr><th scope="col">Outcome</th><th scope="col">Requests</th></tr></thead>
              <tbody>{outcomes.map(([key, value]) =>
                <tr key={key}>
                  <th scope="row">{Object.hasOwn(outcomeLabels, key) ? outcomeLabels[key] : key}</th>
                  <td>{formatNumber(value)}</td>
                </tr>
              )}</tbody>
            </table>
          ) : <p className="outcomes-empty">Waiting for the first sample</p>}
        </section>
      </div>
    </section>
  );
}
