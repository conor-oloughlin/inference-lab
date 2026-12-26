import { useRef, useState } from "react";
import { type Benchmark, outcomeLabels, parseBenchmark, percentChange } from "./benchmark";
import { formatNumber, formatRate, formatWindow } from "./format";

type LoadedRun = { name: string; report: Benchmark };

function RunPicker({ id, title, run, onLoad }: {
  id: string;
  title: string;
  run: LoadedRun | null;
  onLoad: (run: LoadedRun) => void;
}) {
  const [status, setStatus] = useState({ pending: false, error: "" });
  const selection = useRef(0);

  async function load(file: File) {
    const current = ++selection.current;
    setStatus({ pending: true, error: "" });
    try {
      const report = parseBenchmark(await file.text());
      if (current === selection.current) {
        onLoad({ name: file.name, report });
        setStatus({ pending: false, error: "" });
      }
    } catch (error) {
      if (current === selection.current) {
        const reason = error instanceof Error ? error.message : "The file could not be read.";
        setStatus({ pending: false, error: `${reason} Choose a schema-v1 JSON export from the benchmark CLI.` });
      }
    }
  }

  return (
    <div className="panel run">
      <div className="run-title">
        <h3>{title}</h3>
        <label className="file-button">
          {run ? "Replace file" : "Choose JSON"}
          <input type="file" accept=".json,application/json" aria-label={`${run ? "Replace" : "Choose"} ${id} JSON`}
            aria-describedby={`${id}-file${status.error ? ` ${id}-error` : ""}`}
            onChange={event => {
              const file = event.target.files?.[0];
              // Reset the input so selecting the same filename after a correction works.
              event.target.value = "";
              if (file) void load(file);
            }} />
        </label>
      </div>
      <div id={`${id}-file`} aria-live="polite">
        {status.pending ? <p className="muted">Reading file…</p> : run ? (
          <>
            <p className="filename">{run.name}</p>
            <p className="muted">{run.report.model.alias} · concurrency {run.report.concurrency}</p>
          </>
        ) : <p className="muted">{id === "reference" ? "Choose the baseline for comparison" : "Choose the run to compare"}</p>}
      </div>
      {status.error && <p className="import-error" id={`${id}-error`} role="alert">{status.error}</p>}
    </div>
  );
}

type Metric = { label: string; value: number | null; unit?: "req/s" | "tok/s" | "ms" | "%"; compare?: boolean };

function resultGroups(run: Benchmark): { title: string; rows: Metric[] }[] {
  const data = run.measurement;
  return [
    { title: "Throughput", rows: [
      { label: "Successful requests", value: data.requestsPerSecond, unit: "req/s" },
      { label: "Output tokens", value: data.tokensPerSecond, unit: "tok/s" },
      { label: "Token usage samples", value: data.usageSamples, compare: false },
    ] },
    ...([
      ["End-to-end latency", data.latency],
      ["Time to first content", data.firstContent],
    ] as const).map(([title, timing]) => ({ title, rows: [
      { label: "p50 (median)", value: timing.p50, unit: "ms" as const },
      { label: "p95", value: timing.p95, unit: "ms" as const },
      { label: "p99", value: timing.p99, unit: "ms" as const },
      { label: "Samples", value: timing.samples, compare: false },
    ] })),
    { title: "Server measurements", rows: [
      { label: "Mean first token", value: data.engine?.firstToken ?? null, unit: "ms" },
      { label: "Mean inter-token time", value: data.engine?.interToken ?? null, unit: "ms" },
      { label: "Mean queue wait", value: data.engine?.queueWait ?? null, unit: "ms" },
      { label: "Mean batch size", value: data.engine?.batchSize ?? null },
      { label: "Mean KV utilization", value: data.engine?.cachePercent ?? null, unit: "%" },
      { label: "Prefill throughput", value: data.engine?.prefillRate ?? null, unit: "tok/s" },
      { label: "Decode throughput", value: data.engine?.decodeRate ?? null, unit: "tok/s" },
    ] },
    { title: "Request outcomes", rows: [
      { label: outcomeLabels.success, value: data.outcomes.success },
      { label: outcomeLabels.rejected, value: data.outcomes.rejected },
      { label: outcomeLabels.timeout, value: data.outcomes.timeout },
      { label: outcomeLabels.failed, value: data.outcomes.failed },
    ] },
  ];
}

function MetricValue({ metric }: { metric: Metric }) {
  if (metric.value === null) return <span className="missing">Unavailable</span>;
  const value = metric.unit === "req/s" || metric.unit === "tok/s"
    ? formatRate(metric.value) : formatNumber(metric.value);
  return <>{value}{metric.unit && <span className="unit"> {metric.unit}</span>}</>;
}

function ResultTable({ reference, candidate }: { reference: Benchmark; candidate: Benchmark }) {
  const left = resultGroups(reference);
  const right = resultGroups(candidate);
  return (
    <section className="panel comparison-panel" aria-labelledby="results-title">
      <h3 id="results-title">Measurement results</h3>
      <p className="muted">Change is relative to the reference. An unavailable value or a zero reference leaves change blank.</p>
      <div className="table-scroll" role="region" aria-label="Measurement results table" tabIndex={0}>
        <table className="comparison-table" aria-labelledby="results-title">
          <thead><tr>
            <th scope="col">Metric</th><th scope="col">Reference</th><th scope="col">Candidate</th><th scope="col">Change</th>
          </tr></thead>
          {left.map((group, groupIndex) => (
            <tbody key={group.title}>
              <tr className="table-group"><th scope="rowgroup" colSpan={4}>{group.title}</th></tr>
              {group.rows.map((metric, index) => {
                const other = right[groupIndex].rows[index];
                const change = metric.compare === false ? null : percentChange(metric.value, other.value);
                return (
                  <tr key={metric.label}>
                    <th scope="row">{metric.label}</th>
                    <td><MetricValue metric={metric} /></td>
                    <td><MetricValue metric={other} /></td>
                    <td>{change === null ? <span aria-label="Unavailable">—</span> : `${change < 0 ? "−" : change > 0 ? "+" : ""}${formatNumber(Math.abs(change))}%`}</td>
                  </tr>
                );
              })}
            </tbody>
          ))}
        </table>
      </div>
    </section>
  );
}

type SettingsRow = { label: string; value: string | number | null; unit?: string; fingerprint?: boolean; context?: boolean };

function formatVersions(versions: Benchmark["server"]["versions"]) {
  if (!versions || !Object.keys(versions).length) return null;
  return Object.entries(versions).sort(([left], [right]) => left.localeCompare(right))
    .map(([name, version]) => `${name} ${version ?? "unavailable"}`).join(", ");
}

function settings(run: Benchmark): SettingsRow[] {
  const { model, server, workload, generation, measurement, warmup } = run;
  const engine = measurement.engine;
  const warmupRequests = Object.values(warmup.outcomes).reduce((total, value) => total + value, 0);
  return [
    { label: "Workload", value: workload.name },
    { label: "Workload fingerprint", value: workload.digest, fingerprint: true },
    { label: "Prompts", value: workload.promptCount },
    { label: "Concurrency", value: run.concurrency },
    { label: "Scheduler", value: engine?.scheduler ?? null },
    { label: "Maximum batch size", value: engine?.slots ?? null },
    { label: "Batch window", value: engine?.windowMs ?? null, unit: "ms" },
    { label: "Prefill chunk", value: engine?.chunk ?? null, unit: "tokens" },
    { label: "Reserved KV memory", value: engine?.cacheBytes ? engine.cacheBytes / 1048576 : null, unit: "MiB" },
    { label: "Model alias", value: model.alias },
    { label: "Checkpoint", value: model.checkpoint },
    { label: "Model revision", value: model.revision },
    { label: "Device", value: server.device },
    { label: "Precision", value: server.precision },
    { label: "Hardware", value: server.hardware },
    { label: "Backend", value: server.backend },
    { label: "Max output tokens", value: generation.maxTokens },
    { label: "Streaming", value: generation.stream ? "On" : "Off" },
    { label: "Include usage", value: generation.includeUsage ? "On" : "Off" },
    { label: "Request timeout", value: run.timeoutSeconds, unit: "s" },
    { label: "Warm-up requests", value: warmupRequests },
    { label: "Server software", value: formatVersions(server.versions) },
    { label: "Client software", value: formatVersions(run.clientVersions) },
    { label: "Warm-up window", value: warmupRequests ? formatWindow(warmup.startedAt, warmup.endedAt) : "Skipped", context: true },
    { label: "Measurement window", value: formatWindow(measurement.startedAt, measurement.endedAt), context: true },
    { label: "Measurement duration", value: `${formatNumber(measurement.durationSeconds)} s`, context: true },
  ];
}

function SettingValue({ row }: { row: SettingsRow }) {
  if (row.value === null) return <span className="missing">Unavailable</span>;
  if (row.fingerprint) return <code>{row.value}</code>;
  if (typeof row.value === "number") return <>{row.value.toLocaleString(undefined, { maximumSignificantDigits: 21 })}{row.unit && ` ${row.unit}`}</>;
  return <>{row.value}</>;
}

function SettingsTable({ reference, candidate }: { reference: Benchmark; candidate: Benchmark }) {
  const left = settings(reference);
  const right = settings(candidate);
  return (
    <section className="panel comparison-panel" aria-labelledby="settings-title">
      <h3 id="settings-title">Run settings</h3>
      <div className="table-scroll" role="region" aria-label="Run settings table" tabIndex={0}>
        <table className="settings-table" aria-labelledby="settings-title">
          <thead><tr>
            <th scope="col">Setting</th><th scope="col">Reference</th><th scope="col">Candidate</th>
          </tr></thead>
          <tbody>
            {left.map((row, index) => {
              const other = right[index];
              const changed = !row.context && row.value !== null && other.value !== null && row.value !== other.value;
              return (
                <tr key={row.label} className={changed ? "setting-changed" : undefined}>
                  <th scope="row">{row.label}{changed && <span className="change-label">Changed</span>}</th>
                  <td><SettingValue row={row} /></td>
                  <td><SettingValue row={other} /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function CompareRuns() {
  const [reference, setReference] = useState<LoadedRun | null>(null);
  const [candidate, setCandidate] = useState<LoadedRun | null>(null);
  return (
    <section id="compare" aria-labelledby="compare-title">
      <div className="section-head compare-head">
        <h2 id="compare-title">Compare runs</h2>
      </div>
      <p className="section-description">Choose two benchmark JSON exports to compare. Files stay in this browser.</p>
      <div className="run-pickers">
        <RunPicker id="reference" title="Reference run" run={reference} onLoad={setReference} />
        <RunPicker id="candidate" title="Candidate run" run={candidate} onLoad={setCandidate} />
      </div>
      {reference && candidate ? (
        <div className="comparison">
          {reference.report.workload.digest !== candidate.report.workload.digest && (
            <p className="notice">These runs used different workload files. Changes may reflect differences in the inputs.</p>
          )}
          <ResultTable reference={reference.report} candidate={candidate.report} />
          <SettingsTable reference={reference.report} candidate={candidate.report} />
        </div>
      ) : (
        <p className="comparison-empty">
          {reference || candidate ? "Choose the other run to see the comparison." : "Create exports with the benchmark CLI, then choose one file for each run."}
        </p>
      )}
    </section>
  );
}
