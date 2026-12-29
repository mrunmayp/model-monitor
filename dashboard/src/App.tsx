import { useCallback, useState, type FormEvent, type ReactNode } from "react";
import { Alerts } from "./Alerts";
import { ApiError, LIVE, loadDashboard, modelKey, RANGES, saveApiKey, type Alert, type Dashboard } from "./api";
import { DemoBar } from "./DemoBar";
import { DriftTable } from "./DriftTable";
import { clock, count, dayAndTime, ms, percent, points } from "./format";
import { Status } from "./Status";
import { TimeChart } from "./TimeChart";
import { usePolling } from "./usePolling";

export function App({ demo = false }: { demo?: boolean }) {
  const ranges = demo ? [LIVE, ...RANGES] : RANGES;
  const refresh = demo ? 1000 : 10_000; // ms
  const [selected, setSelected] = useState<string | null>(null);
  const [range, setRange] = useState(demo ? LIVE : RANGES[2]!);
  const load = useCallback(
    (signal: AbortSignal) => loadDashboard(selected, range, signal),
    [selected, range],
  );
  const { data, error, retry } = usePolling(load, refresh);

  if (error instanceof ApiError && error.status === 401) return <KeyForm onSaved={retry} />;
  const shownKey = data?.current ? modelKey(data.current) : null;
  const loading = data !== null && (data.range !== range || (selected ?? shownKey) !== shownKey);

  return (
    <main>
      <header>
        <h1>Model monitor</h1>
        {data?.current && (
          <>
            <Health open={data.openAlerts} />
            <div className="choices" role="group" aria-label="Period">
              {ranges.map((r) => (
                <button key={r.name} aria-pressed={r === range} onClick={() => setRange(r)}>
                  {r.name}
                </button>
              ))}
            </div>
            <label>
              Model{" "}
              <select value={selected ?? shownKey!} onChange={(e) => setSelected(e.target.value)}>
                {data.models.map((m) => (
                  <option key={modelKey(m)} value={modelKey(m)}>
                    {m.model}, version {m.version}
                  </option>
                ))}
              </select>
            </label>
            <span className="muted">Updated {clock(data.loadedAt, demo)}</span>
          </>
        )}
      </header>
      {demo && <DemoBar />}
      {error && (
        <p className="card" role="alert">
          Can't load new data ({error.message}). Trying again every {refresh / 1000} s.{" "}
          <button onClick={retry}>Try now</button>
        </p>
      )}
      {!data && !error && <p>Loading…</p>}
      {data && !data.current && <p>No predictions yet. Send some with the SDK (see the README).</p>}
      {data?.current && (
        <div className={loading ? "content loading" : "content"} aria-busy={loading}>
          <Content data={data} />
        </div>
      )}
    </main>
  );
}

function Content({ data }: { data: Dashboard }) {
  const { overall, windows, drift, range } = data;
  const [hover, setHover] = useState<number | null>(null);
  const accuracy = drift?.accuracy;
  const reference = accuracy?.reference ?? null;
  const time = {
    starts: windows.map((w) => w.start),
    window: range.window,
    tick: range.tick,
    now: data.loadedAt,
    hover,
    onHover: setHover,
  };
  const over = overall?.overconfidence ?? null;

  return (
    <>
      <Alerts open={data.openAlerts} past={data.pastAlerts} />
      <div className="tiles">
        <Tile label="Predictions" value={count(overall?.predictions)}>
          {count(overall?.labeled)} with a true label
        </Tile>
        <Tile label="Accuracy" value={percent(overall?.accuracy)}>
          {overall?.accuracy != null &&
            `95% interval ${percent(overall.accuracy_low)} to ${percent(overall.accuracy_high)}`}
          {reference !== null && `; reference ${percent(reference)}`}
        </Tile>
        <Tile label="Calibration error (ECE)" value={percent(overall?.ece)}>
          {over !== null && `${over >= 0 ? "overconfident" : "underconfident"} by ${points(over)}`}
        </Tile>
        <Tile label="Latency p95" value={ms(overall?.latency_p95_ms)}>
          {overall?.latency_p50_ms != null && `median ${ms(overall.latency_p50_ms)}`}
        </Tile>
      </div>
      <div className="charts">
        <TimeChart
          {...time}
          title="Accuracy and confidence"
          subtitle="Confidence above accuracy means the model is overconfident"
          series={[
            { name: "Accuracy", color: "var(--series-1)", values: windows.map((w) => w.accuracy) },
            {
              name: "Average confidence",
              color: "var(--series-2)",
              values: windows.map((w) => w.mean_confidence),
            },
          ]}
          band={{
            name: "95% interval of accuracy",
            color: "var(--series-1)",
            low: windows.map((w) => w.accuracy_low),
            high: windows.map((w) => w.accuracy_high),
          }}
          reference={
            reference === null
              ? undefined
              : { name: `Reference accuracy ${percent(reference)}`, value: reference }
          }
          format={percent}
          axisFormat={(v) => percent(v, 0)}
          max={1}
        />
        <TimeChart
          {...time}
          title="Latency"
          subtitle="Milliseconds per prediction"
          series={[
            {
              name: "Median (p50)",
              color: "var(--series-1)",
              values: windows.map((w) => w.latency_p50_ms),
            },
            {
              name: "95th percentile (p95)",
              color: "var(--series-2)",
              values: windows.map((w) => w.latency_p95_ms),
            },
          ]}
          format={ms}
          axisFormat={String}
        />
        <TimeChart
          {...time}
          title="Predictions"
          subtitle="Number in each time window; an empty stretch can mean an outage"
          series={[
            {
              name: "predictions",
              color: "var(--series-1)",
              values: windows.map((w) => w.predictions),
            },
          ]}
          format={count}
          axisFormat={count}
          bars
        />
      </div>
      <DriftTable drift={drift} />
      <details className="card">
        <summary>Show the chart data as a table</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>From</th>
                {["Predictions", "Labeled", "Accuracy", "95% interval", "Confidence", "p50", "p95"].map(
                  (name) => (
                    <th key={name} className="number">
                      {name}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {windows.map((w) => (
                <tr key={w.start}>
                  <td>{dayAndTime(w.start)}</td>
                  <td className="number">{count(w.predictions)}</td>
                  <td className="number">{count(w.labeled)}</td>
                  <td className="number">{percent(w.accuracy)}</td>
                  <td className="number">
                    {percent(w.accuracy_low)} to {percent(w.accuracy_high)}
                  </td>
                  <td className="number">{percent(w.mean_confidence)}</td>
                  <td className="number">{ms(w.latency_p50_ms)}</td>
                  <td className="number">{ms(w.latency_p95_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}

/** The answer to "is everything fine?" at one glance. */
function Health({ open }: { open: Alert[] }) {
  const critical = open.filter((a) => a.severity === "critical").length;
  if (open.length === 0) return <Status look="good">No open alerts</Status>;
  const text = `${open.length} open alert${open.length > 1 ? "s" : ""}`;
  return <Status look={critical ? "critical" : "warning"}>{text}</Status>;
}

function Tile({ label, value, children }: { label: string; value: string; children: ReactNode }) {
  return (
    <section className="card tile">
      <h2>{label}</h2>
      <div className="value">{value}</div>
      <p className="muted">{children}</p>
    </section>
  );
}

function KeyForm({ onSaved }: { onSaved: () => void }) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    saveApiKey(String(new FormData(event.currentTarget).get("key")));
    onSaved();
  }
  return (
    <main>
      <h1>Model monitor</h1>
      <form className="card" onSubmit={submit}>
        <p>This server needs an API key (its MONITOR_API_KEY setting).</p>
        <label>
          API key <input name="key" type="password" autoComplete="off" required />
        </label>{" "}
        <button>Open dashboard</button>
      </form>
    </main>
  );
}
