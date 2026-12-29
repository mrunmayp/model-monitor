import type { Alert } from "./api";
import { dayAndTime } from "./format";
import { Status } from "./Status";

const KINDS: Record<string, string> = {
  input_drift: "Input drift",
  accuracy_drop: "Accuracy drop",
  latency_p95: "Slow predictions",
  silence: "No predictions",
};

export function Alerts({ open, past }: { open: Alert[]; past: Alert[] }) {
  return (
    <section className="card">
      <h2>Alerts</h2>
      {open.length === 0 && <p>Nothing needs attention.</p>}
      <ul className="alerts">
        {open.map((a) => (
          <li key={a.id}>
            <Status look={a.severity}>{a.severity === "critical" ? "Critical" : "Warning"}</Status>
            <span>
              <strong>{KINDS[a.kind] ?? a.kind}</strong>: {a.message}
              <span className="muted"> · since {dayAndTime(a.opened_ts)}</span>
            </span>
          </li>
        ))}
      </ul>
      {past.length > 0 && (
        <details>
          <summary>Resolved alerts ({past.length} most recent)</summary>
          <ul className="alerts">
            {past.map((a) => (
              <li key={a.id}>
                <Status look="good">Resolved</Status>
                <span>
                  <strong>{KINDS[a.kind] ?? a.kind}</strong>: {a.message}
                  <span className="muted">
                    {" "}
                    · {dayAndTime(a.opened_ts)} to {dayAndTime(a.resolved_ts!)}
                  </span>
                </span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
