import type { Drift } from "./api";
import { count } from "./format";
import { LevelStatus } from "./Status";

export function DriftTable({ drift }: { drift: Drift | null }) {
  if (!drift) {
    return (
      <section className="card">
        <h2>Drift</h2>
        <p>
          No reference period yet. Choose a healthy period with <code>PUT /reference</code>; new
          predictions are then compared with it.
        </p>
      </section>
    );
  }
  const signals = [
    ...Object.entries(drift.features),
    ["confidence", drift.confidence] as const,
    ["predicted label", drift.label] as const,
  ];
  // The longest bar is the biggest value or limit, and at least 0.5
  const scale = Math.max(0.5, ...signals.flatMap(([, s]) => [s.psi ?? 0, s.psi_limit ?? 0]));
  const width = (value: number) => `${(value / scale) * 100}%`;

  return (
    <section className="card">
      <h2>Drift</h2>
      <p className="muted">
        The newest {count(drift.current_predictions)} predictions, whatever period is chosen above,
        compared with {count(drift.reference_predictions)} from the reference period. A difference
        past the dashed limit is unlikely to be chance.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Signal</th>
              <th>Status</th>
              <th className="wide">Difference (PSI)</th>
              <th className="number">PSI</th>
              <th className="number">Limit</th>
            </tr>
          </thead>
          <tbody>
            {signals.map(([name, s]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>
                  <LevelStatus level={s.level} />
                </td>
                <td>
                  {s.psi !== null && s.psi_limit !== null && (
                    <div className="meter" aria-hidden="true">
                      <div className="fill" style={{ width: width(s.psi) }} />
                      <div className="limit" style={{ left: width(s.psi_limit) }} />
                    </div>
                  )}
                </td>
                <td className="number">{s.psi?.toFixed(2) ?? "–"}</td>
                <td className="number">{s.psi_limit?.toFixed(2) ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
