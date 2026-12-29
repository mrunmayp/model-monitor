// The server's answers as TypeScript types, and the requests that fetch them.

export interface ModelInfo {
  model: string;
  version: string;
  predictions: number;
  last_ts: number;
}

export interface Summary {
  predictions: number;
  labeled: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  mean_confidence: number | null;
  accuracy: number | null;
  accuracy_low: number | null;
  accuracy_high: number | null;
  ece: number | null;
  overconfidence: number | null;
}

export type TimeWindow = Summary & { start: number };

export type Level = "stable" | "moderate" | "major" | "not_enough_data";

export interface Signal {
  psi: number | null;
  psi_limit: number | null;
  level: Level;
}

export interface Drift {
  reference_predictions: number;
  current_predictions: number;
  confidence: Signal;
  label: Signal;
  features: Record<string, Signal>;
  accuracy: { reference: number | null; current: number | null; drop: number | null; level: Level };
}

export interface Alert {
  id: number;
  model: string;
  version: string;
  kind: string;
  severity: "warning" | "critical";
  message: string;
  opened_ts: number;
  resolved_ts: number | null;
  firing_checks: number;
}

export interface Range {
  name: string;
  seconds: number;
  window: number; // length of one time window
  tick: number; // distance between two labels on the time axis
  complete?: boolean; // show only windows that are over
}

// Like the default of the alert rules. In a long period, a new problem would be diluted by the
// healthy predictions before it: the alert would say "changed" and the drift table "stable".
export const DRIFT_PREDICTIONS = 200;

const HOUR = 3600;
export const RANGES: Range[] = [
  { name: "1 hour", seconds: HOUR, window: 120, tick: 600 },
  { name: "6 hours", seconds: 6 * HOUR, window: 600, tick: HOUR },
  { name: "24 hours", seconds: 24 * HOUR, window: HOUR, tick: 4 * HOUR },
  { name: "7 days", seconds: 168 * HOUR, window: 6 * HOUR, tick: 24 * HOUR },
];

/** For the live demo. Its newest window is left out until it is complete: with a few predictions
 * in it, the accuracy would jump around at every refresh. */
export const LIVE: Range = { name: "2 minutes", seconds: 120, window: 5, tick: 30, complete: true };

export interface Dashboard {
  models: ModelInfo[];
  current: ModelInfo | null; // null = the server has no predictions yet
  range: Range;
  overall: Summary | null;
  windows: TimeWindow[];
  drift: Drift | null; // null = no reference period chosen yet
  openAlerts: Alert[];
  pastAlerts: Alert[];
  loadedAt: number; // Unix seconds
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

// sessionStorage: the key is forgotten when the tab closes
const KEY = "monitor-api-key";
export const saveApiKey = (key: string) => sessionStorage.setItem(KEY, key);

async function get<T>(
  path: string,
  params: Record<string, string | number | boolean>,
  signal?: AbortSignal,
): Promise<T> {
  const query = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]));
  const key = sessionStorage.getItem(KEY);
  const response = await fetch(`${path}?${query}`, {
    signal,
    headers: key ? { "X-API-Key": key } : {},
  });
  if (!response.ok) throw new ApiError(response.status, `${path} answered ${response.status}`);
  return response.json();
}

/** The end of the time window that contains `now`, counted in local time. Fixed window edges
 * keep the charts from shifting a little at every refresh. */
export function alignedEnd(now: number, window: number): number {
  const offset = new Date(now * 1000).getTimezoneOffset() * 60;
  return (Math.floor((now - offset) / window) + 1) * window + offset;
}

export const modelKey = (m: { model: string; version: string }) => JSON.stringify([m.model, m.version]);

/** Everything the page shows, loaded together so that all parts belong to the same model and moment. */
export async function loadDashboard(
  selected: string | null, // a modelKey; null = the model used most recently
  range: Range,
  signal: AbortSignal,
): Promise<Dashboard> {
  const now = Date.now() / 1000;
  const models = await get<ModelInfo[]>("/models", {}, signal);
  const newest = [...models].sort((a, b) => b.last_ts - a.last_ts)[0] ?? null;
  const current = models.find((m) => modelKey(m) === selected) ?? newest;
  const empty = { overall: null, windows: [], drift: null, openAlerts: [], pastAlerts: [] };
  if (!current) return { models, current, range, loadedAt: now, ...empty };

  const end = alignedEnd(now, range.window) - (range.complete ? range.window : 0);
  const who = { model: current.model, version: current.version };
  const period = { ...who, start: end - range.seconds, end };
  const [metrics, drift, open, recent] = await Promise.all([
    get<{ overall: Summary; windows: TimeWindow[] }>(
      "/metrics",
      { ...period, window: range.window },
      signal,
    ),
    get<Drift>("/drift", { ...who, last: DRIFT_PREDICTIONS }, signal).catch((error) => {
      if (error instanceof ApiError && error.status === 404) return null; // no reference yet
      throw error;
    }),
    // Asked for separately: an old problem that is still open must not fall off the list
    get<Alert[]>("/alerts", { only_open: true, limit: 500 }, signal),
    get<Alert[]>("/alerts", { limit: 500 }, signal),
  ]);
  const mine = (a: Alert) => a.model === who.model && a.version === who.version;
  return {
    models,
    current,
    range,
    ...metrics,
    drift,
    openAlerts: open.filter(mine),
    pastAlerts: recent.filter((a) => mine(a) && a.resolved_ts !== null).slice(0, 10),
    loadedAt: now,
  };
}

// ---------- Only for demo/live_demo.py ----------

export const getScenario = () => get<{ scenario: string }>("/demo", {});

export async function setScenario(scenario: string): Promise<{ scenario: string }> {
  const response = await fetch("/demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario }),
  });
  if (!response.ok) throw new ApiError(response.status, `/demo answered ${response.status}`);
  return response.json();
}
