import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { alignedEnd } from "./api";
import { App } from "./App";
import { niceTicks, percent, timeTicks } from "./format";
import { linePath } from "./TimeChart";

// ---------- Small functions ----------

test("axis values are round and enclose the data", () => {
  expect(niceTicks(0, 87)).toEqual([0, 50, 100]);
  expect(niceTicks(0.81, 0.99)).toEqual([0.8, 0.85, 0.9, 0.95, 1]);
  expect(niceTicks(5, 5).length).toBeGreaterThan(1); // all values equal: still a usable axis
});

test("a missing value is a dash, zero is a number", () => {
  expect(percent(null)).toBe("–");
  expect(percent(0)).toBe("0.0%");
});

test("a line breaks where data is missing", () => {
  const same = (v: number) => v;
  expect(linePath([1, 2, null, 3], same, same)).toBe("M0,1L1,2M3,3");
});

test("the last window contains the present", () => {
  const now = 1_798_550_000;
  for (const window of [120, 600, 3600, 21_600]) {
    const end = alignedEnd(now, window);
    expect(end).toBeGreaterThan(now);
    expect(end - window).toBeLessThanOrEqual(now);
  }
});

test("time labels sit on full local hours", () => {
  const start = new Date(2026, 11, 29, 9, 50).getTime() / 1000;
  const starts = Array.from({ length: 12 }, (_, i) => start + i * 600); // 9:50 to 11:40
  expect(timeTicks(starts, 600, 3600)).toEqual([1, 7]); // 10:00 and 11:00
});

// ---------- The whole page, with a fake server ----------

const summary = {
  predictions: 300, labeled: 200, latency_p50_ms: 7, latency_p95_ms: 12, mean_confidence: 0.96,
  accuracy: 0.87, accuracy_low: 0.82, accuracy_high: 0.91, ece: 0.09, overconfidence: 0.09,
}; // prettier-ignore
const signal = { psi: 0.02, psi_limit: 0.1, level: "stable" };
const alert = {
  id: 1, model: "sentiment", version: "1", kind: "input_drift", severity: "warning",
  message: "inputs changed: n_words", opened_ts: 1000, resolved_ts: null, firing_checks: 2,
}; // prettier-ignore

let answers: Record<string, unknown>;
let requests: { path: string; query: URLSearchParams; key: string | null }[];
let requiredKey: string | null;

beforeEach(() => {
  requests = [];
  requiredKey = null;
  sessionStorage.clear();
  answers = {
    "/models": [
      { model: "old", version: "1", predictions: 5, last_ts: 10 },
      { model: "sentiment", version: "1", predictions: 300, last_ts: 99 },
    ],
    "/metrics": { overall: summary, windows: [{ start: 1000, ...summary }] },
    "/drift": {
      reference_predictions: 1000, current_predictions: 300, confidence: signal, label: signal,
      features: { n_words: { psi: 0.8, psi_limit: 0.12, level: "major" } },
      accuracy: { reference: 0.95, current: 0.87, drop: 0.08, level: "major" },
    }, // prettier-ignore
    "/alerts": [alert, { ...alert, id: 2, model: "old", message: "other model" }],
  };
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} }); // prettier-ignore
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const { pathname, searchParams } = new URL(url, "http://test");
    const key = new Headers(init.headers).get("X-API-Key");
    requests.push({ path: pathname, query: searchParams, key });
    if (requiredKey && key !== requiredKey) return new Response("{}", { status: 401 });
    const answer = answers[pathname];
    return answer ? Response.json(answer) : new Response("{}", { status: 404 });
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("shows the most recently used model, its numbers, drift and only its own alerts", async () => {
  render(<App />);
  await screen.findByText(/inputs changed: n_words/);
  expect(screen.getByText("Changed a lot")).toBeTruthy();
  expect(screen.getByText(/overconfident by 9.0 points/)).toBeTruthy();
  expect(screen.getByText("Reference accuracy 95.0%")).toBeTruthy();
  expect(screen.queryByText(/other model/)).toBeNull();
  const metrics = requests.find((r) => r.path === "/metrics")!;
  expect(metrics.query.get("model")).toBe("sentiment");
});

test("choosing another period reloads the metrics; drift stays on the newest predictions", async () => {
  render(<App />);
  const button = await screen.findByText("1 hour");
  requests = [];
  fireEvent.click(button);
  await vi.waitFor(() => expect(requests.length).toBe(5));
  const [metrics, drift] = ["/metrics", "/drift"].map((p) => requests.find((r) => r.path === p)!);
  const length = (q: URLSearchParams) => Number(q.get("end")) - Number(q.get("start"));
  expect(length(metrics!.query)).toBe(3600);
  expect(drift!.query.get("last")).toBe("200");
});

test("pointing at one chart shows the same time window in all three", async () => {
  render(<App />);
  const [first] = await screen.findAllByRole("img");
  fireEvent.keyDown(first!, { key: "ArrowRight" });
  expect(screen.getAllByRole("status").length).toBe(3);
  fireEvent.blur(first!);
  expect(screen.queryAllByRole("status").length).toBe(0);
});

test("the header sums up the open alerts", async () => {
  render(<App />);
  await screen.findByText("1 open alert");
});

test("the demo buttons appear only in the demo and tell the server what to send", async () => {
  const { unmount } = render(<App />);
  await screen.findByText("1 open alert");
  expect(screen.queryByText("Typos")).toBeNull();
  expect(requests.some((r) => r.path === "/demo")).toBe(false);
  unmount();

  answers["/demo"] = { scenario: "typos" }; // the fake server's answer to GET and POST
  render(<App demo />);
  const button = await screen.findByText("Typos");
  requests = [];
  fireEvent.click(button);
  expect(requests.some((r) => r.path === "/demo")).toBe(true);
  await vi.waitFor(() => expect(button.getAttribute("aria-pressed")).toBe("true"));
});

test("without a reference period the rest of the page still works", async () => {
  delete answers["/drift"];
  render(<App />);
  await screen.findByText(/No reference period yet/);
  expect(screen.getAllByText("87.0%").length).toBeGreaterThan(0);
});

test("an empty server explains what to do", async () => {
  answers["/models"] = [];
  render(<App />);
  await screen.findByText(/No predictions yet/);
});

test("asks for the API key and then sends it", async () => {
  requiredKey = "secret";
  render(<App />);
  fireEvent.change(await screen.findByLabelText(/API key/), { target: { value: "secret" } });
  fireEvent.click(screen.getByText("Open dashboard"));
  await screen.findByText(/inputs changed: n_words/);
  expect(requests.at(-1)!.key).toBe("secret");
});

test("a server that doesn't answer gives a message, not a blank page", async () => {
  vi.stubGlobal("fetch", async () => {
    throw new TypeError("Failed to fetch");
  });
  render(<App />);
  expect((await screen.findByRole("alert")).textContent).toContain("Can't load new data");
});
