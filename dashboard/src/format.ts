// Numbers and times as text, and round values for the chart axes.

type Maybe = number | null | undefined;
const orDash = (value: Maybe, format: (v: number) => string) =>
  value === null || value === undefined ? "–" : format(value);

export const count = (v: Maybe) => orDash(v, (x) => x.toLocaleString("en-US"));
export const percent = (v: Maybe, digits = 1) => orDash(v, (x) => `${(x * 100).toFixed(digits)}%`);
export const ms = (v: Maybe) => orDash(v, (x) => `${x.toFixed(1)} ms`);
export const points = (v: Maybe) => orDash(v, (x) => `${(Math.abs(x) * 100).toFixed(1)} points`);

const date = (ts: number) => new Date(ts * 1000);
export const clock = (ts: number, seconds = false) =>
  date(ts).toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    second: seconds ? "2-digit" : undefined,
    hourCycle: "h23",
  });
export const day = (ts: number) =>
  date(ts).toLocaleDateString("en-US", { month: "short", day: "numeric" });
export const dayAndTime = (ts: number, seconds = false) => `${day(ts)}, ${clock(ts, seconds)}`;

/** About 4 round values (1, 2 or 5 times a power of ten) that enclose low..high. */
export function niceTicks(low: number, high: number): number[] {
  if (high <= low) high = low + 1;
  const rough = (high - low) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough * 0.999)!;
  const first = Math.floor(low / step + 1e-9);
  const last = Math.ceil(high / step - 1e-9);
  // toPrecision removes rounding noise such as 0.30000000000000004
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

/** Which windows get a time label: those that begin a new block of `tick` seconds, local time. */
export function timeTicks(starts: number[], window: number, tick: number): number[] {
  const block = (ts: number) => Math.floor((ts - date(ts).getTimezoneOffset() * 60) / tick);
  return starts.flatMap((ts, i) => (block(ts) !== block(ts - window) ? [i] : []));
}
