import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { clock, day, dayAndTime, niceTicks, timeTicks } from "./format";

export interface Series {
  name: string;
  color: string;
  values: (number | null)[]; // one per time window; null = no data, drawn as a gap
}

interface Props {
  title: string;
  subtitle: string;
  starts: number[]; // start of each time window
  window: number;
  tick: number;
  now: number;
  series: Series[];
  format: (value: number | null) => string; // exact, for the tooltip
  axisFormat: (value: number) => string; // short, for the axis
  bars?: boolean;
  band?: { name: string; color: string; low: (number | null)[]; high: (number | null)[] };
  reference?: { name: string; value: number };
  hover: number | null; // the window pointed at, shared by all charts
  onHover: (index: number | null) => void;
  max?: number; // no axis value above this (1 for percentages)
}

const HEIGHT = 200;
const MARGIN = { top: 14, right: 14, bottom: 24, left: 46 };

export function TimeChart(props: Props) {
  const { title, subtitle, starts, window, series, format, bars, band, reference } = props;
  const { hover, onHover } = props;
  const [box, width] = useWidth();

  const numbers = [
    ...series.flatMap((s) => s.values),
    ...(band ? [...band.low, ...band.high] : []),
    reference?.value ?? null,
  ].filter((v) => v !== null);
  const top = Math.max(...numbers, bars ? 1 : -Infinity);
  const bottom = bars ? 0 : Math.min(...numbers); // bars must start at 0: their length is the value
  const ticks = numbers.length
    ? niceTicks(bottom, top).filter((t) => props.max === undefined || t <= props.max)
    : [];
  const low = ticks[0] ?? 0;
  const high = Math.max(ticks.at(-1) ?? 1, numbers.length ? top : 1);

  // Scales: from data to pixels. y is flipped because SVG counts from the top.
  const plotWidth = Math.max(width - MARGIN.left - MARGIN.right, 1);
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const slot = plotWidth / Math.max(starts.length, 1);
  const x = (i: number) => MARGIN.left + (i + 0.5) * slot;
  const y = (v: number) => MARGIN.top + (1 - (v - low) / (high - low || 1)) * plotHeight;

  function onPointerMove(event: PointerEvent<SVGSVGElement>) {
    const px = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const i = Math.floor((px - MARGIN.left) / slot);
    onHover(Math.min(Math.max(i, 0), starts.length - 1));
  }

  function onKeyDown(event: KeyboardEvent) {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (move === undefined) return;
    event.preventDefault();
    onHover(Math.min(Math.max((hover ?? starts.length) + move, 0), starts.length - 1));
  }

  const active = hover !== null && hover < starts.length ? hover : null;
  const labelEvery = Math.ceil(56 / (slot * (props.tick / window))); // skip labels on narrow screens
  const seconds = window < 60; // short windows need seconds in their times
  const legend = series.length > 1 || band || reference;

  return (
    <section className="card chart">
      <h2>{title}</h2>
      <p className="muted">{subtitle}</p>
      {legend && (
        <ul className="legend">
          {series.map((s) => (
            <li key={s.name}>
              <span className="line-key" style={{ background: s.color }} />
              {s.name}
            </li>
          ))}
          {band && (
            <li>
              <span className="band-key" style={{ background: band.color }} />
              {band.name}
            </li>
          )}
          {reference && (
            <li>
              <span className="reference-key" />
              {reference.name}
            </li>
          )}
        </ul>
      )}
      <div className="plot" ref={box}>
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          aria-label={`${title}. ${subtitle}. Use the arrow keys to read values.`}
          tabIndex={0}
          onPointerMove={onPointerMove}
          onPointerLeave={() => onHover(null)}
          onKeyDown={onKeyDown}
          onBlur={() => onHover(null)}
        >
          {ticks.map((t) => (
            <g key={t}>
              <line
                className={t === low ? "baseline" : "grid"}
                x1={MARGIN.left}
                x2={width - MARGIN.right}
                y1={y(t)}
                y2={y(t)}
              />
              <text x={MARGIN.left - 8} y={y(t)} dy="0.32em" textAnchor="end">
                {props.axisFormat(t)}
              </text>
            </g>
          ))}
          {timeTicks(starts, window, props.tick)
            .filter((_, k) => k % labelEvery === 0)
            .map((i) => (
              <text key={i} x={x(i) - slot / 2} y={HEIGHT - 6} textAnchor="middle">
                {props.tick >= 86_400 ? day(starts[i]!) : clock(starts[i]!, seconds)}
              </text>
            ))}

          {active !== null && (
            <line className="crosshair" x1={x(active)} x2={x(active)} y1={MARGIN.top} y2={y(low)} />
          )}
          {band && <path d={bandPath(band.low, band.high, x, y)} fill={band.color} opacity={0.14} />}
          {reference && (
            <line
              className="reference"
              x1={MARGIN.left}
              x2={width - MARGIN.right}
              y1={y(reference.value)}
              y2={y(reference.value)}
            />
          )}
          {series.map((s) =>
            bars ? (
              <g key={s.name} fill={s.color}>
                {s.values.map((v, i) =>
                  v ? <path key={i} d={barPath(x(i), y(v), y(0), Math.min(slot - 2, 24))} /> : null,
                )}
              </g>
            ) : (
              <g key={s.name}>
                <path className="line" d={linePath(s.values, x, y)} stroke={s.color} />
                {s.values.map((v, i) =>
                  v !== null && (i === active || isAlone(s.values, i)) ? (
                    <circle key={i} className="dot" cx={x(i)} cy={y(v)} r={4} fill={s.color} />
                  ) : null,
                )}
              </g>
            ),
          )}
        </svg>
        {numbers.length === 0 && <p className="no-data">No data in this period</p>}
        {active !== null && (
          <div
            className="tooltip"
            role="status"
            style={
              x(active) < width / 2 ? { left: x(active) + 10 } : { right: width - x(active) + 10 }
            }
          >
            <div className="muted">
              {dayAndTime(starts[active]!, seconds)}–{clock(starts[active]! + window, seconds)}
              {starts[active]! + window > props.now && " (so far)"}
            </div>
            {series.map((s) => (
              <div key={s.name}>
                <span className="line-key" style={{ background: s.color }} />
                <strong>{format(s.values[active] ?? null)}</strong> {s.name}
              </div>
            ))}
            {band && band.low[active] !== null && (
              <div className="muted">
                {band.name}: {format(band.low[active] ?? null)} to {format(band.high[active] ?? null)}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

/** The current width of an element, so the chart can be drawn in real pixels. */
function useWidth() {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);
  return [box, width] as const;
}

type Scale = (value: number) => number;

/** "M" starts a line, "L" continues it. A missing value ends the line, so gaps stay visible. */
export function linePath(values: (number | null)[], x: Scale, y: Scale): string {
  let drawing = false;
  let path = "";
  values.forEach((v, i) => {
    if (v !== null) path += `${drawing ? "L" : "M"}${x(i)},${y(v)}`;
    drawing = v !== null;
  });
  return path;
}

/** One closed shape per stretch without gaps: along the top, then back along the bottom. */
function bandPath(low: (number | null)[], high: (number | null)[], x: Scale, y: Scale): string {
  let path = "";
  let run: number[] = [];
  for (let i = 0; i <= low.length; i++) {
    if (low[i] != null && high[i] != null) run.push(i);
    else if (run.length) {
      const upper = run.map((k) => `${x(k)},${y(high[k]!)}`);
      const lower = run.map((k) => `${x(k)},${y(low[k]!)}`).reverse();
      path += `M${[...upper, ...lower].join("L")}Z`;
      run = [];
    }
  }
  return path;
}

/** A bar with a rounded top and a flat bottom. */
function barPath(center: number, top: number, bottom: number, width: number): string {
  const w = Math.max(width, 1);
  const r = Math.min(4, w / 2, bottom - top);
  const left = center - w / 2;
  return (
    `M${left},${bottom}V${top + r}Q${left},${top} ${left + r},${top}` +
    `H${left + w - r}Q${left + w},${top} ${left + w},${top + r}V${bottom}Z`
  );
}

/** A value between two gaps has no line to belong to, so it needs a dot to be seen. */
const isAlone = (values: (number | null)[], i: number) =>
  (values[i - 1] ?? null) === null && (values[i + 1] ?? null) === null;
