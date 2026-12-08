import { useState } from "react";
import type React from "react";

export interface DaySeries {
  key: string;
  label: string;
  values: readonly number[];
  /** "main": the blue series; "reference": a neutral dashed line (e.g. demand to compare against). */
  kind: "main" | "reference";
  /** Draw as a step (levels that hold for a whole day) instead of a line. */
  step?: boolean;
}

/** A step of 1, 2 or 5 times a power of ten, at least x (axis ticks only). */
function niceStep(x: number): number {
  const p = 10 ** Math.floor(Math.log10(x));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= x) ?? 10 * p;
}

const W = 640;
const H = 190;
const LEFT = 56;
const RIGHT = 12;
const TOP = 10;
const BOTTOM = 24;

/**
 * One measure over the days of the episode (one y-axis). At most one blue series plus one neutral
 * reference line, so identity never depends on colour; markers flag days (decisions, alerts).
 * The hover text for each day comes from ``tooltip`` (the same formatter the day table uses).
 */
export function DayChart({
  title, unit, series, yMax, refLine, markers, tooltip, testid,
}: {
  title: string;
  unit: string;
  series: DaySeries[];
  yMax?: number;
  refLine?: { value: number; label: string };
  markers?: { day: number; label: string }[];
  tooltip: (day: number) => string;
  testid: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const n = Math.max(...series.map((s) => s.values.length));
  const top = Math.max(yMax ?? 0, refLine?.value ?? 0, ...series.flatMap((s) => s.values), 1e-9);
  const step = niceStep(top / 4);
  const ymax = Math.ceil(top / step) * step;
  const x = (d: number) => LEFT + (d / Math.max(n - 1, 1)) * (W - LEFT - RIGHT);
  const y = (v: number) => TOP + (1 - v / ymax) * (H - TOP - BOTTOM);
  const yTicks = Array.from({ length: Math.round(ymax / step) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
  const xTicks = Array.from({ length: Math.floor((n - 1) / 10) + 1 }, (_, i) => i * 10);
  const path = (s: DaySeries) =>
    s.values
      .map((v, d) => (s.step && d > 0 ? `H${String(x(d))}V${String(y(v))}` : `${d === 0 ? "M" : "L"}${String(x(d))},${String(y(v))}`))
      .join("");
  const colw = (W - LEFT - RIGHT) / Math.max(n - 1, 1);
  const tickText = (t: number) => (t >= 1e6 ? `${String(t / 1e6)}M` : t >= 1e3 ? `${String(t / 1e3)}k` : String(t));
  // Keyboard: focus the chart, then arrow keys move the day (Home/End jump to the ends).
  const onKey = (ev: React.KeyboardEvent) => {
    const cur = hover ?? 0;
    const next = { ArrowRight: cur + 1, ArrowLeft: cur - 1, Home: 0, End: n - 1 }[ev.key];
    if (next === undefined) return;
    ev.preventDefault();
    setHover(Math.min(n - 1, Math.max(0, next)));
  };
  return (
    <figure className="plot daychart" data-testid={testid}>
      <figcaption className="chart-title">
        {title} <span className="small">({unit})</span>
        {series.length > 1 && (
          <span className="legend">
            {series.map((s) => (
              <span key={s.key} className={`key key-${s.kind}`}>{s.label}</span>
            ))}
          </span>
        )}
      </figcaption>
      <svg
        viewBox={`0 0 ${String(W)} ${String(H)}`}
        role="img"
        tabIndex={0}
        aria-label={`${title}. Focus and use the arrow keys to read each day; all values are also in the day table below.`}
        onKeyDown={onKey}
        onFocus={() => { setHover((h) => h ?? 0); }}
        onBlur={() => { setHover(null); }}
      >
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(t)} y2={y(t)} />
            <text className="tick" x={LEFT - 6} y={y(t) + 4} textAnchor="end">{tickText(t)}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="tick" x={x(t)} y={H - 6} textAnchor="middle">{t}</text>
        ))}
        {refLine && (
          <g>
            <line className="refline" x1={LEFT} x2={W - RIGHT} y1={y(refLine.value)} y2={y(refLine.value)} />
            <text className="tick" x={W - RIGHT} y={y(refLine.value) - 4} textAnchor="end">{refLine.label}</text>
          </g>
        )}
        {(markers ?? []).map((m, i) => (
          <line key={i} className="marker" x1={x(m.day)} x2={x(m.day)} y1={H - BOTTOM} y2={H - BOTTOM + 5}>
            <title>{m.label}</title>
          </line>
        ))}
        {series.map((s) => (
          <path key={s.key} className={s.kind === "main" ? "series" : "reference"} d={path(s)} />
        ))}
        {hover !== null && <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={TOP} y2={H - BOTTOM} />}
        {Array.from({ length: n }, (_, d) => (
          <rect
            key={d}
            className="hit"
            data-day={d}
            x={x(d) - colw / 2}
            y={TOP}
            width={colw}
            height={H - TOP - BOTTOM}
            onMouseEnter={() => { setHover(d); }}
            onMouseLeave={() => { setHover(null); }}
          />
        ))}
      </svg>
      <p className="tooltip" aria-live="polite" data-testid={`${testid}-tooltip`}>
        {hover === null ? "Hover the chart, or focus it and use the arrow keys, for a day's values." : tooltip(hover)}
      </p>
    </figure>
  );
}
