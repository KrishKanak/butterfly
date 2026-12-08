import { useState } from "react";

export interface IntervalRow {
  key: string;
  label: string;
  diff: number;
  lo: number;
  hi: number;
  text: string; // formatted "diff [lo, hi]" for the tooltip
}

/** A step of 1, 2 or 5 times a power of ten, at least x (axis ticks only). */
function niceStep(x: number): number {
  const p = 10 ** Math.floor(Math.log10(x));
  return ([1, 2, 5, 10].map((m) => m * p).find((s) => s >= x) ?? 10 * p);
}

const W = 560;
const ROW = 28;
const LEFT = 150;
const RIGHT = 20;
const TOP = 8;
const AXIS = 26;

/**
 * Point estimates with 95% intervals on one shared axis, with a zero line. One series (one colour);
 * values are shown in the table beside it, so the plot carries no numbers except its axis.
 */
export function IntervalPlot({ rows, title, axisLabel }: { rows: IntervalRow[]; title: string; axisLabel: string }) {
  const [hover, setHover] = useState<IntervalRow | null>(null);
  const raw = Math.max(...rows.flatMap((r) => [Math.abs(r.lo), Math.abs(r.hi)]), 1e-9);
  const step = niceStep(raw / 2);
  const extent = Math.ceil(raw / step) * step;
  const x = (v: number) => LEFT + ((v + extent) / (2 * extent)) * (W - LEFT - RIGHT);
  const h = TOP + rows.length * ROW + AXIS;
  const n = Math.round(extent / step);
  const ticks = Array.from({ length: 2 * n + 1 }, (_, i) => Number(((i - n) * step).toPrecision(6)));
  return (
    <figure className="plot">
      <svg viewBox={`0 0 ${String(W)} ${String(h)}`} role="img" aria-label={title}>
        <title>{title}</title>
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? "zero" : "grid"} x1={x(t)} x2={x(t)} y1={TOP} y2={h - AXIS} />
            <text className="tick" x={x(t)} y={h - AXIS + 14} textAnchor="middle">
              {t > 0 ? `+${String(t)}` : t < 0 ? `−${String(Math.abs(t))}` : "0"}
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = TOP + i * ROW + ROW / 2;
          return (
            <g
              key={r.key}
              className={hover?.key === r.key ? "row active" : "row"}
              onMouseEnter={() => { setHover(r); }}
              onMouseLeave={() => { setHover(null); }}
            >
              <rect className="hit" x={0} y={y - ROW / 2} width={W} height={ROW} />
              <text className="rowlabel" x={LEFT - 10} y={y + 4} textAnchor="end">{r.label}</text>
              <line className="ci" x1={x(r.lo)} x2={x(r.hi)} y1={y} y2={y} />
              <circle className="dot" cx={x(r.diff)} cy={y} r={5} />
              <title>{`${r.label}: ${r.text}`}</title>
            </g>
          );
        })}
      </svg>
      <figcaption>
        <span className="axislabel">{axisLabel}</span>
        <span className="tooltip" aria-live="polite">{hover ? `${hover.label}: ${hover.text}` : "Hover a row for its estimate and interval; the table below lists every value."}</span>
      </figcaption>
    </figure>
  );
}
