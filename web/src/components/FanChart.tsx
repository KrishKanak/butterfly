export interface FanData {
  /** p10 / median / p90 per day, from the decision day; null when the plan has ≤ 2 samples. */
  band: { lo: number[]; mid: number[]; hi: number[] } | null;
  /** Hypothetical example paths (all samples when band is null). */
  examples: number[][];
  /** What actually happened, same days. */
  actual: number[];
}

const W = 300;
const H = 150;
const LEFT = 44;
const RIGHT = 8;
const TOP = 8;
const BOTTOM = 22;

function niceStep(x: number): number {
  const p = 10 ** Math.floor(Math.log10(x));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= x) ?? 10 * p;
}

const tickText = (t: number) => (t >= 1e6 ? `${String(t / 1e6)}M` : t >= 1e3 ? `${String(t / 1e3)}k` : String(t));

/**
 * One candidate plan's hypothetical futures as a fan (p10–p90 band, dashed median) against the
 * actual history (solid, neutral ink). All fans of a decision share ``yMax`` so they compare.
 */
export function FanChart({
  title, chosen, first, data, yMax, day, onDay,
}: {
  title: string;
  chosen: boolean;
  first: number;
  data: FanData;
  yMax: number;
  day: number;
  onDay: (d: number) => void;
}) {
  const n = data.actual.length;
  const step = niceStep(Math.max(yMax, 1e-9) / 3);
  const ymax = Math.max(Math.ceil(yMax / step) * step, step);
  const x = (i: number) => LEFT + (i / Math.max(n - 1, 1)) * (W - LEFT - RIGHT);
  const y = (v: number) => TOP + (1 - v / ymax) * (H - TOP - BOTTOM);
  const line = (vs: number[]) => vs.map((v, i) => `${i === 0 ? "M" : "L"}${String(x(i))},${String(y(v))}`).join("");
  const area = (lo: number[], hi: number[]) =>
    `${line(hi)}${lo.map((_, j) => { const i = lo.length - 1 - j; return `L${String(x(i))},${String(y(lo[i] ?? 0))}`; }).join("")}Z`;
  const yTicks = Array.from({ length: Math.round(ymax / step) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
  const lastDay = first + n - 1;
  const xTicks = [first, Math.round((first + lastDay) / 2), lastDay];
  const colw = (W - LEFT - RIGHT) / Math.max(n - 1, 1);
  return (
    <figure className={chosen ? "fan fan-chosen" : "fan"}>
      <figcaption>
        <code>{title}</code> {chosen && <span className="tag tag-prereg">chosen</span>}
      </figcaption>
      <svg viewBox={`0 0 ${String(W)} ${String(H)}`} role="img" aria-label={`${title}: hypothetical futures against the actual history; values in the readout table`}>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(t)} y2={y(t)} />
            <text className="tick" x={LEFT - 4} y={y(t) + 4} textAnchor="end">{tickText(t)}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="tick" x={x(t - first)} y={H - 4} textAnchor="middle">{t}</text>
        ))}
        {data.band && <path className="band" d={area(data.band.lo, data.band.hi)} />}
        {data.band && <path className="median" d={line(data.band.mid)} />}
        {data.examples.map((ex, i) => <path key={i} className={data.band ? "example" : "example example-only"} d={line(ex)} />)}
        <path className="actual" d={line(data.actual)} />
        <line className="crosshair" x1={x(day - first)} x2={x(day - first)} y1={TOP} y2={H - BOTTOM} />
        {data.actual.map((_, i) => (
          <rect
            key={i}
            className="hit"
            x={x(i) - colw / 2}
            y={TOP}
            width={colw}
            height={H - TOP - BOTTOM}
            onMouseEnter={() => { onDay(first + i); }}
          />
        ))}
      </svg>
    </figure>
  );
}
