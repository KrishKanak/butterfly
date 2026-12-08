import type { ActualDay } from "../lib/data";
import { nice } from "../lib/format";

const W = 440;
const H = 300;

/**
 * A schematic of the city water system on one day of the actual history: the reservoir (fill =
 * storage / capacity), inflow and imports into it, the main pipe (marked once a pipe failure has
 * happened) and the districts (fill = share of their demand supplied, ⚠ when essential demand
 * went unmet). Shapes only; the numbers are in the panel beside it.
 */
export function CityMap({
  day, capacity, maxInflow, maxImport, districts, failedOn, label,
}: {
  day: ActualDay;
  capacity: number;
  maxInflow: number;
  maxImport: number;
  districts: string[];
  failedOn: number | null;
  label: string;
}) {
  const tank = { x: 60, y: 70, w: 96, h: 170 };
  const level = Math.max(0, Math.min(1, day.storage_ml / capacity));
  const inflowW = maxInflow > 0 ? 2 + 10 * (day.inflow_ml / maxInflow) : 2;
  const importW = maxImport > 0 && day.import_received_ml > 0 ? 2 + 10 * (day.import_received_ml / maxImport) : 0;
  const junction = { x: 216, y: tank.y + tank.h / 2 };
  const failed = failedOn !== null;
  const rowH = 54;
  const top = 34;
  return (
    <svg viewBox={`0 0 ${String(W)} ${String(H)}`} className="citymap" role="img" aria-label={label}>
      {/* restriction */}
      <g className="restriction">
        <text x={W - 12} y={18} textAnchor="end" className="map-label">restriction</text>
        {[1, 2, 3].map((lv) => (
          <circle key={lv} cx={W - 150 + lv * 14} cy={13} r={5} className={day.restriction >= lv ? "dot-on" : "dot-off"} />
        ))}
      </g>
      {/* inflow */}
      <line className="flow" x1={tank.x + tank.w / 2} y1={8} x2={tank.x + tank.w / 2} y2={tank.y - 4} strokeWidth={inflowW} />
      <text className="map-label" x={tank.x + tank.w / 2 + 10} y={30}>inflow</text>
      {/* reservoir */}
      <rect className="tank" x={tank.x} y={tank.y} width={tank.w} height={tank.h} rx={6} />
      <rect className="water" x={tank.x + 2} y={tank.y + tank.h - (tank.h - 4) * level - 2} width={tank.w - 4} height={(tank.h - 4) * level} rx={4} />
      <text className="map-label" x={tank.x + tank.w / 2} y={tank.y + tank.h + 16} textAnchor="middle">reservoir</text>
      {/* import */}
      {importW > 0 && (
        <g>
          <line className="flow import" x1={6} y1={tank.y + tank.h - 24} x2={tank.x - 4} y2={tank.y + tank.h - 24} strokeWidth={importW} />
          <text className="map-label" x={6} y={tank.y + tank.h - 36}>import</text>
        </g>
      )}
      {/* main pipe */}
      <line className={failed ? "pipe pipe-failed" : "pipe"} x1={tank.x + tank.w} y1={junction.y} x2={junction.x} y2={junction.y} />
      {failed && (
        <g>
          <text className="map-alert" x={(tank.x + tank.w + junction.x) / 2} y={junction.y - 10} textAnchor="middle">⚠ failure</text>
        </g>
      )}
      {/* districts */}
      {districts.map((dist, i) => {
        const y = top + i * (rowH + 10);
        const dem = (day.demand_essential_ml[i] ?? 0) + (day.demand_discretionary_ml[i] ?? 0);
        const srv = (day.served_essential_ml[i] ?? 0) + (day.served_discretionary_ml[i] ?? 0);
        const share = dem > 0 ? Math.max(0, Math.min(1, srv / dem)) : 0;
        const shortfall = (day.served_essential_ml[i] ?? 0) < (day.demand_essential_ml[i] ?? 0) - 1e-9;
        const bx = 272;
        const bw = 156;
        return (
          <g key={dist}>
            <line className="pipe branch" x1={junction.x} y1={junction.y} x2={bx} y2={y + rowH / 2} />
            <rect className="district" x={bx} y={y} width={bw} height={rowH} rx={6} />
            <rect className="supplied" x={bx + 2} y={y + rowH - 12} width={(bw - 4) * share} height={10} rx={3} />
            <text className="map-label" x={bx + 8} y={y + 18}>{nice(dist)}</text>
            {shortfall && <text className="map-alert" x={bx + 8} y={y + 36}>⚠ essential short</text>}
          </g>
        );
      })}
    </svg>
  );
}
