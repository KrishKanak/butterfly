/**
 * Display formatting for the Results page. Mirrors replay/expected.py (written separately, so the
 * numbers-match check compares two implementations): round half up on the exact binary value
 * (Number.prototype.toFixed), "+" or the minus sign U+2212 for signed values, no sign when a value
 * rounds to zero, thousands separators for counts. Decimals come from results.json "display".
 */

export const MINUS = "−";

export function fixed(x: number, d: number): string {
  return x.toFixed(d);
}

export function signed(x: number, d: number, prefix = "", suffix = ""): string {
  const body = Math.abs(x).toFixed(d);
  if (Number(body) === 0) return `${prefix}${body}${suffix}`;
  return `${x > 0 ? "+" : MINUS}${prefix}${body}${suffix}`;
}

export function interval(lo: string, hi: string): string {
  return `[${lo}, ${hi}]`;
}

export function count(n: number): string {
  return n.toLocaleString("en-US");
}

export function wtl(w: number, t: number, l: number): string {
  return `${String(w)} / ${String(t)} / ${String(l)}`;
}

export function pct(x: number, d: number): string {
  return `${(100 * x).toFixed(d)}%`;
}

export function usd(x: number, d: number): string {
  return `$${x.toFixed(d)}`;
}

/** Signed millions of dollars, e.g. "+$0.90M". */
export function musd(x: number, d: number): string {
  return signed(x / 1e6, d, "$", "M");
}

/** A data-testid: parts joined by "-", with "+" spelled "plus". */
export function tid(...parts: (string | number)[]): string {
  return parts.map(String).join("-").replaceAll("+", "plus");
}

export function familyName(f: string): string {
  return f.replaceAll("_", " ");
}

export const DASH = "\u2014";

export function latency(x: number | null, d: number): string {
  return x === null ? DASH : `${x.toFixed(d)} s`;
}

export function toolText(name: string, ok: boolean, errorCode: string | null, charged: number): string {
  const text = ok ? name : `${name} (error: ${errorCode ?? ""})`;
  return charged ? `${text} \u00b7 ${count(charged)} rollouts` : text;
}

export function tokens(inp: number, out: number, cached: number): string {
  return `${count(inp)} in \u00b7 ${count(out)} out \u00b7 ${count(cached)} cached`;
}

/** An action as a short readable phrase, e.g. "set_restriction level=3". */
export function actionText(a: Record<string, unknown>): string {
  const { kind, ...rest } = a;
  const args = Object.entries(rest).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`);
  return [String(kind), ...args].join(" ");
}

/** Fixed decimals with thousands separators, e.g. "12,000.0" (mirrors replay/expected.py). */
export function grouped(x: number, d: number): string {
  const [int = "", frac] = x.toFixed(d).split(".");
  const neg = int.startsWith("-");
  const body = (neg ? int.slice(1) : int).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${neg ? "-" : ""}${body}${frac === undefined ? "" : `.${frac}`}`;
}

/** Left-to-right sum (the expected text in Python sums in the same order). */
export function seqsum(xs: readonly number[]): number {
  return xs.reduce((s, x) => s + x, 0);
}

export function nice(name: string): string {
  return name.replaceAll("_", " ");
}
