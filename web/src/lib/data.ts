/** Types of the files the site reads (replay/bundle.py, replay/web.py) and their loaders. */

/** A number (or label) copied from a result file; src = "<source>#<JSON pointer>". */
export interface Leaf<T = number> {
  v: T;
  src?: string;
  derived?: string;
  from?: string[];
}

export interface Comparison {
  n: Leaf;
  mean_diff: Leaf;
  ci_low: Leaf;
  ci_high: Leaf;
  wins: Leaf;
  ties: Leaf;
  losses: Leaf;
  mean_raw_diff: Leaf;
}

export interface Display {
  diff_decimals: number;
  norm_decimals: number;
  p_decimals: number;
  usd_decimals: number;
  pct_decimals: number;
  seconds_decimals: number;
  score_decimals: number;
  ml_decimals: number;
  world_usd_decimals: number;
  satisfaction_decimals: number;
  world_pct_decimals: number;
  factor_decimals: number;
  fan_plans: number;
  race_ms_per_day: number;
}

export interface Rate {
  arm: Leaf<string>;
  variant: Leaf<string>;
  family: Leaf<string>;
  episodes: Leaf;
  fallback_rate: Leaf;
  calls_per_episode: Leaf;
  wall_s_per_episode: Leaf;
  cost_usd_per_episode: Leaf;
}

export interface Hypothesis {
  hypothesis: Leaf<string>;
  number: Leaf;
  level: Leaf<string>;
  family: Leaf<string>;
  x: Leaf<string>;
  y: Leaf<string>;
  pairs: Leaf;
  mean_diff: Leaf;
  ci_low: Leaf;
  ci_high: Leaf;
  p_one_sided: Leaf;
  holm_adjusted_p: Leaf;
  supported: Leaf<boolean>;
  x_wins: Leaf;
  ties: Leaf;
  x_losses: Leaf;
}

export interface FamilyRow {
  pairs: Leaf;
  D_vs_C: Comparison;
  normalized_mean: Record<string, Leaf>;
}

export interface LevelBlock {
  seed_set: Leaf<string>;
  mismatch: Leaf<string>;
  overall: Comparison;
  per_family: Record<string, { D_vs_C: Comparison; normalized_mean: Record<string, Leaf> }>;
}

export interface SecondaryComparison {
  id: Leaf<string>;
  question: Leaf<string>;
  x: { variant: Leaf<string>; arm: Leaf<string> };
  y: { variant: Leaf<string>; arm: Leaf<string> };
  x_fallback_decisions: Leaf;
  x_decisions: Leaf;
  y_fallback_decisions: Leaf | null;
  y_decisions: Leaf | null;
  overall: Comparison;
}

export interface Bundle {
  bundle_version: 1;
  fixture: boolean;
  display: Display;
  /** Readable text per replan trigger code (from world config). */
  triggers: Record<string, string>;
  notes: Record<string, string>;
  primary: {
    seed_set: Leaf<string>;
    arm: Leaf<string>;
    mismatch: Leaf<string>;
    rollout_budget: Leaf;
    overall: Comparison;
    sensitivity_without_timed_out: Comparison | null;
    per_family: Record<string, FamilyRow>;
  };
  confirm: {
    seed_set: Leaf<string>;
    alpha: Leaf;
    hypotheses: Hypothesis[];
    M1: Record<string, { pairs: Leaf; mean_spend_diff_usd: Leaf; ci_low_usd: Leaf; ci_high_usd: Leaf; d_spends_more: Leaf<boolean> }>;
    M2: Record<string, { mean_restriction_before_surge: Record<string, Leaf>; order_aplus_gt_c_gt_d: Leaf<boolean> }>;
    d_fallback_decisions: Record<string, Leaf>;
    M3: Record<string, { pairs: Leaf; c_wins: Leaf; d_wins: Leaf; ties: Leaf; p_one_sided: Leaf }>;
  };
  secondary: { label: Leaf<string>; comparisons: SecondaryComparison[]; llm_rates: Rate[] };
  levels: Record<string, LevelBlock>;
  spend: { run_id: Leaf<string>; ledger_total_usd: Leaf; unconfirmed_usd: Leaf; billed_usd: Leaf }[];
}

export interface IndexEntry {
  file: string;
  variant: string;
  family: string;
  seed: number;
  roles: string[];
  bytes: number;
  gzip_bytes: number;
}

export interface EpisodeIndex {
  run_id: string;
  arm: string;
  mismatch: string;
  selection: string;
  episodes: IndexEntry[];
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${String(res.status)}`);
  return (await res.json()) as T;
}

export const loadBundle = (): Promise<Bundle> => getJson<Bundle>("data/results.json");

/**
 * The exported episode list, or null when nothing has been exported (e.g. in CI): HTTP 404, or
 * the static server's HTML fallback page instead of JSON. Any other failure is an error.
 */
export async function loadIndex(): Promise<EpisodeIndex | null> {
  const res = await fetch("data/index.json");
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`data/index.json: HTTP ${String(res.status)}`);
  if (!(res.headers.get("content-type") ?? "").includes("json")) return null;
  return (await res.json()) as EpisodeIndex;
}

// ----------------------------------------------------------------------------- episode files

export interface ToolCall { name: string; ok: boolean; error_code: string | null; rollouts_charged: number }
export interface ModelCall {
  stage: string; valid: boolean; error: string | null; input_tokens: number; output_tokens: number;
  cache_read_tokens: number; cache_write_tokens: number; latency_s: number | null; cost_usd: number;
  stop_reason: string | null;
}
export interface Message { role: "user" | "assistant"; content: string }
export interface AgentDecision {
  day: number; source: "llm" | "fallback"; plan_id: string | null; rationale: string | null;
  evidence: string[]; retries: number; fallback_reason: string | null; rollouts_used: number;
  rollout_budget: number; tool_calls: ToolCall[]; model_calls: ModelCall[]; transcript: Message[];
}
export interface Band { lo: number[]; mid: number[]; hi: number[] }
export interface WebSample {
  sample_index: number; score: number; storage_ml: number[]; unmet_essential_ml: number[];
  spend_usd: number[]; handover_day: number | null;
}
export interface WebCandidate {
  plan_id: string; chosen: boolean; n_samples: number; mean_score: number; p10_score: number;
  p90_score: number; first_day: number;
  /** null when the plan has no more samples than examples (the examples are then all of them). */
  bands: { storage_ml: Band; unmet_essential_ml: Band; spend_usd: Band } | null;
  examples: WebSample[];
}
export interface WebDecision {
  day: number; reason: string; actions: Record<string, unknown>[]; outcomes: string[];
  gate_accepted: boolean; chosen_plan_id: string | null; rollouts_used: number; candidates: WebCandidate[];
}
export interface EpisodeMeta {
  run_id: string; variant: string; arm: string; family: string; mismatch: string; seed: number;
  rollout_budget: number; raw_score: number; run_git_commit: string | null; exporter_git_commit: string | null;
  terms: Record<string, number>;
  capacity_ml: number; initial_budget_usd: number; district_ids: string[]; repair_ids: string[]; episode_days: number;
}
export interface ActualDay {
  day: number; storage_ml: number; observed_storage_ml: number; inflow_ml: number;
  demand_essential_ml: number[]; demand_discretionary_ml: number[];
  served_essential_ml: number[]; served_discretionary_ml: number[];
  unmet_essential_ml: number; unmet_discretionary_ml: number; curtailed_discretionary_ml: number;
  import_received_ml: number; restriction: number; satisfaction: number; budget_usd: number;
  spend_usd: number; failure_event: boolean; repairs_completed: string[];
}
export interface Alert { day: number; kind: string; message: string }
export interface HiddenTruth {
  notice: string;
  mismatch: { level: string; leakage_error: number; elasticity_error: number; forecast_bias: number; repair_delay_days: number[] };
  surge: { start_day: number; duration_days: number; multiplier: number } | null;
  failure: { day: number; leakage_increase: number; q_max_factor: number } | null;
}
export interface WebEpisode {
  replay_version: 1; web_version: 1; meta: EpisodeMeta; decisions: WebDecision[];
  actual: { days: ActualDay[]; alerts: Alert[] };
  hidden_truth: HiddenTruth;
  agent: { model: string; prompt_version: string; system_prompt: string | null; decisions: AgentDecision[] } | null;
}

export async function loadEpisode(file: string): Promise<WebEpisode> {
  const res = await fetch(`data/${file}`);
  if (!res.ok) throw new Error(`data/${file}: HTTP ${String(res.status)}`);
  return (await res.json()) as WebEpisode;
}
