"""Typed, validated configuration for the simulator (SPEC.md §5, §6).

Every tunable number lives in ``config/*.yaml``; these models reject unknown keys and
physically impossible values at load time so the engine never has to re-check them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
LITRES_PER_ML = 1_000_000.0
EMERGENCY_REPAIR_ID = "emergency_main"


class StrictModel(BaseModel):
    """Base for config models: immutable, no unknown keys, finite floats."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# --------------------------------------------------------------------------- world


class FloatRange(StrictModel):
    low: float
    high: float

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, value: Any) -> Any:
        if isinstance(value, list | tuple):
            pair: list[Any] | tuple[Any, ...] = value  # pyright: ignore[reportUnknownVariableType]
            if len(pair) != 2:
                raise ValueError("range must be [low, high]")
            return {"low": pair[0], "high": pair[1]}
        return value

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError("range low must be <= high")
        return self


class IntRange(FloatRange):
    low: int  # pyright: ignore[reportIncompatibleVariableOverride]
    high: int  # pyright: ignore[reportIncompatibleVariableOverride]


class ReservoirConfig(StrictModel):
    capacity_ml: float = Field(gt=0)


class NetworkConfig(StrictModel):
    q_max_ml_per_day: float = Field(gt=0)
    leakage_frac: float = Field(ge=0, lt=1)
    leakage_min_frac: float = Field(ge=0, lt=1)
    leakage_max_frac: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.leakage_min_frac <= self.leakage_frac <= self.leakage_max_frac:
            raise ValueError("require leakage_min_frac <= leakage_frac <= leakage_max_frac")
        return self


class AR1Config(StrictModel):
    ar1_phi: float = Field(ge=0, lt=1)
    sigma: float = Field(ge=0)


class DemandConfig(StrictModel):
    restriction_elasticity: float = Field(ge=0, le=1)
    noise: AR1Config


class DistrictConfig(StrictModel):
    id: str = Field(min_length=1)
    population: int = Field(gt=0)
    essential_lpcd: float = Field(ge=0)
    discretionary_lpcd: float = Field(ge=0)
    priority: float = Field(gt=0)

    @property
    def essential_ml_per_day(self) -> float:
        return self.population * self.essential_lpcd / LITRES_PER_ML

    @property
    def discretionary_ml_per_day(self) -> float:
        return self.population * self.discretionary_lpcd / LITRES_PER_ML


class RepairConfig(StrictModel):
    id: str = Field(min_length=1)
    leakage_reduction: float = Field(gt=0, lt=1)
    cost_usd: float = Field(ge=0)
    duration_days: int = Field(ge=1)


class ImportConfig(StrictModel):
    cost_usd_per_ml: float = Field(ge=0)
    order_fee_usd: float = Field(ge=0)
    lead_time_days: int = Field(ge=0)
    max_ml_per_day: float = Field(gt=0)
    max_days: int = Field(ge=1)
    delivery_point: Literal["reservoir", "district"]
    district_max_ml_per_day: float = Field(gt=0)

    def effective_max_ml_per_day(
        self, delivery_point: Literal["reservoir", "district"] | None = None
    ) -> float:
        """Combined arrival cap for ``delivery_point`` (default: the configured one)."""
        if (delivery_point or self.delivery_point) == "district":
            return min(self.max_ml_per_day, self.district_max_ml_per_day)
        return self.max_ml_per_day


class BudgetConfig(StrictModel):
    initial_usd: float = Field(ge=0)


class SatisfactionConfig(StrictModel):
    initial: float = Field(ge=0, le=1)
    rate_per_day: float = Field(gt=0, le=1)
    restriction_penalty_per_level: float = Field(ge=0)
    unmet_essential_weight: float = Field(ge=0)
    unmet_discretionary_weight: float = Field(ge=0)


class ObservationNoiseConfig(StrictModel):
    delivery_sigma: float = Field(ge=0, le=1)
    inflow_sigma: float = Field(ge=0, le=1)


class EmergencyRepairConfig(StrictModel):
    cost_usd: float = Field(ge=0)
    duration_days: int = Field(ge=1)


class ForecastHazardsConfig(StrictModel):
    """Public hazard model shared by every family (never per-family, so it cannot leak it)."""

    pipe_failure_daily_prob: float = Field(ge=0, le=1)
    surge_onset_daily_prob: float = Field(ge=0, le=1)
    failure_leakage_increase: FloatRange
    failure_q_max_factor: FloatRange
    surge_multiplier: FloatRange
    surge_duration_days: IntRange

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if self.failure_leakage_increase.low < 0 or self.surge_duration_days.low < 1:
            raise ValueError("hazard sizes must be non-negative and durations >= 1")
        if not (self.failure_q_max_factor.low > 0 and self.failure_q_max_factor.high <= 1):
            raise ValueError("failure_q_max_factor must lie in (0, 1]")
        if self.surge_multiplier.low <= 0:
            raise ValueError("surge_multiplier must be positive")
        return self


class ForecastConfig(StrictModel):
    inflow_prior_mean_ml_per_day: float = Field(gt=0)
    inflow_prior_weight_days: float = Field(ge=0)
    demand_anomaly_decay: float = Field(ge=0, lt=1)
    hazards: ForecastHazardsConfig


class WorldConfig(StrictModel):
    episode_days: int = Field(ge=1)
    planning_horizon_days: int = Field(ge=1)
    replan_every_days: int = Field(ge=1)
    replan_storage_frac: float = Field(gt=0, lt=1)
    replan_storage_rearm_frac: float = Field(gt=0, lt=1)
    severe_shortage_storage_frac: float = Field(gt=0, lt=1)
    reservoir: ReservoirConfig
    network: NetworkConfig
    demand: DemandConfig
    inflow_process: AR1Config
    districts: tuple[DistrictConfig, ...] = Field(min_length=1)
    repairs: tuple[RepairConfig, ...]
    repairs_max_concurrent: int = Field(ge=1)
    emergency_repair: EmergencyRepairConfig
    imports: ImportConfig
    budget: BudgetConfig
    satisfaction: SatisfactionConfig
    observation_noise: ObservationNoiseConfig
    forecast: ForecastConfig

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if self.replan_storage_rearm_frac <= self.replan_storage_frac:
            raise ValueError("replan_storage_rearm_frac must exceed replan_storage_frac")
        district_ids = [d.id for d in self.districts]
        if len(set(district_ids)) != len(district_ids):
            raise ValueError("district ids must be unique")
        repair_ids = [r.id for r in self.repairs]
        if len(set(repair_ids)) != len(repair_ids):
            raise ValueError("repair ids must be unique")
        if EMERGENCY_REPAIR_ID in repair_ids:
            raise ValueError(f"repair id {EMERGENCY_REPAIR_ID!r} is reserved")
        return self


# --------------------------------------------------------------------------- scenarios


class DemandSurgeConfig(StrictModel):
    start_day: IntRange
    duration_days: IntRange
    multiplier: FloatRange

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if self.start_day.low < 0 or self.duration_days.low < 1 or self.multiplier.low <= 0:
            raise ValueError("surge needs start_day >= 0, duration >= 1, multiplier > 0")
        return self


class PipeFailureConfig(StrictModel):
    day: IntRange
    leakage_increase: FloatRange
    q_max_factor: FloatRange

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if self.day.low < 0 or self.leakage_increase.low < 0:
            raise ValueError("failure needs day >= 0 and leakage_increase >= 0")
        if not (self.q_max_factor.low > 0 and self.q_max_factor.high <= 1):
            raise ValueError("q_max_factor must lie in (0, 1]")
        return self


class ScenarioFamily(StrictModel):
    initial_storage_frac: float = Field(ge=0, le=1)
    inflow_mean_ml_per_day: float = Field(ge=0)
    demand_surge: DemandSurgeConfig | None = None
    pipe_failure: PipeFailureConfig | None = None
    import_delivery_point: Literal["reservoir", "district"] | None = None  # overrides world


class MismatchLevel(StrictModel):
    leakage_error_frac: float = Field(ge=0, lt=1)
    elasticity_error_frac: float = Field(ge=0, lt=1)
    repair_delay_max_days: int = Field(ge=0)
    forecast_bias_frac: float = Field(ge=0, lt=1)


class ScenariosConfig(StrictModel):
    families: dict[str, ScenarioFamily] = Field(min_length=1)
    mismatch_levels: dict[str, MismatchLevel] = Field(min_length=1)


# --------------------------------------------------------------------------- agent


class RuleControllerConfig(StrictModel):
    level1_below_storage_frac: float = Field(gt=0, lt=1)
    level2_below_storage_frac: float = Field(gt=0, lt=1)
    level3_below_storage_frac: float = Field(gt=0, lt=1)
    relax_hysteresis_frac: float = Field(ge=0, lt=1)
    repair_reserve_frac: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _descending(self) -> Self:
        if not (
            self.level1_below_storage_frac
            > self.level2_below_storage_frac
            > self.level3_below_storage_frac
        ):
            raise ValueError("thresholds must satisfy level1 > level2 > level3")
        return self


class SearchConfig(StrictModel):
    forecast_samples: int = Field(ge=1)
    rollout_budget: int = Field(ge=1)
    halving_eta: int = Field(ge=2)
    rollout_base_policy: Literal["a_plus", "rule_controller", "hold_plan"]


class ImportOption(StrictModel):
    volume_ml: float = Field(gt=0)
    days: int = Field(ge=1)


class PlanLibraryConfig(StrictModel):
    restriction_levels: tuple[int, ...] = Field(min_length=1)
    include_repairs: bool
    imports: tuple[ImportOption, ...]

    @model_validator(mode="after")
    def _levels(self) -> Self:
        if any(not 0 <= lv <= 3 for lv in self.restriction_levels):
            raise ValueError("restriction levels must lie in 0..3")
        if len(set(self.restriction_levels)) != len(self.restriction_levels):
            raise ValueError("restriction levels must be unique")
        return self


class StaticRuleConfig(StrictModel):
    restriction_level: int = Field(ge=0, le=3)
    emergency_repair: bool


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class TokenPrices(StrictModel):
    """Published per-model prices in $ per million tokens (SPEC.md v0.3.2 §9.5)."""

    input: float = Field(ge=0)
    cache_write_5m: float = Field(ge=0)
    cache_write_1h: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    output: float = Field(ge=0)


class HostedModelConfig(StrictModel):
    # How this model turns thinking off: "between_tools" (Sonnet 5.5, which rejects
    # "disabled") or "disabled" (Haiku 5.5); both only at effort <= high. null: the model
    # cannot turn thinking off (Opus 5.5 rejects both), so it always runs adaptive thinking.
    thinking_off: Literal["between_tools", "disabled"] | None
    prices_usd_per_mtok: TokenPrices
    # Prices hold only for prompts up to this length; longer prompts are refused rather than
    # mispriced (tokens; Haiku 5.5 charges more above 100,000).
    max_prompt_tokens: int = Field(ge=1)


class HostedConfig(StrictModel):
    """Anthropic API backend (SPEC.md v0.3.2 §8.4)."""

    api_key_env: str = Field(min_length=1)
    env_file: str = Field(min_length=1)
    pricing_source: str = Field(min_length=1)
    pricing_checked: str = Field(min_length=1)
    thinking: Literal["off", "adaptive"]
    effort: Effort
    # Reply token limit per step (output schema name), with thinking off. With thinking on,
    # thinking counts toward max_tokens, so the request adds thinking_allowance_tokens.
    max_tokens_by_step: dict[str, int] = Field(min_length=1)
    thinking_allowance_tokens: int = Field(ge=0)
    cache_ttl: Literal["5m", "1h"]
    cache_conversation: bool
    request_timeout_s: float = Field(gt=0)
    http_retries: int = Field(ge=0)
    retry_backoff_initial_s: float = Field(ge=0)
    retry_backoff_max_s: float = Field(ge=0)
    retry_jitter_frac: float = Field(ge=0, le=1)
    retry_jitter_seed: int = Field(ge=0)
    retry_after_max_s: float = Field(ge=0)
    cost_cap_usd: float = Field(gt=0)
    worst_case_chars_per_token: float = Field(gt=0)
    models: dict[str, HostedModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _thinking_effort(self) -> Self:
        if self.thinking == "off" and self.effort in ("xhigh", "max"):
            raise ValueError("thinking off is accepted only at effort low, medium or high")
        return self

    def effective_thinking(
        self, model: str, requested: Literal["off", "adaptive"] | None = None
    ) -> Literal["off", "adaptive"]:
        """The thinking mode ``model`` actually runs: the requested (or configured) mode,
        except that a model that cannot turn thinking off always runs adaptive."""
        mode = requested or self.thinking
        if mode == "off" and self.models[model].thinking_off is None:
            return "adaptive"
        return mode

    def max_tokens(self, step: str, thinking: Literal["off", "adaptive"]) -> int:
        """Output token limit of a request: the step's reply limit, plus the thinking
        allowance when thinking is on. Unknown steps are a config error."""
        try:
            reply = self.max_tokens_by_step[step]
        except KeyError:
            raise ValueError(f"no max_tokens_by_step entry for step {step!r}") from None
        return reply + (self.thinking_allowance_tokens if thinking == "adaptive" else 0)


class LLMConfig(StrictModel):
    backend: Literal["mock", "local", "hosted"]
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0, le=2)  # mock only: the hosted models reject sampling params
    max_tokens: int = Field(ge=1)
    prompt_version: str = Field(min_length=1)
    prompt_significant_digits: int = Field(ge=2, le=17)
    max_retries: int = Field(ge=0)
    max_llm_calls_per_decision: int = Field(ge=1)
    max_tool_calls_per_decision: int = Field(ge=1)
    plans_per_proposal_min: int = Field(ge=1)
    plans_per_proposal_max: int = Field(ge=1)
    revision_rounds: int = Field(ge=0, le=1)
    revision_plans_max: int = Field(ge=1)
    history_days: int = Field(ge=0)
    compare_score_decimals: int = Field(ge=0)
    compare_ml_decimals: int = Field(ge=0)
    cache_path: str
    hosted: HostedConfig

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        if self.plans_per_proposal_min > self.plans_per_proposal_max:
            raise ValueError("plans_per_proposal_min must not exceed plans_per_proposal_max")
        return self


class AgentConfig(StrictModel):
    rule_controller: RuleControllerConfig
    static_rule: StaticRuleConfig
    search: SearchConfig
    plan_library: PlanLibraryConfig
    llm: LLMConfig


# --------------------------------------------------------------------------- experiments


class SeedsConfig(StrictModel):
    dev: tuple[int, ...] = Field(min_length=1)
    test_first: int
    test_per_family: int = Field(ge=1)
    confirm_first: int
    confirm_per_family: int = Field(ge=1)

    @model_validator(mode="after")
    def _disjoint(self) -> Self:
        test = range(self.test_first, self.test_first + self.test_per_family)
        confirm = range(self.confirm_first, self.confirm_first + self.confirm_per_family)
        if any(s in test or s in confirm for s in self.dev):
            raise ValueError("dev seeds must not overlap held-out test or confirmation seeds")
        if set(test) & set(confirm):
            raise ValueError("test and confirmation seeds must not overlap")
        return self


class ObjectiveWeights(StrictModel):
    unmet_essential: float = Field(ge=0)
    unmet_discretionary: float = Field(ge=0)
    spend: float = Field(ge=0)
    severe_shortage_days: float = Field(ge=0)
    satisfaction_loss: float = Field(ge=0)
    terminal_reserve: float = Field(ge=0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> Self:
        total = (
            self.unmet_essential
            + self.unmet_discretionary
            + self.spend
            + self.severe_shortage_days
            + self.satisfaction_loss
            + self.terminal_reserve
        )
        if abs(total - 1.0) > 1e-9:
            raise ValueError("objective weights must sum to 1")
        return self


class ObjectiveConfig(StrictModel):
    reserve_frac: float = Field(gt=0, lt=1)
    essential_scale_frac: float = Field(gt=0, le=1)
    restriction_curtailment_weight: float = Field(ge=0, le=1)
    weights: ObjectiveWeights


class GateConfig(StrictModel):
    no_change_failure_frac_min: float = Field(ge=0, le=1)
    cstar_essential_reduction_min: float = Field(ge=0, le=1)
    fixed_select_seeds: list[int] = Field(min_length=1)
    fixed_eval_seeds: list[int] = Field(min_length=1)
    fixed_policy_margin_min: float = Field(ge=0)
    fixed_policy_min_families: int = Field(ge=1)
    min_distinct_best_plans: int = Field(ge=1)

    @model_validator(mode="after")
    def _disjoint(self) -> Self:
        if set(self.fixed_select_seeds) & set(self.fixed_eval_seeds):
            raise ValueError("fixed-policy selection and evaluation seeds must be disjoint")
        return self


class GridConfig(StrictModel):
    mismatch_levels: tuple[str, ...] = Field(min_length=1)
    primary_mismatch: str
    primary_model: str = Field(min_length=1)
    secondary_model: str = Field(min_length=1)
    secondary_seeds_per_family: int = Field(ge=1)
    sweep_budgets: tuple[int, ...] = Field(min_length=1)
    sweep_seeds_per_family: int = Field(ge=1)

    @model_validator(mode="after")
    def _primary_in_levels(self) -> Self:
        if self.primary_mismatch not in self.mismatch_levels:
            raise ValueError("primary_mismatch must be one of mismatch_levels")
        return self


class HarnessConfig(StrictModel):
    workers: int = Field(ge=1)
    episode_timeout_s: float = Field(gt=0)


class AnalysisConfig(StrictModel):
    bootstrap_resamples: int = Field(ge=100)
    bootstrap_seed: int = Field(ge=0)
    ci_level: float = Field(gt=0, lt=1)


class ConfirmationConfig(StrictModel):
    """Pre-registered confirmatory analysis of the mismatch none/severe run (SPEC §9.1b)."""

    mismatch_levels: tuple[str, ...] = Field(min_length=1)
    bootstrap_resamples: int = Field(ge=100)
    bootstrap_seed: int = Field(ge=0)
    alpha: float = Field(gt=0, lt=1)
    ci_level: float = Field(gt=0, lt=1)


class ReplayConfig(StrictModel):
    """Precision of the Phase 5 replay files (SPEC §10). Display only: exact scores are
    checked on export before anything is rounded."""

    ml_decimals: int = Field(ge=0, le=6)
    usd_decimals: int = Field(ge=0, le=6)
    score_decimals: int = Field(ge=0, le=12)
    frac_decimals: int = Field(ge=0, le=12)
    fan_quantiles: tuple[float, float]
    web_example_samples: int = Field(ge=0)
    results_diff_decimals: int = Field(ge=0, le=12)
    results_norm_decimals: int = Field(ge=0, le=12)
    results_p_decimals: int = Field(ge=0, le=12)
    results_usd_decimals: int = Field(ge=0, le=12)
    results_pct_decimals: int = Field(ge=0, le=12)
    results_seconds_decimals: int = Field(ge=0, le=12)
    world_ml_decimals: int = Field(ge=0, le=12)
    world_usd_decimals: int = Field(ge=0, le=12)
    world_satisfaction_decimals: int = Field(ge=0, le=12)
    world_pct_decimals: int = Field(ge=0, le=12)
    world_factor_decimals: int = Field(ge=0, le=12)
    timeline_fan_plans: int = Field(ge=1)
    race_ms_per_day: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        lo, hi = self.fan_quantiles
        if not 0 <= lo < hi <= 1:
            raise ValueError("fan_quantiles must satisfy 0 <= low < high <= 1")
        return self


class ExperimentsConfig(StrictModel):
    seeds: SeedsConfig
    gate_mismatch_level: str
    grid: GridConfig
    harness: HarnessConfig
    analysis: AnalysisConfig
    confirmation: ConfirmationConfig
    replay: ReplayConfig
    objective: ObjectiveConfig
    gate: GateConfig

    @model_validator(mode="after")
    def _gate_seeds_are_dev(self) -> Self:
        dev = set(self.seeds.dev)
        if not set(self.gate.fixed_select_seeds + self.gate.fixed_eval_seeds) <= dev:
            raise ValueError("fixed-policy seeds must be development seeds")
        return self


# --------------------------------------------------------------------------- loading


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_world(path: Path | None = None) -> WorldConfig:
    return WorldConfig.model_validate(_read_yaml(path or CONFIG_DIR / "world.yaml"))


def load_scenarios(path: Path | None = None) -> ScenariosConfig:
    return ScenariosConfig.model_validate(_read_yaml(path or CONFIG_DIR / "scenarios.yaml"))


def load_agent(path: Path | None = None) -> AgentConfig:
    return AgentConfig.model_validate(_read_yaml(path or CONFIG_DIR / "agent.yaml"))


def load_experiments(path: Path | None = None) -> ExperimentsConfig:
    return ExperimentsConfig.model_validate(_read_yaml(path or CONFIG_DIR / "experiments.yaml"))


def config_hash(*models: BaseModel) -> str:
    """Stable sha256 over the canonical JSON of the given config models."""
    return _sha_json([m.model_dump(mode="json") for m in models])


def _sha_json(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Agent settings that cannot change a decision (SPEC v0.4 §8.4): how requests are sent and
# retried, the cost cap, where responses are cached, how the key is found, and prices.
# Everything else in AgentConfig - including llm.max_retries (invalid replies tolerated
# before the A+ fallback) and search.rollout_budget - is inside the decision hash.
REQUEST_FIELDS: tuple[str, ...] = (  # how one request is sent and retried (v0.4)
    "request_timeout_s",
    "http_retries",
    "retry_backoff_initial_s",
    "retry_backoff_max_s",
    "retry_jitter_frac",
    "retry_jitter_seed",
    "retry_after_max_s",
)
TRANSPORT_FIELDS: tuple[str, ...] = (
    *REQUEST_FIELDS,
    "cost_cap_usd",
    "worst_case_chars_per_token",
)  # all under llm.hosted
ACCOUNTING_FIELDS: tuple[str, ...] = (
    "api_key_env",
    "env_file",
    "pricing_source",
    "pricing_checked",
)  # under llm.hosted; plus llm.cache_path and llm.hosted.models.*.prices_usd_per_mtok


def decision_view(agent: AgentConfig) -> dict[str, Any]:
    """The part of the agent config that can change decisions (the decision hash's input)."""
    dump = agent.model_dump(mode="json")
    llm = dump["llm"]
    del llm["cache_path"]
    hosted = llm["hosted"]
    for key in (*TRANSPORT_FIELDS, *ACCOUNTING_FIELDS):
        del hosted[key]
    for model in hosted["models"].values():
        del model["prices_usd_per_mtok"]
    return dump


def decision_config_hash(agent: AgentConfig) -> str:
    """Hash of everything in the agent config that can change a decision. Replays and
    result comparisons check this one; transport changes (e.g. the request timeout) keep it."""
    return _sha_json(decision_view(agent))


# Transport settings of the runs before v0.4 (pilots 3b and 3b3), for their legacy full hash.
LEGACY_TRANSPORT: dict[str, float | int] = {"timeout_s": 120.0, "sdk_max_retries": 2}


def legacy_agent_config_hash(agent: AgentConfig) -> str:
    """The pre-v0.4 ``agent_config_hash`` this config would have had: the full config with
    the v0.4 request settings replaced by the old two (``LEGACY_TRANSPORT``). Used only to
    check that a pre-v0.4 run was made with today's decision settings."""
    dump = agent.model_dump(mode="json")
    hosted = dump["llm"]["hosted"]
    for key in REQUEST_FIELDS:
        del hosted[key]
    hosted.update(LEGACY_TRANSPORT)
    return _sha_json([dump])
