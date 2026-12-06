"""LLM planner, Variants B and D (SPEC.md v0.3 §8.2): a staged, bounded loop.

Code orchestrates; the LLM only chooses. Per decision:

1. context: code calls observe_world, get_forecast, list_actions and get_history through
   the registry and puts the outputs in the prompt;
2. D: the LLM proposes 3-5 plans and allocates forecast samples to each (``ProposePlans``);
   code validates the plan space, feasibility and that the rollouts fit the budget, adds the
   no-change baseline, simulates every plan through ``simulate_plan`` and ranks them with
   ``compare_plans``;
3. D: the LLM commits a simulated plan or revises once (``DChoice``); after a revision it
   must commit (``DFinalCommit``);
   B: the LLM picks one plan from the context alone (``BCommit``);
4. ``propose_commit`` checks the plan against hard constraints in code.

Any invalid output (unparseable, schema-invalid, outside the plan space, infeasible, over
budget, committing an unsimulated plan, a backend error) gets one bounded retry with the
error message. A second failure, or exceeding the LLM-call limit, falls back to Variant A+
(the static rule): zero rollouts, so the fallback never gives B simulation and never blurs
D against C. The world applies the returned actions only through the decision gate.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue
from pydantic import BaseModel, ValidationError

from agents.baselines import make_a_plus
from agents.context import DecisionMemory, RegistrySpec, Variant, registry_spec
from agents.llm_clients import (
    Attempt,
    ChatMessage,
    LLMClient,
    LLMClientError,
    LLMRequest,
    LLMResponse,
)
from agents.prompts import (
    ASK_B,
    ASK_CHOOSE,
    ASK_FINAL,
    ASK_PROPOSE,
    RETRY,
    RETRY_TOO_LONG,
    SYSTEM_B,
    SYSTEM_D,
    context_message,
    schema_json,
    section,
)
from agents.schemas import (
    AttemptLog,
    BCommit,
    CommitResult,
    DChoice,
    DecisionRecord,
    DFinalCommit,
    LLMCallRecord,
    PlanRequest,
    ProposePlans,
    ToolError,
    TranscriptMessage,
)
from agents.tools import ToolRegistry, plan_from_spec
from counterfactual.branches import Plan
from counterfactual.evaluate import Objective
from simulation.actions import Action
from simulation.config import AgentConfig, LLMConfig, PlanLibraryConfig, SearchConfig, WorldConfig
from simulation.forecast import Forecaster, ForecastModel
from simulation.mismatch import PlanningModel
from simulation.replan import Policy, ReplanRule
from simulation.state import Observation
from telemetry import tracing

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)
_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.DOTALL)


class InvalidOutputError(ValueError):
    """The LLM's reply is unusable; the message is shown to the LLM on retry."""


# Fallback reason when the experiment's per-episode time limit has passed (SPEC v0.4 §9.5):
# this decision and every later one use A+, and the episode is flagged timed_out.
EPISODE_TIMEOUT_REASON = "episode time limit reached: A+ for the rest of the episode"


class _FallbackError(Exception):
    pass


@dataclass
class _Run:
    """One decision's conversation and bookkeeping."""

    registry: ToolRegistry
    messages: list[ChatMessage]
    llm_calls: list[LLMCallRecord] = field(default_factory=lambda: [])
    retries: int = 0
    rationale: str | None = None
    evidence: list[str] = field(default_factory=lambda: [])


class LLMPlannerPolicy:
    """A ``Policy`` for Variants B and D; also a ``DailyObserver`` (for ``get_history``)."""

    def __init__(
        self,
        variant: Variant,
        client: LLMClient,
        llm: LLMConfig,
        search: SearchConfig,
        library: PlanLibraryConfig,
        objective: Objective,
        planning_model: PlanningModel,
        forecaster: Forecaster,
        forecast_model: ForecastModel,
        world: WorldConfig,
        horizon_days: int,
        fallback: Policy,
        base_policy: Policy | None,
        replan: ReplanRule | None,
        config_hash: str,
        keep_transcripts: bool = True,
        expired: Callable[[], bool] | None = None,
    ) -> None:
        """``expired`` (optional) says whether the episode's time limit has passed; it is
        checked before each decision and each LLM call."""
        self.variant: Variant = variant
        self._expired = expired or _never
        self._client = client
        self._llm = llm
        self._library = library
        self._fallback = fallback
        self._keep_transcripts = keep_transcripts
        self._memory = DecisionMemory(
            RegistrySpec(
                variant=variant,
                llm=llm,
                search=search,
                library=library,
                objective=objective,
                planning_model=planning_model,
                forecaster=forecaster,
                forecast_model=forecast_model,
                world=world,
                horizon_days=horizon_days,
                base_policy=base_policy,
                replan=replan,
                config_hash=config_hash,
            )
        )
        self.records: list[DecisionRecord] = []
        self._decision_span: Span | None = None

    # ------------------------------------------------------------------ Policy

    def observe_day(self, obs: Observation) -> None:
        self._memory.observe_day(obs)

    def on_gate_verdict(self, day: int, accepted: bool, reason: str | None) -> None:
        """The world gate's verdict on this policy's decision (``GateObserver``).

        Recorded in the decision record and reported by ``get_history``. Gate reasons name
        only planner-observable quantities, so this is the feedback a real operator gets.
        """
        self._memory.on_gate_verdict(day, accepted, reason)
        if self._decision_span is not None:
            tracing.record_gate_verdict(self._decision_span, day, accepted, reason)
        update = {"gate_accepted": accepted, "gate_reason": reason}
        self.records[-1] = self.records[-1].model_copy(update=update)

    def decide(self, obs: Observation) -> Sequence[Action]:
        """One decision, traced as its own trace (``invoke_agent``; no-op unless configured)."""
        extra = {tracing.GEN_AI_REQUEST_MODEL: self._llm.model}
        span = tracing.start_decision(self.variant, obs.day, "in_process", extra)
        self._decision_span = span
        with tracing.activate(span, end_on_exit=True):
            actions = self._decide(obs)
            rec = self.records[-1]
            span.set_attributes(
                tracing.decision_outcome(
                    source=rec.source,
                    plan_id=rec.plan_id,
                    rollouts_used=rec.rollouts_used,
                    rollout_budget=rec.rollout_budget,
                    tool_calls=len(rec.tool_calls),
                    llm_calls=len(rec.llm_calls),
                    retries=rec.retries,
                    fallback_reason=rec.fallback_reason,
                )
            )
        return actions

    def _decide(self, obs: Observation) -> Sequence[Action]:
        registry = self._memory.registry(obs)
        run = _Run(registry, [])
        try:
            if self._expired():
                raise _FallbackError(EPISODE_TIMEOUT_REASON)
            plan = self._decide_d(run) if self.variant == "D" else self._decide_b(run)
            actions: Sequence[Action] = plan.actions()
            source: Literal["llm", "fallback"] = "llm"
            plan_id: str | None = plan.plan_id
            reason: str | None = None
        except _FallbackError as exc:
            actions = list(self._fallback.decide(obs))
            source, plan_id, reason = "fallback", None, str(exc)
        self._memory.record_decision(obs.day, plan_id, source)
        self.records.append(
            DecisionRecord(
                day=obs.day,
                variant=self.variant,
                model=self._llm.model,
                prompt_version=self._llm.prompt_version,
                source=source,
                plan_id=plan_id,
                actions=[a.model_dump() for a in actions],
                rationale=run.rationale if source == "llm" else None,
                evidence=run.evidence if source == "llm" else [],
                retries=run.retries,
                fallback_reason=reason,
                llm_calls=run.llm_calls,
                tool_calls=registry.calls,
                rollouts_used=registry.budget.used,
                rollout_budget=registry.ctx.rollout_budget,
                transcript=(
                    [TranscriptMessage(role=m.role, content=m.content) for m in run.messages]
                    if self._keep_transcripts
                    else None
                ),
            )
        )
        return actions

    @property
    def timed_out_day(self) -> int | None:
        """The first decision day that fell back because the episode time limit passed."""
        return next(
            (r.day for r in self.records if r.fallback_reason == EPISODE_TIMEOUT_REASON), None
        )

    # ------------------------------------------------------------------ steps (context)

    def _context(self, run: _Run) -> list[str]:
        calls: list[tuple[str, dict[str, object]]] = [
            ("observe_world", {}),
            ("get_forecast", {}),
            ("list_actions", {}),
            ("get_history", {"days": self._llm.history_days}),
        ]
        digits = self._llm.prompt_significant_digits
        return [section(name, self._tool(run, name, args), digits) for name, args in calls]

    def _tool(self, run: _Run, name: str, args: dict[str, object]) -> BaseModel:
        out = run.registry.call(name, args)
        if isinstance(out, ToolError):  # validated inputs make this a limit or a bug
            raise _FallbackError(f"tool {name} failed: {out.code}: {out.message}")
        return out

    # ------------------------------------------------------------------ variants

    def _decide_b(self, run: _Run) -> Plan:
        run.messages = [
            ChatMessage("system", SYSTEM_B),
            ChatMessage("user", context_message(self._context(run), ASK_B, BCommit)),
        ]

        def accept(out: BCommit) -> Plan:
            try:
                plan = plan_from_spec(out.plan, self._library)
            except ValueError as exc:
                raise InvalidOutputError(str(exc)) from exc
            self._commit(run, plan.plan_id, out.rationale)
            run.rationale = out.rationale
            return plan

        return self._ask(run, BCommit, accept)

    def _decide_d(self, run: _Run) -> Plan:
        llm = self._llm
        ask = ASK_PROPOSE.format(lo=llm.plans_per_proposal_min, hi=llm.plans_per_proposal_max)
        run.messages = [
            ChatMessage("system", SYSTEM_D),
            ChatMessage("user", context_message(self._context(run), ask, ProposePlans)),
        ]

        def accept_proposal(out: ProposePlans) -> list[tuple[Plan, int]]:
            n = len(out.plans)
            if not llm.plans_per_proposal_min <= n <= llm.plans_per_proposal_max:
                lo, hi = llm.plans_per_proposal_min, llm.plans_per_proposal_max
                raise InvalidOutputError(f"propose {lo} to {hi} plans, got {n}")
            return self._requests(run, out.plans, add_baseline=True)

        self._simulate(run, self._ask(run, ProposePlans, accept_proposal))

        if llm.revision_rounds == 0:
            return self._final(run)
        remaining = run.registry.budget.remaining or 0
        run.messages.append(
            ChatMessage(
                "user",
                self._results_message(
                    run, ASK_CHOOSE.format(hi=llm.revision_plans_max, remaining=remaining), DChoice
                ),
            )
        )

        def accept_choice(out: DChoice) -> Plan | list[tuple[Plan, int]]:
            if out.action == "commit":
                assert out.plan_id is not None  # enforced by the schema
                plan = self._commit(run, out.plan_id, out.rationale)
                run.rationale, run.evidence = out.rationale, out.evidence
                return plan
            plans = out.plans or []
            if len(plans) > llm.revision_plans_max:
                raise InvalidOutputError(f"revise with at most {llm.revision_plans_max} plans")
            return self._requests(run, plans, add_baseline=False)

        choice = self._ask(run, DChoice, accept_choice)
        if isinstance(choice, Plan):
            return choice
        self._simulate(run, choice)
        # Head-to-head of the revised plans only, so they are ranked on all their shared
        # samples (the first table stays in the transcript; any simulated plan may be committed).
        revised = [p.plan_id for p, _ in choice]
        run.messages.append(
            ChatMessage("user", self._results_message(run, ASK_FINAL, DFinalCommit, revised))
        )
        return self._final(run, appended=True)

    def _final(self, run: _Run, appended: bool = False) -> Plan:
        if not appended:
            run.messages.append(
                ChatMessage("user", self._results_message(run, ASK_FINAL, DFinalCommit))
            )

        def accept(out: DFinalCommit) -> Plan:
            plan = self._commit(run, out.plan_id, out.rationale)
            run.rationale, run.evidence = out.rationale, out.evidence
            return plan

        return self._ask(run, DFinalCommit, accept)

    # ------------------------------------------------------------------ steps

    def _requests(
        self, run: _Run, specs: Sequence[PlanRequest], add_baseline: bool
    ) -> list[tuple[Plan, int]]:
        """Validate requested plans and sample counts; raise InvalidOutputError if unusable."""
        reg = run.registry
        n_max = reg.ctx.n_samples_max
        out: dict[str, tuple[Plan, int]] = {}
        for i, spec in enumerate(specs):
            try:
                plan = plan_from_spec(spec, self._library)
            except ValueError as exc:
                raise InvalidOutputError(f"plan {i}: {exc}") from exc
            if plan.plan_id in out:
                raise InvalidOutputError(f"plan {i} duplicates {plan.plan_id}")
            if (why := reg.plan_error(plan)) is not None:
                raise InvalidOutputError(f"plan {i} ({plan.plan_id}) is infeasible: {why}")
            if spec.n_samples > n_max:
                raise InvalidOutputError(f"plan {i}: n_samples must be <= {n_max}")
            out[plan.plan_id] = (plan, spec.n_samples)
        if add_baseline and reg.baseline.plan_id not in out:
            n_min = max(1, min((n for _, n in out.values()), default=1))
            out[reg.baseline.plan_id] = (reg.baseline, n_min)
        needed = sum(max(0, n - reg.simulated(p.plan_id)) for p, n in out.values())
        remaining = reg.budget.remaining or 0
        if needed > remaining:
            raise InvalidOutputError(
                f"these plans need {needed} rollouts but only {remaining} remain"
            )
        return list(out.values())

    def _simulate(self, run: _Run, requests: list[tuple[Plan, int]]) -> None:
        for plan, n in requests:
            spec = {
                "restriction": plan.restriction,
                "repair": plan.repair,
                "import_option": _import_index(plan, self._library),
            }
            self._tool(run, "simulate_plan", {"plan": spec, "n_samples": n})

    def _results_message(
        self, run: _Run, ask: str, output: type[BaseModel], ids: list[str] | None = None
    ) -> str:
        ids = run.registry.simulated_ids() if ids is None else ids
        compare = self._tool(run, "compare_plans", {"plan_ids": ids})
        digits = self._llm.prompt_significant_digits
        return context_message([section("compare_plans", compare, digits)], ask, output)

    def _commit(self, run: _Run, plan_id: str, rationale: str) -> Plan:
        out = run.registry.call("propose_commit", {"plan_id": plan_id, "rationale": rationale})
        if isinstance(out, ToolError):
            raise InvalidOutputError(out.message)
        assert isinstance(out, CommitResult)
        if not out.accepted:
            raise InvalidOutputError(f"commit of {plan_id} rejected: {out.reason}")
        assert run.registry.committed is not None
        return run.registry.committed

    def _request(self, run: _Run, output: type[BaseModel]) -> LLMRequest:
        """The request for the next reply. Hosted-only options (effort, thinking) are left
        unset for the mock, so mock cache keys do not depend on hosted settings."""
        llm = self._llm
        hosted = llm.backend == "hosted"
        thinking = llm.hosted.effective_thinking(llm.model) if hosted else None
        step = output.__name__
        return LLMRequest(
            messages=tuple(run.messages),
            schema_name=step,
            model=llm.model,
            temperature=llm.temperature,
            max_tokens=llm.hosted.max_tokens(step, thinking) if thinking else llm.max_tokens,
            output_schema=schema_json(output),
            effort=llm.hosted.effort if hosted else None,
            thinking=thinking,
            # D's propose and choose replies are followed by another call that extends this
            # conversation; caching it is configurable (off: never read back, see config).
            cache_conversation=hosted
            and llm.hosted.cache_conversation
            and output in (ProposePlans, DChoice),
        )

    def _ask(self, run: _Run, output: type[M], accept: Callable[[M], T]) -> T:
        """Ask for ``output``; on an invalid reply, retry with the error, then fall back."""
        llm = self._llm
        while True:
            if len(run.llm_calls) >= llm.max_llm_calls_per_decision:
                raise _FallbackError("LLM call limit reached")
            if self._expired():
                raise _FallbackError(EPISODE_TIMEOUT_REASON)
            request = self._request(run, output)
            hosted = llm.backend == "hosted"
            provider = tracing.PROVIDER_ANTHROPIC if hosted else tracing.PROVIDER_MOCK
            stage = output.__name__
            with tracing.chat_span(provider, request.model, request.max_tokens, stage) as span:
                error: str | None = None
                runaway = False
                result: T | None = None
                text = ""
                billed: LLMResponse | None = None  # what to account tokens and cost from
                attempts: tuple[Attempt, ...] = ()
                unconfirmed = 0.0
                try:
                    response = self._client.complete(request)
                    billed = response
                    attempts, unconfirmed = response.attempts, response.unconfirmed_usd
                except LLMClientError as exc:
                    response, error = None, f"backend error: {exc}"
                    billed = exc.response
                    attempts, unconfirmed = exc.attempts, exc.unconfirmed_usd
                    if billed is not None and billed.stop_reason == "max_tokens":
                        runaway = True
                        error = f"cut off at {request.max_tokens} tokens"
                if response is not None:
                    text = response.text
                    run.messages.append(ChatMessage("assistant", text))
                    try:
                        parsed = output.model_validate_json(_strip_fence(text))
                        result = accept(parsed)
                    except ValidationError as exc:
                        error = _validation_message(exc)
                        runaway = _rationale_too_long(exc)
                    except InvalidOutputError as exc:
                        error = str(exc)
                record = _call_record(
                    output.__name__, request, billed, text, error, attempts, unconfirmed
                )
                run.llm_calls.append(record.model_copy(update={"runaway": runaway}))
                span.set_attributes(_chat_attributes(run.llm_calls[-1]))
                for a in attempts:
                    span.add_event("attempt", _attempt_attributes(a))
            if error is None:
                return result  # type: ignore[return-value]  # set whenever error is None
            if run.retries >= llm.max_retries:
                raise _FallbackError(f"invalid output after {run.retries} retries: {error}")
            run.retries += 1
            note = RETRY_TOO_LONG if runaway else RETRY
            run.messages.append(ChatMessage("user", note.format(error=error)))


def _call_record(
    stage: str,
    request: LLMRequest,
    billed: LLMResponse | None,
    text: str,
    error: str | None,
    attempts: tuple[Attempt, ...] = (),
    unconfirmed_usd: float = 0.0,
) -> LLMCallRecord:
    """One LLM call's record. ``billed`` is the response the tokens were spent on (also set
    for a refusal or a truncated reply, which the planner treats as invalid). ``attempts``
    are the hosted client's HTTP attempts, also when all of them failed (``billed`` None)."""
    usage = billed.usage if billed is not None else None
    latency = None if billed is None or billed.cached else billed.latency_s
    if billed is None and attempts:  # every attempt failed: the time they took
        latency = attempts[-1].started_s + attempts[-1].latency_s
    return LLMCallRecord(
        stage=stage,
        schema_name=stage,
        prompt_hash=request.prompt_hash(),
        response_hash=_text_hash(text),
        prompt_tokens=billed.prompt_tokens if billed else 0,
        completion_tokens=billed.completion_tokens if billed else 0,
        tokens_estimated=billed.tokens_estimated if billed else True,
        cached=billed.cached if billed else False,
        valid=error is None,
        error=error,
        input_tokens=usage.input_tokens if usage else 0,
        cache_write_tokens=usage.cache_write_tokens if usage else 0,
        cache_read_tokens=usage.cache_read_tokens if usage else 0,
        thinking_on=billed.thinking_on if billed else False,
        thinking_tokens=usage.thinking_tokens if usage else 0,
        cost_usd=billed.billed_usd if billed else 0.0,
        latency_s=latency,
        served_model=billed.served_model if billed else None,
        stop_reason=billed.stop_reason if billed else None,
        request_id=None if billed is None or billed.cached else billed.request_id,
        attempts=[AttemptLog(**dataclasses.asdict(a)) for a in attempts],
        unconfirmed_usd=unconfirmed_usd,
    )


def _attempt_attributes(a: Attempt) -> dict[str, AttributeValue]:
    attrs: dict[str, AttributeValue] = {
        "butterfly.attempt.index": a.index,
        "butterfly.attempt.outcome": a.outcome,
        "butterfly.attempt.latency_s": a.latency_s,
        "butterfly.attempt.wait_s": a.wait_s,
        "butterfly.attempt.retryable": a.retryable,
    }
    if a.status is not None:
        attrs["http.response.status_code"] = a.status
    if a.retry_after_s is not None:
        attrs["butterfly.attempt.retry_after_s"] = a.retry_after_s
    if a.error is not None:
        attrs["error.type"] = a.error
    return attrs


def _chat_attributes(rec: LLMCallRecord) -> dict[str, AttributeValue]:
    """An LLM call's span attributes: tokens, finish reason, validity. Never prompt or reply
    text (the transcript lives in the decision record)."""
    attrs: dict[str, AttributeValue] = {
        tracing.GEN_AI_USAGE_INPUT_TOKENS: rec.prompt_tokens,
        tracing.GEN_AI_USAGE_OUTPUT_TOKENS: rec.completion_tokens,
        tracing.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: rec.cache_read_tokens,
        tracing.GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: rec.cache_write_tokens,
        tracing.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: rec.thinking_tokens,
        "butterfly.llm.valid": rec.valid,
        "butterfly.llm.cached": rec.cached,
        "butterfly.llm.runaway": rec.runaway,
        "butterfly.llm.tokens_estimated": rec.tokens_estimated,
        "butterfly.llm.thinking_on": rec.thinking_on,
        "butterfly.llm.cost_usd": rec.cost_usd,
        "butterfly.llm.prompt_hash": rec.prompt_hash,
        "butterfly.llm.attempts": len(rec.attempts),
        "butterfly.llm.unconfirmed_usd": rec.unconfirmed_usd,
    }
    if rec.served_model is not None:
        attrs[tracing.GEN_AI_RESPONSE_MODEL] = rec.served_model
    if rec.request_id is not None:
        attrs[tracing.GEN_AI_RESPONSE_ID] = rec.request_id
    if rec.stop_reason is not None:
        attrs[tracing.GEN_AI_RESPONSE_FINISH_REASONS] = [rec.stop_reason]
    if rec.latency_s is not None:
        attrs["butterfly.llm.latency_s"] = rec.latency_s
    if rec.error is not None:
        attrs["butterfly.llm.error"] = rec.error
    return attrs


def _rationale_too_long(exc: ValidationError) -> bool:
    return any(
        e["type"] == "string_too_long" and e["loc"] and e["loc"][-1] == "rationale"
        for e in exc.errors()
    )


def _validation_message(exc: ValidationError) -> str:
    e = exc.errors()[0]
    loc = ".".join(str(x) for x in e["loc"])
    return f"schema violation at {loc or 'top level'}: {e['msg']}"


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _import_index(plan: Plan, library: PlanLibraryConfig) -> int | None:
    if plan.import_volume_ml is None:
        return None
    return next(
        i
        for i, o in enumerate(library.imports)
        if o.volume_ml == plan.import_volume_ml and o.days == plan.import_days
    )


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = _FENCE.match(text)
    return m.group(1) if m else text


def make_llm_planner(
    variant: Variant,
    client: LLMClient,
    agent: AgentConfig,
    world: WorldConfig,
    objective: Objective,
    planning_model: PlanningModel,
    forecaster: Forecaster,
    forecast_model: ForecastModel,
    config_hash: str,
    keep_transcripts: bool = True,
    expired: Callable[[], bool] | None = None,
) -> LLMPlannerPolicy:
    """Variant B or D as approved for Phase 3a: rollouts hand over to base policy A+ (the
    same shared rollout as Variant C), the rollout budget and samples are C's, and the
    fallback is A+."""
    spec = registry_spec(
        variant,
        agent,
        world,
        objective,
        planning_model,
        forecaster,
        forecast_model,
        config_hash,
    )
    return LLMPlannerPolicy(
        variant=variant,
        client=client,
        llm=spec.llm,
        search=spec.search,
        library=spec.library,
        objective=spec.objective,
        planning_model=spec.planning_model,
        forecaster=spec.forecaster,
        forecast_model=spec.forecast_model,
        world=spec.world,
        horizon_days=spec.horizon_days,
        fallback=make_a_plus(agent.static_rule, world),
        base_policy=spec.base_policy,
        replan=spec.replan,
        config_hash=spec.config_hash,
        keep_transcripts=keep_transcripts,
        expired=expired,
    )


def _never() -> bool:
    return False
