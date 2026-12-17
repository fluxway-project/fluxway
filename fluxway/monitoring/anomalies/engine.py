"""Pure OCP anomaly evaluation engine with bounded cooldown cache and read-only hooks."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import inspect
from concurrent.futures import Future

from fluxway.common.core.logging import get_logger
from fluxway.monitoring.contracts import (
    AnomalyEvalContext,
    AnomalyHook,
    AnomalyRule,
)
from fluxway.monitoring.schema import (
    AnomalyRecord,
    MonitorExportError,
    OverflowPolicy,
)

logger = get_logger(__name__)

_MAX_COOLDOWN_ENTRIES: int = 4096


class AnomalyEngine:
    """Evaluates registered AnomalyRules with bounded per-key cooldown and read-only hooks."""

    __slots__ = (
        "_loop",
        "_pending",
        "_rules",
        "_hooks",
        "_overflow_policy",
        "_last_emitted_ts",
        "_hook_errors",
    )

    def __init__(
        self,
        rules: Sequence[AnomalyRule] = (),
        *,
        overflow_policy: OverflowPolicy = OverflowPolicy.DROP_OLDEST,
    ) -> None:
        self._pending: list[Future[None]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._rules: list[AnomalyRule] = list(rules)
        self._hooks: list[AnomalyHook] = []
        self._overflow_policy = overflow_policy
        self._last_emitted_ts: dict[tuple[str, str, int | None, str | None], float] = {}
        self._hook_errors = 0

    @property
    def hook_errors(self) -> int:
        return self._hook_errors

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def drain_hooks(self) -> None:
        pending, self._pending = self._pending, []
        if pending:
            await asyncio.gather(*(asyncio.wrap_future(future) for future in pending))

    def register_rule(self, rule: AnomalyRule) -> None:
        self._rules.append(rule)

    def register_hook(self, hook: AnomalyHook) -> None:
        self._hooks.append(hook)

    def evaluate(
        self, ctx: AnomalyEvalContext
    ) -> tuple[tuple[AnomalyRecord, ...], tuple[AnomalyRecord, ...]]:
        """Evaluate all rules and return ``(all_active, newly_emitted)``."""
        active: list[AnomalyRecord] = []
        emitted: list[AnomalyRecord] = []
        cooldown = ctx.thresholds.cooldown_s
        now = ctx.now
        for rule in self._rules:
            for rec in rule.evaluate(ctx):
                active.append(rec)
                dedup_key = (rec.rule_id, rec.spmd_id, rec.rank, rec.op_name)
                last_ts = self._last_emitted_ts.get(dedup_key)
                if last_ts is None or (now - last_ts) >= cooldown:
                    self._last_emitted_ts[dedup_key] = now
                    emitted.append(rec)
        if len(self._last_emitted_ts) > _MAX_COOLDOWN_ENTRIES:
            self._prune_cooldown_cache(now=now, cooldown=cooldown)
        if emitted and self._hooks:
            self._dispatch_hooks(emitted)
        return tuple(active), tuple(emitted)

    def _prune_cooldown_cache(self, *, now: float, cooldown: float) -> None:
        expired = [
            key for key, ts in self._last_emitted_ts.items() if (now - ts) >= cooldown
        ]
        for key in expired:
            self._last_emitted_ts.pop(key, None)
        while len(self._last_emitted_ts) > _MAX_COOLDOWN_ENTRIES:
            oldest_key = next(iter(self._last_emitted_ts))
            self._last_emitted_ts.pop(oldest_key, None)

    def _dispatch_hooks(self, anomalies: Sequence[AnomalyRecord]) -> None:
        for rec in anomalies:
            for hook in self._hooks:
                try:
                    result = hook.on_anomaly(rec)
                    if inspect.isawaitable(result):
                        loop = self._loop
                        if loop is None:
                            try:
                                loop = asyncio.get_running_loop()
                            except RuntimeError:
                                if inspect.iscoroutine(result):
                                    result.close()
                                raise RuntimeError(
                                    "Async AnomalyHook invoked without a running event loop."
                                ) from None
                        self._pending.append(
                            asyncio.run_coroutine_threadsafe(
                                self._await_hook(result, rec.rule_id), loop
                            )
                        )
                except Exception as exc:
                    self._handle_hook_error(exc, rec.rule_id)

    async def _await_hook(self, coro: object, rule_id: str) -> None:
        try:
            if inspect.isawaitable(coro):
                await coro
        except Exception as exc:
            self._handle_hook_error(exc, rule_id)

    def _handle_hook_error(self, exc: Exception, rule_id: str) -> None:
        self._hook_errors += 1
        if self._overflow_policy is OverflowPolicy.FAIL_FAST:
            raise MonitorExportError(
                f"AnomalyHook failed for rule {rule_id!r}: {exc}"
            ) from exc
        logger.error(
            "Read-only AnomalyHook failed for rule %r (hook_errors=%d): %r",
            rule_id,
            self._hook_errors,
            exc,
        )


__all__ = ["AnomalyEngine"]
