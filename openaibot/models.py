"""Model policy, prices and the paid OpenAI call with one ledger row per attempt."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import openai

from .config import ConfigError, ModelPrice, Settings

log = logging.getLogger('openaibot.openai')

DEBUG_MODEL, DEBUG_EFFORT = 'gpt-6-luna', 'none'
EXPENSIVE_MODEL, EXPENSIVE_EFFORT = 'gpt-6-astra', 'xhigh'
DEBUG_TIMEOUT, EXPENSIVE_TIMEOUT = 90.0, 600.0
MILLION = Decimal(1_000_000)
USD_QUANTUM = Decimal('0.00000001')
# Connection was never established, so the request certainly did not reach the provider.
_NOT_SENT = {'ConnectError', 'ConnectTimeout', 'PoolTimeout'}
# The provider answered with a refusal; a second attempt can help only for these.
_RETRY_HTTP = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class ModelChoice:
    model: str
    effort: str | None
    timeout: float
    attempts: int


def main_model(settings: Settings) -> ModelChoice:
    if settings.debug:
        return ModelChoice(DEBUG_MODEL, DEBUG_EFFORT, DEBUG_TIMEOUT, 2)
    if not settings.allow_expensive_model:
        raise ConfigError('Дорогая модель не разрешена')
    return ModelChoice(EXPENSIVE_MODEL, EXPENSIVE_EFFORT, EXPENSIVE_TIMEOUT, 1)


def helper_model(name: str, timeout: float) -> ModelChoice:
    """Cheap helper models do not accept reasoning_effort."""
    return ModelChoice(name, DEBUG_EFFORT if name == DEBUG_MODEL else None, timeout, 1)


def used_models(settings: Settings) -> list[str]:
    models = [main_model(settings).model]
    if settings.facts_enabled:
        models.append(settings.facts_model)
    if settings.query_rewrite:
        models.append(settings.rewrite_model)
    return list(dict.fromkeys(models))


def check_model_policy(settings: Settings, prices: dict[str, ModelPrice]) -> None:
    for model in used_models(settings):
        if price_for(model, prices) is None:
            raise ConfigError(f'Нет тарифа для модели {model}')
        if model.startswith(EXPENSIVE_MODEL) and not settings.allow_expensive_model:
            raise ConfigError(f'Дорогая модель {model} не разрешена')


def price_for(model: str | None, prices: dict[str, ModelPrice]) -> ModelPrice | None:
    """Exact tariff or the tariff of the dated snapshot's family (gpt-x-2026-01-01)."""
    if not model:
        return None
    if model in prices:
        return prices[model]
    for family in sorted(prices, key=len, reverse=True):
        if model.startswith(family + '-') and model[len(family) + 1:len(family) + 5].isdigit():
            return prices[family]
    return None


@dataclass(frozen=True)
class Usage:
    """Provider numbers as is; ``None`` means the provider did not report the value."""
    input: int | None = None
    cached: int | None = None
    output: int | None = None
    total: int | None = None
    cache_write: int | None = None

    @classmethod
    def from_response(cls, response: Any) -> 'Usage':
        usage = getattr(response, 'usage', None)
        details = getattr(usage, 'prompt_tokens_details', None)

        def number(source, name):
            value = getattr(source, name, None)
            return value if type(value) is int and value >= 0 else None

        return cls(number(usage, 'prompt_tokens'), number(details, 'cached_tokens'),
                   number(usage, 'completion_tokens'), number(usage, 'total_tokens'),
                   number(details, 'cache_write_tokens'))


def cost_usd(usage: Usage, price: ModelPrice | None) -> Decimal | None:
    """Cached and cache-write tokens are parts of the input and are never added twice."""
    if price is None or usage.input is None or usage.output is None:
        return None
    cached = min(usage.input, usage.cached or 0)
    written = min(usage.input - cached, usage.cache_write or 0)
    total = ((usage.input - cached - written) * price.input + cached * price.cached_input
             + written * price.cache_write + usage.output * price.output) / MILLION
    return total.quantize(USD_QUANTUM, rounding=ROUND_HALF_UP)


class CallFailed(RuntimeError):
    """``outcome``: rejected, not_sent, unknown, empty or not_allowed."""

    def __init__(self, outcome: str):
        super().__init__(outcome)
        self.outcome = outcome


def _classify(exc: BaseException) -> tuple[str, bool]:
    """(ledger status, may be repeated). An unclear result is never repeated: it may be billed."""
    if isinstance(exc, openai.APIStatusError):
        return 'rejected', exc.status_code in _RETRY_HTTP
    cause = exc
    while cause is not None:
        if type(cause).__name__ in _NOT_SENT:
            return 'not_sent', True
        cause = cause.__cause__ or cause.__context__
    return 'unknown', False


class PaidCaller:
    def __init__(self, completions, ledger, prices: dict[str, ModelPrice], *, sleep=asyncio.sleep):
        self._completions = completions
        self._ledger = ledger
        self._prices = prices
        self._sleep = sleep

    async def complete(self, message_id: int, event_id: str, kind: str, choice: ModelChoice,
                       messages: list[dict], *, max_output: int | None = None) -> str:
        """Return the answer text. The ledger row is committed before every request is sent."""
        params: dict[str, Any] = {'model': choice.model, 'messages': messages}
        if choice.effort is not None:
            params['reasoning_effort'] = choice.effort
        if max_output is not None:
            params['max_completion_tokens'] = max_output
        for attempt in range(1, choice.attempts + 1):
            key = f'{event_id}:{kind}:{attempt}'
            # A database error propagates from here: no ledger row means no paid call.
            if not await self._ledger.begin_call(message_id, kind, key, choice.model):
                raise CallFailed('not_allowed')
            try:
                response = await asyncio.wait_for(self._completions.create(**params), choice.timeout)
            except asyncio.CancelledError:
                await self._finish(key, 'unknown')
                raise
            except Exception as exc:
                status, repeat = _classify(exc)
                log.warning('call kind=%s model=%s attempt=%d outcome=%s class=%s http=%s', kind, choice.model,
                            attempt, status, type(exc).__name__, getattr(exc, 'status_code', None))
                await self._finish(key, status)
                if repeat and attempt < choice.attempts:
                    await self._sleep(1)
                    continue
                raise CallFailed(status) from None
            return await self._accept(key, kind, choice, response)
        raise CallFailed('rejected')

    async def _accept(self, key: str, kind: str, choice: ModelChoice, response: Any) -> str:
        usage = Usage.from_response(response)
        actual = getattr(response, 'model', None)
        actual = actual if isinstance(actual, str) and actual else choice.model
        if not actual.startswith(choice.model):
            log.error('call kind=%s requested=%s but provider used another model', kind, choice.model)
        try:
            text = (response.choices[0].message.content or '').strip()
        except (AttributeError, IndexError, TypeError):
            text = ''
        cost = cost_usd(usage, price_for(actual, self._prices))
        await self._finish(key, 'ok' if text else 'empty', usage, cost, actual)
        log.info('call kind=%s model=%s outcome=%s input=%s cached=%s output=%s cost_usd=%s', kind, actual,
                 'ok' if text else 'empty', usage.input, usage.cached, usage.output, cost)
        if not text:
            raise CallFailed('empty')
        return text

    async def _finish(self, key, status, usage: Usage = Usage(), cost=None, model=None) -> None:
        """The money is already spent, so a ledger failure must not lose the answer."""
        for delay in (0.5, 2, None):
            try:
                await self._ledger.finish_call(key, status, usage, cost, model)
                return
            except Exception as exc:
                log.error('ledger update failed class=%s', type(exc).__name__)
                if delay is not None:
                    await self._sleep(delay)


def build_openai_client(api_key: str) -> openai.AsyncOpenAI:
    # Everything explicit: the SDK must not pick a base URL or organization from the environment.
    return openai.AsyncOpenAI(api_key=api_key, base_url='https://api.openai.com/v1', organization=None,
                              max_retries=0, timeout=EXPENSIVE_TIMEOUT)


async def missing_models(client: openai.AsyncOpenAI, models: list[str]) -> list[str]:
    """Free check of model access (GET /v1/models/{id})."""
    missing = []
    for model in models:
        try:
            await client.models.retrieve(model, timeout=20)
        except (openai.NotFoundError, openai.PermissionDeniedError):
            missing.append(model)
    return missing
