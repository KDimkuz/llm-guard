"""Обвязка вокруг LLM: структурированный ответ, ретраи, бюджет, фолбэк.

Модель в проде должна вести себя предсказуемо, а не «обычно нормально
отвечает». Этот модуль — про четыре вещи, которых почти всегда не хватает
в коде, написанном вокруг одного удачного промпта:

1. Ответ разбирается по схеме, а не регуляркой по тексту.
2. Невалидный ответ возвращается модели с описанием ошибки — она чинит сама.
3. Расход токенов ограничен сверху, иначе один зацикленный диалог съедает бюджет.
4. Когда починить не удалось, вызывается фолбэк, а не летит исключение в лицо
   пользователю.

Провайдер абстрагирован протоколом `LLMClient`: подключается любой SDK,
тесты обходятся без сети.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Модели любят обернуть JSON в ```json ... ``` даже когда их просили не делать.
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class BudgetExceeded(RuntimeError):
    """Лимит токенов исчерпан — дальнейшие вызовы запрещены."""


class ValidationFailed(RuntimeError):
    """Модель не смогла выдать валидный ответ за отведённое число попыток."""

    def __init__(self, attempts: int, last_error: str, raw: str) -> None:
        super().__init__(
            f"Не удалось получить валидный ответ за {attempts} попыт(ки): {last_error}"
        )
        self.attempts = attempts
        self.last_error = last_error
        self.raw = raw


@dataclass
class Usage:
    """Счётчик расхода. Один на приложение или один на диалог — как удобнее."""

    limit: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def remaining(self) -> int | None:
        return None if self.limit is None else max(0, self.limit - self.total)

    def check(self) -> None:
        if self.limit is not None and self.total >= self.limit:
            raise BudgetExceeded(
                f"Израсходовано {self.total} из {self.limit} токенов"
            )

    def add(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.calls += 1


@dataclass
class Reply:
    """Сырой ответ провайдера, приведённый к общему виду."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    """Минимум, который должен уметь провайдер.

    Намеренно узкий: чем меньше поверхность, тем проще подменить провайдера
    и тем меньше кода в тестах.
    """

    async def complete(self, messages: list[dict[str, str]]) -> Reply: ...


@dataclass
class Guard:
    """Обёртка над клиентом LLM с валидацией, ретраями и учётом расхода.

    Args:
        client: Реализация `LLMClient`.
        usage: Счётчик расхода. Общий на несколько Guard — считается вместе.
        max_attempts: Сколько раз просить модель исправиться. 1 — без ретраев.
    """

    client: LLMClient
    usage: Usage = field(default_factory=Usage)
    max_attempts: int = 3

    async def structured(
        self,
        prompt: str,
        *,
        parse: Callable[[dict[str, Any]], T],
        system: str | None = None,
        fallback: Callable[[ValidationFailed], T] | None = None,
    ) -> T:
        """Получает от модели JSON, разбирает его функцией `parse`.

        `parse` должна бросить исключение на негодных данных — её текст
        уйдёт модели как замечание. Подходит и голая функция, и
        `MyModel.model_validate` из Pydantic.

        Если за `max_attempts` попыток валидного ответа нет, вызывается
        `fallback`. Без него бросается `ValidationFailed`.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_error = ""
        raw = ""

        for attempt in range(1, self.max_attempts + 1):
            self.usage.check()
            reply = await self.client.complete(messages)
            self.usage.add(reply.prompt_tokens, reply.completion_tokens)
            raw = reply.text

            try:
                return parse(_extract_json(raw))
            except Exception as exc:  # noqa: BLE001 — сюда прилетает что угодно
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Попытка %s/%s не прошла валидацию: %s",
                    attempt,
                    self.max_attempts,
                    last_error,
                )
                if attempt == self.max_attempts:
                    break
                # Возвращаем модели её же ответ и замечание — так она чинит
                # конкретную ошибку, а не генерирует заново вслепую.
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Ответ не прошёл проверку: {last_error}\n"
                            "Верни исправленный JSON. Только JSON, без пояснений "
                            "и без markdown-обрамления."
                        ),
                    }
                )

        failure = ValidationFailed(self.max_attempts, last_error, raw)
        if fallback is not None:
            logger.error("Валидация провалена, ухожу в фолбэк: %s", last_error)
            return fallback(failure)
        raise failure


def _extract_json(text: str) -> dict[str, Any]:
    """Достаёт объект JSON из ответа модели.

    Терпит markdown-обрамление и болтовню вокруг: инструкция «только JSON»
    соблюдается не всегда, а ронять диалог из-за лишней вводной фразы глупо.
    """
    candidate = text.strip()

    fenced = _FENCE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("В ответе нет объекта JSON") from None
        parsed = json.loads(candidate[start : end + 1])

    if not isinstance(parsed, dict):
        raise TypeError(f"Ожидался объект, получен {type(parsed).__name__}")
    return parsed
