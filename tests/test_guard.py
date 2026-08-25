"""Тесты на поведение при плохих ответах модели.

Главное, что здесь проверяется, — что модель получает шанс исправиться и что
этот шанс конечен. Плюс что бюджет действительно останавливает вызовы, а не
считается постфактум.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from llm_guard import BudgetExceeded, Guard, Reply, Usage, ValidationFailed
from llm_guard.guard import _extract_json


@dataclass
class FakeLLM:
    """Отдаёт заранее заданные ответы по очереди и пишет, что ей прислали."""

    replies: list[str]
    seen: list[list[dict[str, str]]] = field(default_factory=list)
    tokens: tuple[int, int] = (10, 5)

    async def complete(self, messages: list[dict[str, str]]) -> Reply:
        self.seen.append(list(messages))
        text = self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]
        return Reply(text, self.tokens[0], self.tokens[1])


def parse_person(data: dict) -> dict:
    """Простейшая схема: обязательные поля и типы."""
    if "name" not in data:
        raise ValueError("нет поля name")
    if not isinstance(data.get("age"), int):
        raise TypeError("age должен быть целым числом")
    return data


# --- разбор ответа -----------------------------------------------------


def test_extract_plain_json():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_strips_markdown_fence():
    """Модель оборачивает JSON в ``` даже когда её просили не делать."""
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_survives_chatter_around_json():
    raw = 'Конечно! Вот результат:\n{"a": 1}\nЕсли нужно — уточню.'
    assert _extract_json(raw) == {"a": 1}


def test_extract_rejects_missing_json():
    with pytest.raises(ValueError, match="нет объекта JSON"):
        _extract_json("Извините, не могу помочь.")


def test_extract_rejects_array_at_top_level():
    with pytest.raises(TypeError, match="Ожидался объект"):
        _extract_json("[1, 2, 3]")


# --- ретраи ------------------------------------------------------------


async def test_valid_answer_costs_one_call():
    llm = FakeLLM(['{"name": "Иван", "age": 30}'])
    guard = Guard(llm)
    result = await guard.structured("кто это?", parse=parse_person)
    assert result["name"] == "Иван"
    assert guard.usage.calls == 1


async def test_model_gets_a_chance_to_fix_itself():
    llm = FakeLLM(['{"name": "Иван"}', '{"name": "Иван", "age": 30}'])
    guard = Guard(llm)
    result = await guard.structured("кто это?", parse=parse_person)
    assert result["age"] == 30
    assert guard.usage.calls == 2


async def test_retry_message_names_the_actual_error():
    """Модель чинит конкретную ошибку, а не генерирует заново вслепую."""
    llm = FakeLLM(['{"name": "Иван"}', '{"name": "Иван", "age": 30}'])
    await Guard(llm).structured("кто это?", parse=parse_person)

    second_call = llm.seen[1]
    assert second_call[-2]["role"] == "assistant"
    assert "age должен быть целым" in second_call[-1]["content"]


async def test_attempts_are_finite():
    llm = FakeLLM(['{"name": "Иван"}'])
    guard = Guard(llm, max_attempts=3)
    with pytest.raises(ValidationFailed) as exc:
        await guard.structured("кто это?", parse=parse_person)
    assert exc.value.attempts == 3
    assert guard.usage.calls == 3


async def test_max_attempts_one_disables_retries():
    llm = FakeLLM(['не json'])
    guard = Guard(llm, max_attempts=1)
    with pytest.raises(ValidationFailed):
        await guard.structured("кто это?", parse=parse_person)
    assert guard.usage.calls == 1


# --- фолбэк ------------------------------------------------------------


async def test_fallback_replaces_exception():
    llm = FakeLLM(['мусор'])
    guard = Guard(llm, max_attempts=2)
    result = await guard.structured(
        "кто это?",
        parse=parse_person,
        fallback=lambda _: {"name": "не определено", "age": 0},
    )
    assert result["name"] == "не определено"


async def test_fallback_sees_raw_answer():
    """Фолбэку нужен исходный текст — иначе его нечем логировать и разбирать."""
    llm = FakeLLM(['совсем не json'])
    captured: dict = {}

    def fallback(err: ValidationFailed) -> dict:
        captured["raw"] = err.raw
        captured["error"] = err.last_error
        return {}

    await Guard(llm, max_attempts=1).structured(
        "кто это?", parse=parse_person, fallback=fallback
    )
    assert captured["raw"] == "совсем не json"
    assert "нет объекта JSON" in captured["error"]


# --- бюджет ------------------------------------------------------------


async def test_budget_blocks_before_the_call_not_after():
    """Проверка до вызова: иначе лимит узнаём, уже потратив деньги."""
    llm = FakeLLM(['{"name": "Иван", "age": 30}'])
    guard = Guard(llm, usage=Usage(limit=10))
    guard.usage.add(prompt=10, completion=0)

    with pytest.raises(BudgetExceeded, match="10 из 10"):
        await guard.structured("кто это?", parse=parse_person)
    assert llm.seen == []


async def test_budget_stops_retry_loop():
    """Зацикленный диалог не должен съедать бюджет до конца."""
    llm = FakeLLM(['{"name": "Иван"}'])
    guard = Guard(llm, usage=Usage(limit=40), max_attempts=10)

    with pytest.raises(BudgetExceeded):
        await guard.structured("кто это?", parse=parse_person)
    assert guard.usage.calls < 10


async def test_usage_is_shared_between_guards():
    """Общий счётчик: несколько Guard в одном диалоге тратят один бюджет."""
    usage = Usage(limit=1000)
    a = Guard(FakeLLM(['{"name": "А", "age": 1}']), usage=usage)
    b = Guard(FakeLLM(['{"name": "Б", "age": 2}']), usage=usage)

    await a.structured("?", parse=parse_person)
    await b.structured("?", parse=parse_person)

    assert usage.calls == 2
    assert usage.total == 30
    assert usage.remaining == 970


def test_usage_without_limit_never_blocks():
    usage = Usage()
    usage.add(prompt=10**9, completion=10**9)
    usage.check()
    assert usage.remaining is None


async def test_system_prompt_goes_first():
    llm = FakeLLM(['{"name": "Иван", "age": 30}'])
    await Guard(llm).structured("кто это?", parse=parse_person, system="Ты аналитик.")
    assert llm.seen[0][0] == {"role": "system", "content": "Ты аналитик."}
