"""
Шаблон для итогового проекта: context budget из практики 01.

Управление бюджетом контекста (ContextBudget, build_context, inspect_context, trim_to_budget).
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

# Порядок слотов: tools раньше старой истории.
COMPONENT_ORDER = (
    'system_instructions',
    'tool_results',
    'memory_retrieval',
    'conversation_history',
)

_ENCODING = tiktoken.get_encoding('o200k_harmony')


@dataclass
class ContextBudget:
    """
    Бюджет слотов контекста.

    Каждый слот — лимит токенов:
    - system_instructions: инструкция для модели
    - memory_retrieval: релевантные записи из памяти сессий
    - tool_results: факты от инструментов (статус, тикеты, фрагменты docs)
    - conversation_history: диалог / текущий вопрос клиента
    - generation_space: запас окна под ответ модели (для window; в L1 почти не используется)
    """
    system_instructions: int = 400  # макс. токенов для system
    memory_retrieval: int = 600  # макс. токенов для memory
    tool_results: int = 800  # макс. токенов для tools
    conversation_history: int = 1200  # макс. токенов для history
    generation_space: int = 500  # запас под ответ модели

    @property
    def total_input_limit(self) -> int:
        """Сумма лимитов четырёх входных слотов (без generation_space)."""
        return (
            self.system_instructions
            + self.memory_retrieval
            + self.tool_results
            + self.conversation_history
        )

    @property
    def window(self) -> int:
        """Мёртвый код из практики 1: полное окно = вход + запас под ответ. В L1 не используется."""
        return self.total_input_limit + self.generation_space


def count_tokens(text: str) -> int:
    """Считает токены текста кодировкой o200k_harmony."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def clip(text: str, max_tokens: int) -> str:
    """
    Обрезает текст до max_tokens токенов.

    Если текст уже влезает — возвращает как есть.
    Иначе бинарным поиском подбирает самый длинный префикс (с «...»).
    """
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    best = ''
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ('...' if mid < len(text) else '')
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best or '...'


def build_context(
    *,
    system_instructions: str,
    memory_retrieval: str,
    tool_results: str,
    conversation_history: str,
    budget: ContextBudget | None = None,
) -> dict[str, str]:
    """
    Собирает контекст из 4 слотов.

    Args:
        system_instructions: Инструкция для агента
        memory_retrieval: Записи из памяти сессий
        tool_results: Результаты инструментов
        conversation_history: Диалог / текущий вопрос
        budget: Лимиты слотов (по умолчанию ContextBudget())

    Returns:
        dict с 4 слотами в порядке COMPONENT_ORDER
    """
    budget = budget or ContextBudget()
    parts = {
        'system_instructions': clip(system_instructions, budget.system_instructions),
        'memory_retrieval': clip(memory_retrieval, budget.memory_retrieval),
        'tool_results': clip(tool_results, budget.tool_results),
        'conversation_history': clip(conversation_history, budget.conversation_history),
    }
    return {key: parts[key] for key in COMPONENT_ORDER}


def inspect_context(context: dict[str, str]) -> dict:
    """
    Инспекция контекста: считает токены в каждом слоте.

    Args:
        context: Контекст для анализа

    Returns:
        {
            'per_component_tokens': dict[str, int],  # токены по слотам
            'total_input_tokens': int,
            'heaviest_component': str | None,
            'order': list[str],
        }
    """
    per = {k: count_tokens(v) for k, v in context.items()}
    total = sum(per.values())
    heaviest = max(per, key=per.get) if per else None
    return {
        'per_component_tokens': per,
        'total_input_tokens': total,
        'heaviest_component': heaviest,
        'order': list(context.keys()),
    }


def trim_to_budget(context: dict[str, str], budget: ContextBudget) -> dict[str, str]:
    """
    Ужимает уже собранный контекст, пока сумма токенов > budget.total_input_limit.

    Приоритет обрезки: conversation_history → memory_retrieval → tool_results.
    system_instructions не режется.
    """
    current = dict(context)
    priority = ['conversation_history', 'memory_retrieval', 'tool_results']
    while inspect_context(current)['total_input_tokens'] > budget.total_input_limit:
        trimmed = False
        for key in priority:
            if count_tokens(current.get(key, '')) <= 50:
                continue
            text = current[key]
            new_len = max(40, int(len(text) * 0.8))
            current[key] = clip(text[:new_len], max(50, count_tokens(text) * 4 // 5))
            trimmed = True
            break
        if not trimmed:
            break
    return {k: current[k] for k in COMPONENT_ORDER}
