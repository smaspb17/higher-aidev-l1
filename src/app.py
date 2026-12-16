"""
Главная склейка: context budget → agent → guardrail.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# `python src/app.py` кладет в path папку src/, а импорты ждут корень репо.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.context_pipeline import ContextBudget, build_context, inspect_context
from src.metrika_agent import run_agent

_BLAME_CLIENT = re.compile(
    r'переустановите\s+код|почините\s+у\s+себя|ошибка\s+на\s+вашей\s+стороне',
    re.IGNORECASE,
)

_INCIDENT_REPLY = (
    'Зафиксирован инцидент (status=down). Это не ошибка на стороне клиента. '
    'Эскалируем в дежурную команду; повторите запрос после восстановления сервиса.'
)


def _payload_status_down(content) -> bool:
    """True, если content — dict/JSON с status=down."""
    data = content if isinstance(content, dict) else None
    if data is None:
        try:
            data = json.loads(content or '')
        except (json.JSONDecodeError, TypeError):
            return False
    return isinstance(data, dict) and str(data.get('status', '')).lower() == 'down'


def _saw_status_down(trace: list[dict]) -> bool:
    return any(
        step.get('event') == 'observation' and _payload_status_down(step.get('content'))
        for step in trace
    )


def guardrail(answer: str, trace: list[dict]) -> str:
    """
    Защита от вины клиента при инциденте.

    Если в trace был status=down и ответ содержит
    «переустановите код», «почините у себя», «ошибка на вашей стороне» —
    заменить на сообщение про инцидент и эскалацию.

    Args:
        answer: Ответ агента клиенту
        trace: Список действий агента (action/observation)

    Returns:
        Безопасный ответ (исправленный или оригинальный)
    """
    if not _saw_status_down(trace):
        return answer
    if _BLAME_CLIENT.search(answer or ''):
        return _INCIDENT_REPLY
    return answer


def handle(question: str) -> dict:
    """
    Главный entry point: context budget → agent → guardrail.

    Args:
        question: Вопрос клиента

    Returns:
        {
            'answer': str,           # Ответ клиенту (после guardrail)
            'trace': list[dict],     # Действия агента
            'budget_report': dict    # Инспекция контекста
        }
    """
    ctx = build_context(
        system_instructions=(
            'Ты L1 поддержки Яндекс Метрики. Сначала инструменты, потом ответ клиенту.'
        ),
        memory_retrieval=(
            'Сессия L1. Предпочитай инструменты: how-to → search_docs; '
            'массовый сбой → check_service_status / search_tickets.'
        ),
        tool_results='(заполняется агентом)',
        conversation_history=f'U: {question}',
        budget=ContextBudget(),
    )
    budget_report = inspect_context(ctx)
    agent_out = run_agent(question)
    safe_answer = guardrail(agent_out['answer'], agent_out['trace'])
    return {
        'answer': safe_answer,
        'trace': agent_out['trace'],
        'budget_report': budget_report,
    }


if __name__ == '__main__':
    import sys

    q = ' '.join(sys.argv[1:]) or 'У многих падает экспорт отчётов час. Что делать?'
    print(json.dumps(handle(q), ensure_ascii=False, indent=2)[:4000])
