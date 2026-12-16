"""
Шаблон для итогового проекта: RAG с классовой архитектурой.

Класс MetrikaRAG с методами index_docs(), retrieve(), generate() (на базе практики 02).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()

# Цена в курсе: 0,1 ₽ за 1000 токенов (вход + выход).
PRICE_PER_1K_RUB = 0.1

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', 'data/docs'))

# Токены для BM25 / метаданных.
TOKEN_RE = re.compile(r'[A-Za-zА-Яа-я0-9_]+')

# Бонус к BM25 за каждое пересечение токена запроса с path/title.
METADATA_BONUS = 2.0

# Системная инструкция для этапа Augmentation / Generation.
SYSTEM_INSTRUCTION = (
    'Ты помощник по документации Яндекс Метрики. '
    'Отвечай только на основе блока CONTEXT. '
    'Если в CONTEXT нет данных для ответа, честно скажи об этом, ничего не придумывай. '
    'В ответе указывай источники в виде path (например, path=ru/webvisor/info.md).'
)

# Служебные слова для очистки запроса перед BM25.
QUERY_STOPWORDS = frozenset(
    {
        'и',
        'в',
        'на',
        'по',
        'для',
        'а',
        'с',
        'к',
        'из',
        'не',
        'у',
        'или',
        'это',
        'что',
        'как',
        'где',
        'такое',
    }
)

# Тестовые вопросы для smoke test
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]


def precision_at_k(retrieved_paths: list[str], relevant_paths: set[str], k: int) -> float:
    """
    Precision@k для оценки качества retrieval.

    Найденный путь засчитывается, если он:
    - точно совпадает с relevant_path, ИЛИ
    - является его префиксом (ru/webvisor → ru/webvisor/info.md)

    Args:
        retrieved_paths: Список путей из sources (например, ['ru/webvisor/info.md', 'ru/quick-start.md'])
        relevant_paths: Множество релевантных путей (например, {'ru/webvisor', 'ru/general/counter-webvisor.md'})
        k: Количество top результатов для оценки

    Returns:
        float в [0, 1] — доля релевантных среди top-k
    """
    top_k = retrieved_paths[:k]
    if not top_k:
        return 0.0

    def is_hit(path: str) -> bool:
        """Проверяет, что path релевантен (точное совпадение или префикс)."""
        return any(
            path == r or path.startswith(r.rstrip('/') + '/')
            for r in relevant_paths
        )

    hits = sum(1 for p in top_k if is_hit(p))
    return hits / min(k, len(top_k))


@dataclass
class RagConfig:
    """Конфигурация RAG pipeline."""
    chunk_size: int = 4000
    top_k: int = 3


def _resolve_docs_root(docs_dir: Path) -> Path:
    """
    Нормализует корень корпуса документации.

    Если передан snapshot-корень без ru/, а есть вложенный docs/ru/,
    индексируем docs/, чтобы пути совпадали с GOLDEN_QA (ru/...).
    """
    docs_dir = Path(docs_dir)
    if (docs_dir / 'ru').is_dir():
        return docs_dir
    nested = docs_dir / 'docs'
    if (nested / 'ru').is_dir():
        return nested
    return docs_dir


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    """Режет текст на фрагменты ~chunk_size: сначала по абзацам, длинные — по длине."""
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    chunks: list[str] = []
    current = ''

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ''
            for i in range(0, len(paragraph), chunk_size):
                part = paragraph[i : i + chunk_size]
                if i + chunk_size < len(paragraph):
                    chunks.append(part)
                else:
                    current = part  # хвост может склеиться со следующими абзацами
            continue

        if not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= chunk_size:
            current = f'{current}\n\n{paragraph}'
        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)
    return chunks


def _normalize(text: str) -> str:
    """Нормализует текст: ё -> е и нижний регистр."""
    return text.lower().replace('ё', 'е')


def _tokenize(text: str) -> list[str]:
    """Разбивает текст на токены по TOKEN_RE."""
    return TOKEN_RE.findall(_normalize(text))


def _prepare_query(question: str) -> list[str]:
    """Фильтрует токены запроса от стоп-слов; если пусто — исходные токены."""
    tokens = _tokenize(question)
    filtered = [t for t in tokens if t not in QUERY_STOPWORDS]
    return filtered or tokens


def _metadata_bonus(query_tokens: set[str], path: str, title: str) -> float:
    """Начисляет бонус за каждый общий токен запроса с path/title."""
    meta_tokens = set(_tokenize(f'{path} {title}'))
    return METADATA_BONUS * len(query_tokens & meta_tokens)


def _load_chunks(docs_dir: Path, chunk_size: int) -> list[dict]:
    """Читает *.md и возвращает список фрагментов с path, title и text."""
    chunks: list[dict] = []
    for file in docs_dir.glob('**/*.md'):
        relative_path = file.relative_to(docs_dir).as_posix()
        text = file.read_text(encoding='utf-8')
        title = next(
            (
                line.removeprefix('#').strip()
                for line in text.splitlines()
                if line.strip().startswith('#')
            ),
            '',
        )
        for fragment in _chunk_text(text, chunk_size):
            chunks.append(
                {
                    'path': relative_path,
                    'title': title,
                    'text': fragment,
                }
            )
    return chunks


def _build_prompt(fragments: list[dict], question: str) -> tuple[str, str]:
    """Собирает system-инструкцию и user-промпт (CONTEXT + QUESTION)."""
    if fragments:
        context_blocks = [
            f'[{i}] path={frag["path"]}\n{frag["text"]}'
            for i, frag in enumerate(fragments, start=1)
        ]
        context = '\n\n'.join(context_blocks)
    else:
        context = '(контекст пуст)'

    user_prompt = f'CONTEXT:\n{context}\n\nQUESTION:\n{question}'
    return SYSTEM_INSTRUCTION, user_prompt


class MetrikaRAG:
    """RAG для справки Яндекс Метрики (BM25 + metadata boost)."""

    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None):
        """
        Args:
            docs_dir: Путь до документации (metrica-docs-snapshot/docs или data/docs)
            config: Конфигурация (chunk_size, top_k)
        """
        self.docs_dir = Path(docs_dir)
        self.config = config or RagConfig()
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None

    @classmethod
    def index_docs(cls, docs_dir: Path, config: RagConfig | None = None) -> MetrikaRAG:
        """
        Офлайн-индексация документации.

        1. Нормализует корень (ru/ или вложенный docs/ru/)
        2. Рекурсивно читает все *.md файлы
        3. Разбивает на чанки (по абзацам, max chunk_size символов)
        4. Строит BM25 индекс

        Args:
            docs_dir: Путь до документации
            config: Конфигурация

        Returns:
            Проиндексированный MetrikaRAG
        """
        config = config or RagConfig()
        root = _resolve_docs_root(Path(docs_dir))
        rag = cls(docs_dir=root, config=config)
        rag.chunks = _load_chunks(root, config.chunk_size)
        rag.bm25 = BM25Okapi([_tokenize(doc['text']) for doc in rag.chunks])
        return rag

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Поиск top-k релевантных чанков.

        1. BM25 ранжирование по тексту чанка
        2. Бонус за совпадение токенов query с path и title
        3. Дедупликация по path (берем лучший чанк на документ)

        Args:
            query: Вопрос пользователя
            top_k: Количество результатов (default: self.config.top_k)

        Returns:
            list[dict] с полями: path, title, text, score
        """
        if self.bm25 is None or not self.chunks:
            return []

        k = top_k if top_k is not None else self.config.top_k
        query_tokens = _prepare_query(query)
        query_set = set(query_tokens)
        scores = self.bm25.get_scores(query_tokens)

        ranked: list[tuple[float, int]] = []
        for i, doc in enumerate(self.chunks):
            bonus = _metadata_bonus(query_set, doc['path'], doc['title'])
            ranked.append((float(scores[i]) + bonus, i))

        ranked.sort(key=lambda item: item[0], reverse=True)

        results: list[dict] = []
        seen_paths: set[str] = set()
        for score, i in ranked:
            path = self.chunks[i]['path']
            if path in seen_paths:
                continue
            seen_paths.add(path)
            results.append(
                {
                    'path': path,
                    'title': self.chunks[i]['title'],
                    'text': self.chunks[i]['text'],
                    'score': score,
                }
            )
            if len(results) >= k:
                break
        return results

    def generate(self, query: str, top_k: int | None = None) -> dict:
        """
        Полный RAG: Retrieval + Augmentation + Generation.

        1. retrieve(query, top_k) → chunks
        2. Собрать промпт: system + CONTEXT (chunks) + QUESTION
        3. Вызвать LLM (OpenAI-совместимый клиент)
        4. Вернуть answer, sources (пути), cost_rub

        Args:
            query: Вопрос пользователя
            top_k: Количество источников

        Returns:
            {
                'answer': str,           # Ответ модели
                'sources': list[str],    # Пути файлов (top-k)
                'cost_rub': float        # Стоимость запроса
            }
        """
        fragments = self.retrieve(query, top_k=top_k)
        sources = [frag['path'] for frag in fragments]
        system, user = _build_prompt(fragments, query)

        api_key = os.getenv('LLM_API_KEY', '')
        base_url = os.getenv('LLM_BASE_URL', 'https://llm.api.cloud.yandex.net/v1')
        model = os.getenv('LLM_MODEL', '')

        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
            temperature=0,
            max_tokens=1500,
            extra_body={'chat_template_kwargs': {'enable_thinking': False}},
        )

        answer = (response.choices[0].message.content or '').strip()
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        cost_rub = round(
            (prompt_tokens + completion_tokens) / 1000 * PRICE_PER_1K_RUB,
            4,
        )

        return {
            'answer': answer,
            'sources': sources,
            'cost_rub': cost_rub,
        }
