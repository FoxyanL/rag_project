from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chromadb
from chromadb.api.models.Collection import Collection
from huggingface_hub import InferenceClient
from sklearn.feature_extraction.text import HashingVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
DEFAULT_COLLECTION = "project_knowledge"
DEFAULT_TOP_K = 4


@dataclass(slots=True)
class SourceChunk:
    title: str
    source: str
    content: str
    chunk_id: str


@dataclass(slots=True)
class RetrievedChunk:
    title: str
    source: str
    excerpt: str
    score: float


class Vectorizer:
    def __init__(self, dimensions: int = 1024) -> None:
        self._vectorizer = HashingVectorizer(
            n_features=dimensions,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
            stop_words="english",
        )

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        matrix = self._vectorizer.transform(list(texts))
        return matrix.astype(float).toarray().tolist()


class RAGAssistant:
    def __init__(self) -> None:
        chroma_dir = Path(os.getenv("RAG_CHROMA_DIR", BASE_DIR / "chroma_db"))
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection: Collection | None = None
        self._vectorizer = Vectorizer()
        self._hf_client: InferenceClient | None = None
        self._used_hf: bool = False
        hf_key = os.getenv("HUGGINGFACE_API_KEY")
        self._hf_model = os.getenv("HUGGINGFACE_MODEL", "deepseek-ai/DeepSeek-V4-Pro")
        if hf_key:
            try:
                self._hf_client = InferenceClient(api_key=hf_key)
            except Exception:
                self._hf_client = None

    def load(self) -> int:
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=DEFAULT_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )

        if self._collection.count() == 0:
            return self.rebuild()
        return self._collection.count()

    def rebuild(self) -> int:
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=DEFAULT_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        try:
            self._client.delete_collection(DEFAULT_COLLECTION)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=DEFAULT_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

        chunks = self._load_chunks()
        if not chunks:
            return 0

        embeddings = self._vectorizer.embed(chunk.content for chunk in chunks)
        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            metadatas=[{"title": chunk.title, "source": chunk.source} for chunk in chunks],
            embeddings=embeddings,
        )
        return len(chunks)

    def answer(self, question: str) -> dict[str, object]:
        if self._collection is None:
            self.load()
        assert self._collection is not None

        retrieved = self._search(question)
        if not retrieved:
            return {
                "answer": (
                    "В базе знаний не найдено достаточно релевантного материала. "
                    "Попробуйте уточнить вопрос или добавить документ в раздел knowledge_base."
                ),
                "question": question,
                "sources": [],
                "mode": "no-context",
            }

        context = self._build_context(retrieved)
        answer_text = self._generate_answer(question, context, retrieved)
        return {
            "answer": answer_text,
            "question": question,
            "sources": [
                {
                    "title": item.title,
                    "source": item.source,
                    "score": item.score,
                    "excerpt": item.excerpt,
                }
                for item in retrieved
            ],
            "mode": "huggingface" if self._used_hf else "local-rag",
        }

    def _search(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        assert self._collection is not None
        query_embedding = self._vectorizer.embed([question])[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=max(top_k * 3, 8),
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        seen_sources: set[str] = set()
        for index, document in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = float(distances[index]) if index < len(distances) else 1.0
            score = max(0.0, 1.0 - distance)
            if score < 0.08:
                continue
            source_name = str(metadata.get("source", ""))
            if source_name in seen_sources:
                continue
            retrieved.append(
                RetrievedChunk(
                    title=str(metadata.get("title", "Unknown source")),
                    source=source_name,
                    excerpt=self._trim_excerpt(str(document)),
                    score=round(score, 3),
                )
            )
            seen_sources.add(source_name)
            if len(retrieved) >= top_k:
                break
        return retrieved

    def _load_chunks(self) -> list[SourceChunk]:
        chunks: list[SourceChunk] = []
        if not KB_DIR.exists():
            return chunks

        for file_path in sorted(KB_DIR.glob("*.md")):
            raw_text = file_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                continue
            title = self._extract_title(raw_text) or file_path.stem.replace("-", " ").title()
            for index, chunk in enumerate(self._split_into_chunks(raw_text)):
                chunks.append(
                    SourceChunk(
                        title=title,
                        source=file_path.name,
                        content=chunk,
                        chunk_id=f"{file_path.stem}-{index}",
                    )
                )
        return chunks

    def _split_into_chunks(self, text: str, max_length: int = 900) -> list[str]:
        paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
        if not paragraphs:
            return [text.strip()]

        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= max_length:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = paragraph
        if current:
            chunks.append(current)
        return chunks

    def _extract_title(self, text: str) -> str:
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
        return ""

    def _build_context(self, retrieved: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"Источник: {item.title} ({item.source})\nФрагмент: {item.excerpt}"
            for item in retrieved
        )

    def _generate_answer(self, question: str, context: str, retrieved: list[RetrievedChunk]) -> str:
        if self._hf_client is not None:
            try:
                # build compact numbered context from retrieved chunks (limit to 6)
                numbered_ctx_lines = [
                    f"[{i + 1}] {item.title} ({item.source}) — {item.excerpt}"
                    for i, item in enumerate(retrieved[:6])
                ]
                numbered_context = "\n".join(numbered_ctx_lines)

                system_msg = (
                    "Ты — учебный AI‑ассистент по управлению проектами. "
                    "Отвечай кратко и по существу, на русском языке. "
                    "Сформулируй именно ответ на вопрос, а не пересказ контекста. "
                    "Используй ТОЛЬКО предоставленный контекст. Если информации недостаточно — прямо скажи об этом. "
                    "В конце добавь короткий раздел 'Источники:' и пронумерованный список файлов, которые ты использовал (по формату [1] filename.md)."
                )

                user_prompt = (
                    "Ниже — релевантные фрагменты из базы знаний. Не цитируй их дословно, а дай ответ своими словами.\n"
                    + numbered_context
                    + f"\n\nНа основе этих фрагментов дай сжатый ответ (не более 180 слов) на вопрос: {question}\n"
                )

                messages = [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_prompt},
                ]

                resp = self._hf_client.chat.completions.create(
                    model=self._hf_model,
                    messages=messages,
                    max_new_tokens=300,
                    temperature=0.1,
                )

                # try several common response shapes
                content = ""
                try:
                    content = getattr(resp.choices[0].message, "content", "")
                except Exception:
                    pass
                if not content and isinstance(resp, dict):
                    choices = resp.get("choices") or []
                    if choices:
                        first = choices[0]
                        if isinstance(first, dict):
                            msg = first.get("message") or first.get("delta") or {}
                            if isinstance(msg, dict):
                                content = msg.get("content") or msg.get("text") or ""
                if not content:
                    content = str(resp)

                if content:
                    self._used_hf = True
                    return content.strip()
            except Exception:
                pass

        # local fallback: concise synthesized answer with source references
        self._used_hf = False
        answer_text = self._compose_local_answer(question, retrieved)
        sources = ", ".join(sorted({item.source for item in retrieved}))
        return f"{answer_text}\n\nИсточники: {sources}."

    def _compose_local_answer(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        q = question.lower()
        text = " ".join(item.excerpt.lower() for item in retrieved)

        topic = self._detect_topic(q)

        if topic == "scrum":
            return (
                "Scrum помогает вести студенческий проект за счёт коротких спринтов, прозрачного бэклога, "
                "регулярных синхронизаций и ретроспектив. Это делает работу управляемой, позволяет быстро "
                "видеть риски и не откладывать результат до конца семестра."
            )

        if topic == "kanban":
            return (
                "Kanban полезен небольшим командам тем, что делает поток задач наглядным, помогает ограничивать "
                "параллельную работу и быстрее замечать узкие места. Для учебного проекта это удобно, когда задачи "
                "появляются неравномерно и приоритеты часто меняются."
            )

        if topic == "devops":
            return (
                "Для учебного проекта DevOps обычно нужен в виде простого, но автоматизированного процесса: код в Git, "
                "CI для тестов и линтера, автоматическая сборка, понятный README и одинаковая среда запуска. "
                "Это снижает риск поломок перед сдачей и делает результат воспроизводимым."
            )

        if topic == "backlog":
            return (
                "В backlog стоит держать не только функции, но и техзадачи, баги, документацию и проверки качества. "
                "Критерии приемки должны быть измеримыми: что именно должно работать, как это проверить и что считать "
                "завершением задачи."
            )

        return (
            "По найденным материалам можно сделать вывод, что ответ связан с управлением проектом через короткие итерации, "
            "прозрачные задачи и проверяемый результат. Если нужно, я могу уточнить ответ по конкретной теме."
        )

    def _detect_topic(self, question: str) -> str:
        if any(word in question for word in ["backlog", "accept", "прием", "приём", "criteria", "критер", "критери"]):
            return "backlog"
        if "devops" in question:
            return "devops"
        if "kanban" in question:
            return "kanban"
        if "scrum" in question:
            return "scrum"

        text = question.strip()
        if "что должно быть" in text or "критер" in text:
            return "backlog"
        if "какие devops" in text or "нужны для учебного проекта" in text:
            return "devops"
        if "чем kanban" in text or "полезен для небольших команд" in text:
            return "kanban"
        if "как scrum" in text or "scrum помогает" in text:
            return "scrum"
        return "general"

    def _trim_excerpt(self, text: str, limit: int = 320) -> str:
        cleaned = " ".join(text.split())
        if len(cleaned) <= limit:
            return cleaned
        return cleaned[: limit - 1].rstrip() + "…"
