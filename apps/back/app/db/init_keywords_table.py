"""`uv run init-keywords`: bring the keywords table in line with the IPTC topics file.

Idempotent. A topic is embedded only when it is new, has no stored embedding, or its embedding text changed
(label, definition, synonyms or any ancestor's label). Only new or changed rows are written, parents first.
"""

import json
from logging import Logger
from typing import Callable, Optional

import psycopg
from langchain_huggingface import HuggingFaceEmbeddings
from psycopg.rows import dict_row

from ..core.config import settings
from ..core.paths import KEYWORDS_DATA_PATH
from ..llm.embedding import embed_texts, keyword_dicts_to_text
from ..packages import get_logger
from .connect_db import connect_to_postgres
from .schema import TABLE_NAMES

Embed = Callable[[list[str]], list[list[float]]]

_UPSERT = f"""
    INSERT INTO {TABLE_NAMES['keywords']} (source_id, label, definition, parent_id, synonyms, keyword_type, embedding)
    VALUES (%s, %s, %s, %s, %s, 'iptc_media_topic', %s)
    ON CONFLICT (source_id) DO UPDATE SET
        label = EXCLUDED.label, definition = EXCLUDED.definition, parent_id = EXCLUDED.parent_id,
        synonyms = EXCLUDED.synonyms, keyword_type = EXCLUDED.keyword_type,
        embedding = COALESCE(EXCLUDED.embedding, {TABLE_NAMES['keywords']}.embedding)
    RETURNING id
"""


def _depth(source_id: str, topics: dict) -> int:
    depth, parent = 0, topics[source_id].get("parent")
    while parent in topics and depth <= len(topics):
        depth, parent = depth + 1, topics[parent].get("parent")
    return depth


def sync_keywords(conn: psycopg.Connection, topics: dict[str, dict], embed: Embed,
                  logger: Optional[Logger] = None) -> dict[str, int]:
    """Upsert `topics` ({source_id: {label, definition, synonyms, parent}}). Returns what was done."""
    cursor = conn.cursor(row_factory=dict_row)
    cursor.execute(f"""
        SELECT k.id, k.source_id, k.label, k.definition, k.synonyms, p.source_id AS parent,
               k.embedding IS NOT NULL AS embedded
        FROM {TABLE_NAMES['keywords']} k LEFT JOIN {TABLE_NAMES['keywords']} p ON p.id = k.parent_id
        WHERE k.source_id = ANY(%s)""", (list(topics),))
    stored = {row["source_id"]: row for row in cursor.fetchall()}

    def fields(t: dict) -> tuple:
        return t["label"], t.get("definition"), list(t.get("synonyms") or []), t.get("parent")

    texts = dict(zip(topics, keyword_dicts_to_text(
        {s: {**t, "synonyms": t.get("synonyms") or []} for s, t in topics.items()}), strict=True))
    stored_texts = dict(zip(stored, keyword_dicts_to_text(
        {s: {"label": r["label"], "definition": r["definition"], "synonyms": r["synonyms"] or [],
             "parent": r["parent"]} for s, r in stored.items()}), strict=True))

    to_embed = [s for s in topics if s not in stored or not stored[s]["embedded"] or texts[s] != stored_texts[s]]
    to_write = set(to_embed) | {s for s in stored if fields(topics[s]) != fields(stored[s])}
    vectors = dict(zip(to_embed, embed([texts[s] for s in to_embed]), strict=True)) if to_embed else {}

    ids = {s: row["id"] for s, row in stored.items()}
    for source_id in sorted(to_write, key=lambda s: _depth(s, topics)):  # a parent's id exists before its children
        topic = topics[source_id]
        parent = topic.get("parent")
        cursor.execute(_UPSERT, (source_id, topic["label"], topic.get("definition"), ids.get(parent) if parent else None,
                                 list(topic.get("synonyms") or []), vectors.get(source_id)))
        ids[source_id] = cursor.fetchone()["id"]

    counts = {"inserted": len(set(topics) - set(stored)), "updated": len(to_write & set(stored)),
              "embedded": len(to_embed), "unchanged": len(set(topics) - to_write)}
    if logger:
        logger.info("Keywords synced: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return counts


def main():
    logger = get_logger("init_keywords_table")
    topics = json.loads(KEYWORDS_DATA_PATH.read_text(encoding="utf-8"))
    model: list[HuggingFaceEmbeddings] = []

    def embed(texts: list[str]) -> list[list[float]]:  # load the model only when something needs embedding
        if not model:
            model.append(HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL, encode_kwargs={
                "normalize_embeddings": True, "batch_size": settings.EMBEDDING_BATCH_SIZE}))
        logger.info(f"Embedding {len(texts)} keywords.")
        return embed_texts(texts, model[0])

    with connect_to_postgres() as conn:  # one transaction: all of the sync or none of it
        sync_keywords(conn, topics, embed, logger)


if __name__ == "__main__":
    main()
