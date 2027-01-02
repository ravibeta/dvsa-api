"""pgvector table of frame documents, one row per (account, video, frame).

A video's rows come from one source at a time: its 3D reconstruction's keyframes
(``frame_0012``) or, without one, its extracted frames (``frame12``); see :mod:`.indexer`.

Uses ``psycopg2`` (already a dependency) and plain SQL; vectors are passed as pgvector text
literals with a ``::vector`` cast, so no extra client package is needed. The table lives in its
own database (``DVSA_PGVECTOR_URL``), not Django's, and is created on first use. Every query is
filtered by account and video in SQL.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

from . import setting

logger = logging.getLogger("apps.azure")

TABLE = "dvsa_frame_docs"
_ready: set = set()


class StoreUnavailable(RuntimeError):
    pass


def _url() -> str:
    url = str(setting("DVSA_PGVECTOR_URL", ""))
    if not url:
        raise StoreUnavailable("DVSA_PGVECTOR_URL is not set")
    return url


@contextmanager
def connect():
    import psycopg2  # noqa: PLC0415

    try:
        conn = psycopg2.connect(_url(), connect_timeout=3)
    except psycopg2.Error as exc:
        raise StoreUnavailable(f"pgvector unreachable: {type(exc).__name__}") from exc
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _vec(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(v):.6f}" for v in values) + "]"


def ensure_schema(dim: int) -> None:
    if dim in _ready:
        return
    with connect() as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                account_id text NOT NULL,
                video_id   text NOT NULL,
                frame      text NOT NULL,
                t          real,
                content    text NOT NULL,
                model      text NOT NULL,
                embedding  vector({int(dim)}) NOT NULL,
                updated_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (account_id, video_id, frame)
            )""")
        cur.execute(f"CREATE INDEX IF NOT EXISTS {TABLE}_hnsw ON {TABLE} "
                    "USING hnsw (embedding vector_cosine_ops)")
    _ready.add(dim)


def upsert(account_id, video_id, rows: List[Dict[str, Any]], model: str) -> int:
    """Insert or replace ``rows`` (``frame``, ``t``, ``content``, ``embedding``)."""
    if not rows:
        return 0
    ensure_schema(len(rows[0]["embedding"]))
    with connect() as conn, conn.cursor() as cur:
        for row in rows:
            cur.execute(
                f"""INSERT INTO {TABLE} (account_id, video_id, frame, t, content, model, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (account_id, video_id, frame) DO UPDATE SET
                      t = EXCLUDED.t, content = EXCLUDED.content, model = EXCLUDED.model,
                      embedding = EXCLUDED.embedding, updated_at = now()""",
                (str(account_id), str(video_id), row["frame"], row.get("t"), row["content"], model,
                 _vec(row["embedding"])))
    return len(rows)


def count(account_id, video_id, model: Optional[str] = None) -> int:
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (TABLE,))
            if cur.fetchone()[0] is None:
                return 0
            sql = f"SELECT count(*) FROM {TABLE} WHERE account_id = %s AND video_id = %s"
            args: list = [str(account_id), str(video_id)]
            if model:
                sql += " AND model = %s"
                args.append(model)
            cur.execute(sql, args)
            return int(cur.fetchone()[0])
    except StoreUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.info("local rag: count failed: %s", type(exc).__name__)
        return 0


def search(account_id, video_id, embedding: List[float], k: int = 6) -> List[Dict[str, Any]]:
    """The ``k`` rows of this account's video closest to ``embedding`` (cosine)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"""SELECT frame, t, content, 1 - (embedding <=> %s::vector) AS score
                FROM {TABLE} WHERE account_id = %s AND video_id = %s
                ORDER BY embedding <=> %s::vector LIMIT %s""",
            (_vec(embedding), str(account_id), str(video_id), _vec(embedding), int(k)))
        return [{"frame": f, "t": t, "content": c, "score": float(s)} for f, t, c, s in cur.fetchall()]


def get(account_id, video_id, frames: List[str]) -> List[Dict[str, Any]]:
    """The stored rows of these keyframes of this account's video (in the order of ``frames``)."""
    if not frames:
        return []
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT frame, t, content FROM {TABLE} WHERE account_id = %s AND video_id = %s "
                    "AND frame = ANY(%s)", (str(account_id), str(video_id), list(frames)))
        rows = {f: {"frame": f, "t": t, "content": c} for f, t, c in cur.fetchall()}
    return [rows[f] for f in frames if f in rows]


def frame_ids(account_id, video_id) -> List[str]:
    """The frame ids stored for this account's video (which frames the index was built from)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (TABLE,))
        if cur.fetchone()[0] is None:
            return []
        cur.execute(f"SELECT frame FROM {TABLE} WHERE account_id = %s AND video_id = %s",
                    (str(account_id), str(video_id)))
        return [f for (f,) in cur.fetchall()]


def delete_video(account_id, video_id) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (TABLE,))
        if cur.fetchone()[0] is not None:
            cur.execute(f"DELETE FROM {TABLE} WHERE account_id = %s AND video_id = %s",
                        (str(account_id), str(video_id)))


def rows(account_id, video_id) -> List[Dict[str, Any]]:
    """Every stored row of this account's video, embedding included (for the blob snapshot)."""
    import json  # noqa: PLC0415

    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (TABLE,))
        if cur.fetchone()[0] is None:
            return []
        cur.execute(f"SELECT frame, t, content, model, embedding::text FROM {TABLE} "
                    "WHERE account_id = %s AND video_id = %s ORDER BY frame", (str(account_id), str(video_id)))
        return [{"frame": f, "t": t, "content": c, "model": m, "embedding": json.loads(e)}
                for f, t, c, m, e in cur.fetchall()]
