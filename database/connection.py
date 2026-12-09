"""Database engine, session factory, and lifecycle management."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import threading

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from database.models import Base
from utils.logging_config import get_logger

logger = get_logger("database.connection")

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL or SQLite."""
    url = database_url or get_settings().database_url
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    engine = create_engine(
        url,
        pool_pre_ping=True,
        future=True,
        connect_args=connect_args,
    )
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def get_engine() -> Engine:
    """Return cached singleton SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def reset_engine(database_url: str | None = None) -> Engine:
    """Dispose existing engine and reinitialize (primarily for testing or config reload)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = build_engine(database_url)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return configured sessionmaker bound to the active engine."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _SessionLocal


@contextmanager
def get_db_session() -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


_init_lock = threading.Lock()
_PG_INIT_ADVISORY_LOCK_ID = 84729104


def init_db() -> None:
    """Create tables safely across concurrent workers (SQLite & PostgreSQL)."""
    engine = get_engine()
    with _init_lock:
        if engine.dialect.name == "postgresql":
            with engine.connect() as conn:
                conn.execute(text(f"SELECT pg_advisory_lock({_PG_INIT_ADVISORY_LOCK_ID})"))
                try:
                    insp = inspect(conn)
                    if not (insp.has_table("users") and insp.has_table("ledger_blocks")):
                        Base.metadata.create_all(bind=conn)
                        conn.commit()
                except IntegrityError:
                    conn.rollback()
                    insp = inspect(conn)
                    if not (insp.has_table("users") and insp.has_table("ledger_blocks")):
                        raise
                finally:
                    try:
                        conn.execute(text(f"SELECT pg_advisory_unlock({_PG_INIT_ADVISORY_LOCK_ID})"))
                    except Exception:
                        pass
        else:
            Base.metadata.create_all(bind=engine)
    logger.info("Database schema verified.")


def check_database_health() -> tuple[bool, str]:
    """Verify database connectivity using a lightweight query."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "Connected"
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False, str(exc)
