"""SQLite database initialization and session management."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from sqlalchemy import create_engine, text
from sqlalchemy.orm import scoped_session, sessionmaker

from backend.database.models import Base


def init_db(db_path: Path) -> Tuple[object, scoped_session]:
    """Create SQLite engine, initialize tables, and return (engine, scoped_session)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{db_path.as_posix()}"

    engine = create_engine(
        db_url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    SessionLocal = scoped_session(session_factory)
    return engine, SessionLocal


def check_db_health(session_factory: scoped_session) -> bool:
    """Verify database connectivity."""
    session = session_factory()
    try:
        session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        session.close()
