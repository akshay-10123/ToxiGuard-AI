"""SQLAlchemy ORM models for SQLite prediction history."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class PredictionHistory(Base):
    """Stores minimal prediction metadata and user-deletable history."""

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    input_text = Column(Text, nullable=False)
    detected_language = Column(String(64), nullable=False, index=True)
    script = Column(String(32), nullable=False, default="Unknown")
    predicted_label = Column(String(16), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    toxic_probability = Column(Float, nullable=False)
    non_toxic_probability = Column(Float, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    def to_dict(self) -> dict:
        created = self.created_at
        if created is not None and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return {
            "id": self.id,
            "input_text": self.input_text,
            "detected_language": self.detected_language,
            "script": self.script,
            "predicted_label": self.predicted_label,
            "confidence": round(float(self.confidence), 4),
            "probabilities": {
                "toxic": round(float(self.toxic_probability), 4),
                "non_toxic": round(float(self.non_toxic_probability), 4),
            },
            "created_at": created.isoformat() if created else None,
        }
