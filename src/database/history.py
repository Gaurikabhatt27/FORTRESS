"""
Prediction history storage for FORTRESS.

Defines the ``PredictionRecord`` ORM model and the ``PredictionHistory``
service class for saving, querying, and aggregating past predictions.
All operations gracefully no-op when the database is disabled.
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from src.database.connection import Base, get_session


class PredictionRecord(Base):  # type: ignore[misc]
    """SQLAlchemy ORM model for a single prediction record."""

    __tablename__ = "prediction_history"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    timestamp: datetime = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    transaction_data: str = Column(Text, nullable=True)  # JSON-encoded
    model_name: str = Column(String(128), nullable=True)
    fraud_probability: float = Column(Float, nullable=True)
    anomaly_score: Optional[float] = Column(Float, nullable=True)
    risk_score: float = Column(Float, nullable=True)
    risk_category: str = Column(String(32), nullable=True)
    prediction_label: str = Column(String(32), nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the record to a plain dictionary."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "transaction_data": (
                json.loads(self.transaction_data)
                if self.transaction_data
                else None
            ),
            "model_name": self.model_name,
            "fraud_probability": self.fraud_probability,
            "anomaly_score": self.anomaly_score,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
            "prediction_label": self.prediction_label,
        }


class PredictionHistory:
    """Service layer for managing prediction records.

    All methods are safe to call when the database is disabled — they
    simply return empty results or no-op.

    Args:
        config: Optional application configuration dictionary passed through
            to :func:`get_session`.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._config = config

    def _get_session(self):
        """Return a database session, or ``None`` if disabled."""
        return get_session(self._config)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------
    def save_prediction(
        self,
        prediction_result: Dict[str, Any],
        transaction_data: Optional[Dict[str, Any]] = None,
    ) -> Optional[int]:
        """Persist a prediction result.

        Args:
            prediction_result: Dictionary with keys such as
                ``fraud_probability``, ``anomaly_score``, ``risk_score``,
                ``risk_category``, ``prediction_label``, and ``model_name``.
            transaction_data: Raw transaction features (will be stored as
                JSON). Optional.

        Returns:
            The new record's integer ID, or ``None`` if the database is
            disabled.
        """
        session = self._get_session()
        if session is None:
            return None

        try:
            record = PredictionRecord(
                transaction_data=(
                    json.dumps(transaction_data) if transaction_data else None
                ),
                model_name=prediction_result.get("model_name"),
                fraud_probability=prediction_result.get("fraud_probability"),
                anomaly_score=prediction_result.get("anomaly_score"),
                risk_score=prediction_result.get("risk_score"),
                risk_category=prediction_result.get("risk_category"),
                prediction_label=prediction_result.get("prediction_label"),
            )
            session.add(record)
            session.commit()
            return record.id
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def clear_history(self) -> None:
        """Delete all prediction records.

        No-op when the database is disabled.
        """
        session = self._get_session()
        if session is None:
            return

        try:
            session.query(PredictionRecord).delete()
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------
    def get_recent(self, n: int = 100) -> List[PredictionRecord]:
        """Retrieve the *n* most recent prediction records.

        Args:
            n: Maximum number of records to return.

        Returns:
            List of :class:`PredictionRecord` ordered newest-first.
        """
        session = self._get_session()
        if session is None:
            return []

        try:
            records = (
                session.query(PredictionRecord)
                .order_by(PredictionRecord.timestamp.desc())
                .limit(n)
                .all()
            )
            return records
        finally:
            session.close()

    def get_by_risk_category(self, category: str) -> List[PredictionRecord]:
        """Retrieve records matching a specific risk category.

        Args:
            category: One of ``'Low Risk'``, ``'Moderate Risk'``,
                ``'High Risk'``, or ``'Critical Risk'``.

        Returns:
            List of matching :class:`PredictionRecord` objects.
        """
        session = self._get_session()
        if session is None:
            return []

        try:
            records = (
                session.query(PredictionRecord)
                .filter(PredictionRecord.risk_category == category)
                .order_by(PredictionRecord.timestamp.desc())
                .all()
            )
            return records
        finally:
            session.close()

    def get_statistics(self) -> Dict[str, Any]:
        """Compute aggregate statistics over all stored predictions.

        Returns:
            Dictionary with total count, counts per risk category, and
            average fraud probability / risk score.  Returns an empty dict
            with ``total_predictions=0`` when the database is disabled or
            contains no records.
        """
        session = self._get_session()
        if session is None:
            return {"total_predictions": 0, "database_enabled": False}

        try:
            records = session.query(PredictionRecord).all()

            if not records:
                return {
                    "total_predictions": 0,
                    "by_category": {},
                    "avg_fraud_probability": None,
                    "avg_risk_score": None,
                }

            # Counts by category
            category_counts: Dict[str, int] = {}
            fraud_probs: List[float] = []
            risk_scores: List[float] = []

            for rec in records:
                cat = rec.risk_category or "Unknown"
                category_counts[cat] = category_counts.get(cat, 0) + 1
                if rec.fraud_probability is not None:
                    fraud_probs.append(rec.fraud_probability)
                if rec.risk_score is not None:
                    risk_scores.append(rec.risk_score)

            return {
                "total_predictions": len(records),
                "by_category": category_counts,
                "avg_fraud_probability": (
                    sum(fraud_probs) / len(fraud_probs) if fraud_probs else None
                ),
                "avg_risk_score": (
                    sum(risk_scores) / len(risk_scores) if risk_scores else None
                ),
            }
        finally:
            session.close()
