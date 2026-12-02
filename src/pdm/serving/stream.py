"""Per-engine buffering for streaming inference.

The Kafka C-MAPSS streamer publishes one message per engine per cycle. A
:class:`FleetMonitor` keeps the most recent cycles of every engine and, on each
new message, returns the uncertainty-aware prediction for that engine. It has
no Kafka dependency, so the same logic is unit-tested and reused by any
transport.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from pdm.serving.bundle import RULPrediction, RULPredictor


def parse_streamer_message(message: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Turn a C-MAPSS streamer message into ``(equipment_id, row)``.

    Accepts the streamer's naming (``time_cycle``, ``op_setting_k``,
    ``sensor_k``) as well as the dataset's (``cycle``, ``setting_k``, ``s_k``).
    """
    equipment_id = str(message["equipment_id"])
    settings = message.get("operating_settings", {})
    sensors = message.get("sensors", {})
    row: dict[str, float] = {"cycle": float(message.get("time_cycle", message.get("cycle", 0)))}
    for k in (1, 2, 3):
        row[f"setting_{k}"] = float(settings.get(f"op_setting_{k}", settings.get(f"setting_{k}")))
    for k in range(1, 22):
        value = sensors.get(f"sensor_{k}", sensors.get(f"s_{k}"))
        if value is not None:
            row[f"s_{k}"] = float(value)
    return equipment_id, row


class FleetMonitor:
    """Keep a rolling window per engine and predict on every new cycle."""

    def __init__(self, predictor: RULPredictor, history: int | None = None) -> None:
        self.predictor = predictor
        self._buffers: dict[str, deque[dict[str, float]]] = defaultdict(
            lambda: deque(maxlen=history or predictor.window)
        )

    def __len__(self) -> int:
        return len(self._buffers)

    def update(self, message: dict[str, Any]) -> tuple[str, RULPrediction]:
        """Add one cycle for one engine and return that engine's current prediction.

        A cycle number that goes backwards means the engine was replaced or the
        stream restarted, so the engine's buffer is reset.
        """
        equipment_id, row = parse_streamer_message(message)
        buffer = self._buffers[equipment_id]
        if buffer and row["cycle"] <= buffer[-1]["cycle"]:
            buffer.clear()
        buffer.append(row)
        prediction = self.predictor.predict(pd.DataFrame(list(buffer)))
        return equipment_id, prediction

    def to_event(
        self, equipment_id: str, prediction: RULPrediction, timestamp: str | None = None
    ) -> dict[str, Any]:
        """Prediction message for the ``failure_predictions`` topic and the alert rules."""
        return {
            "equipment_id": equipment_id,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "prediction_type": "rul_v2",
            "rul_cycles": round(prediction.rul, 2),
            "rul_lower_90": round(prediction.rul_lower_bound, 2),
            "interval_low": round(prediction.interval_low, 2),
            "interval_high": round(prediction.interval_high, 2),
            "interval_level": prediction.interval_level,
            "failure_probability": round(prediction.failure_probability, 4),
            "risk_horizon": prediction.risk_horizon,
            "maintenance_recommended": prediction.maintenance_recommended,
            "replace_threshold": prediction.replace_threshold,
            "model_name": f"{self.predictor.manifest['model']}-ensemble",
            "model_version": f"{self.predictor.manifest['subset']}"
            f"-r{self.predictor.manifest.get('revision', 0)}",
        }
