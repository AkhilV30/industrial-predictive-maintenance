"""Streaming RUL worker: raw C-MAPSS cycles in, calibrated predictions out.

    raw_sensor_data (Kafka) -> FleetMonitor (pdm) -> failure_predictions (Kafka)
                                                  -> predictions table (TimescaleDB)

The alert engine consumes ``failure_predictions``; its ``maintenance_recommended``
and ``failure_risk_*`` rules act on the fields this worker publishes.

Run:  PDM_BUNDLE=/models/FD001 python -m inference_service.consumer.rul_stream_worker
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from typing import Any

from kafka import KafkaConsumer, KafkaProducer

from pdm.serving.bundle import RULPredictor
from pdm.serving.stream import FleetMonitor

logger = logging.getLogger("rul_stream_worker")

INSERT_SQL = """
INSERT INTO predictions
    (time, equipment_id, prediction_type, rul_cycles, confidence, confidence_lower,
     confidence_upper, health_status, model_name, model_version, inference_time_ms,
     input_features)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def _health_status(event: dict[str, Any]) -> str:
    if event["maintenance_recommended"]:
        return "replace_now"
    return "monitor" if event["failure_probability"] >= 0.05 else "healthy"


class RULStreamWorker:
    def __init__(self) -> None:
        self.bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")
        self.in_topic = os.environ.get("RAW_TOPIC", "raw_sensor_data")
        self.out_topic = os.environ.get("PREDICTION_TOPIC", "failure_predictions")
        self.monitor = FleetMonitor(RULPredictor(os.environ.get("PDM_BUNDLE",
                                                                "artifacts/serving/FD001")))
        self.running = True
        self.db = self._connect_db()

    @staticmethod
    def _connect_db() -> Any:
        if not os.environ.get("DB_HOST"):
            return None
        import psycopg2

        return psycopg2.connect(
            host=os.environ["DB_HOST"], port=int(os.environ.get("DB_PORT", "5432")),
            dbname=os.environ.get("DB_NAME", "predictive_maintenance"),
            user=os.environ.get("DB_USER", "pmuser"), password=os.environ.get("DB_PASSWORD", ""),
        )

    def _persist(self, event: dict[str, Any], latency_ms: float) -> None:
        if self.db is None:
            return
        with self.db.cursor() as cur:
            cur.execute(INSERT_SQL, (
                event["timestamp"], event["equipment_id"], event["prediction_type"],
                event["rul_cycles"], event["interval_level"], event["interval_low"],
                event["interval_high"], _health_status(event), event["model_name"],
                event["model_version"], latency_ms,
                json.dumps({k: event[k] for k in ("failure_probability", "rul_lower_90",
                                                  "maintenance_recommended")}),
            ))
        self.db.commit()

    def run(self) -> None:
        consumer = KafkaConsumer(self.in_topic, bootstrap_servers=self.bootstrap,
                                 group_id="rul-v2-worker", auto_offset_reset="latest",
                                 value_deserializer=lambda b: json.loads(b.decode("utf-8")))
        producer = KafkaProducer(bootstrap_servers=self.bootstrap,
                                 value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                                 key_serializer=lambda k: k.encode("utf-8"))
        logger.info("consuming %s -> %s", self.in_topic, self.out_topic)
        while self.running:
            for records in consumer.poll(timeout_ms=1000).values():
                for record in records:
                    start = time.perf_counter()
                    try:
                        equipment_id, pred = self.monitor.update(record.value)
                    except (KeyError, TypeError, ValueError) as err:
                        logger.warning("skipping malformed message: %s", err)
                        continue
                    event = self.monitor.to_event(equipment_id, pred,
                                                  record.value.get("timestamp"))
                    latency_ms = 1000 * (time.perf_counter() - start)
                    producer.send(self.out_topic, key=equipment_id, value=event)
                    self._persist(event, latency_ms)
        consumer.close()
        producer.flush()

    def stop(self, *_: object) -> None:
        self.running = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    worker = RULStreamWorker()
    signal.signal(signal.SIGTERM, worker.stop)
    signal.signal(signal.SIGINT, worker.stop)
    worker.run()


if __name__ == "__main__":
    main()
