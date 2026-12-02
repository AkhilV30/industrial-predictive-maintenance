"""Load test for the uncertainty-aware RUL endpoint (``POST /v2/rul``).

Each simulated client sends the most recent ``HISTORY`` cycles of a random
C-MAPSS test engine, as a fleet gateway would. Run against ``make serve``::

    make loadtest   # 60 s, 20 users; writes results/loadtest/locust_*.csv
"""

from __future__ import annotations

import random
from typing import Any

from locust import HttpUser, between, task

from pdm.data.cmapss import load_subset

HISTORY = 30  # the model's window; longer histories are accepted but not used


def _payloads(subset: str = "FD001") -> list[dict[str, Any]]:
    test = load_subset(subset).test
    out = []
    for unit, group in test.groupby("unit"):
        rows = group.tail(HISTORY)
        out.append(
            {
                "equipment_id": f"{subset}-{unit}",
                "history": [
                    {
                        "cycle": int(r.cycle),
                        "setting_1": float(r.setting_1),
                        "setting_2": float(r.setting_2),
                        "setting_3": float(r.setting_3),
                        "sensors": {f"s_{k}": float(getattr(r, f"s_{k}")) for k in range(1, 22)},
                    }
                    for r in rows.itertuples()
                ],
            }
        )
    return out


PAYLOADS = _payloads()


class FleetGateway(HttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def predict(self) -> None:
        self.client.post("/v2/rul", json=random.choice(PAYLOADS), name="/v2/rul")
