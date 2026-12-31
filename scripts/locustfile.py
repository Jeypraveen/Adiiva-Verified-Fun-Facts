"""Locust load-test workload for Part 2 GET /fetch endpoint.

Run manually against any running server:
  locust -f scripts/locustfile.py --host http://127.0.0.1:8099 --headless -u 50 -r 25 -t 15s
"""

from __future__ import annotations

import random
from locust import HttpUser, task

EXACT_AND_SYNONYM_QUERIES = [
    "octopus",
    "volcanoes",
    "the moon",
    "Godzilla",
    "Ganesha",
    "fireworks",
    "cow",
    "cows",
    "bovine",
    "quicksilver",
    "Lionel Messi",
]

TYPO_QUERIES = [
    "cwo",
    "mon",
    "octupus",
    "volcaneos",
    "godzila",
    "firewroks",
]

MISS_QUERIES = [
    "dog",
    "sun",
    "bat",
    "hoverboard nebula",
    "Pterostichus ebeninus",
]

AGE_BANDS = ["6-8", "9-12", "6-12"]
STRICTNESS = ["strict", "standard"]
SENSES = [None, "planet", "element", "mythology"]


class CatalogueReaderUser(HttpUser):
    """Zero-wait reader client measuring steady-state server throughput and p99 latency."""

    @task(4)
    def fetch_exact_or_synonym(self) -> None:
        q = random.choice(EXACT_AND_SYNONYM_QUERIES)
        rid = f"locust_reader_{random.randint(1, 5000)}"
        self.client.get(
            "/fetch",
            params={
                "topic": q,
                "reader_id": rid,
                "age_band": random.choice(AGE_BANDS),
                "strictness": random.choice(STRICTNESS),
                "limit": 3,
            },
            name="/fetch [exact/synonym]",
        )

    @task(2)
    def fetch_large_catalogue_topic(self) -> None:
        q = f"animal{random.randint(0, 499):06d}"
        rid = f"locust_reader_{random.randint(1, 5000)}"
        self.client.get(
            "/fetch",
            params={"topic": q, "reader_id": rid, "limit": 3},
            name="/fetch [large-catalogue]",
        )

    @task(2)
    def fetch_misspelling(self) -> None:
        q = random.choice(TYPO_QUERIES)
        rid = f"locust_reader_{random.randint(1, 3000)}"
        self.client.get(
            "/fetch",
            params={"topic": q, "reader_id": rid, "limit": 3},
            name="/fetch [typo]",
        )

    @task(2)
    def fetch_ambiguous_mercury(self) -> None:
        sense = random.choice(SENSES)
        params: dict[str, object] = {
            "topic": "Mercury",
            "reader_id": f"locust_reader_{random.randint(1, 3000)}",
            "limit": 3,
        }
        if sense:
            params["sense"] = sense
        self.client.get("/fetch", params=params, name="/fetch [ambiguous]")

    @task(1)
    def fetch_unknown_miss(self) -> None:
        q = random.choice(MISS_QUERIES)
        self.client.get(
            "/fetch",
            params={"topic": q, "reader_id": "locust_miss_reader", "limit": 3},
            name="/fetch [miss]",
        )
