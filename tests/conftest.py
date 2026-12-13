"""Shared fixtures.

Everything here is offline and CPU-only: the default ``pytest`` run must pass on a machine
with no GPU and no network (``pytest -m "not gpu and not net"``).
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rsql.config import load_config  # noqa: E402
from rsql.data import bird  # noqa: E402
from rsql.data.schema_build import build_split_schema  # noqa: E402

#: one small BIRD database is enough for schema/exec/reward tests
TEST_DB = "california_schools"


@pytest.fixture(scope="session")
def project_root() -> str:
    return ROOT


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    outputs = tmp_path_factory.mktemp("outputs")
    return load_config(
        overrides={
            "paths": {"artifacts": str(artifacts), "outputs": str(outputs)},
            "linking": {"mode": "heuristic"},
            "rewards": {"judge": {"provider": "mock"}},
        }
    )


@pytest.fixture(scope="session")
def dev_records(cfg):
    return bird.load_questions("dev", cfg)


@pytest.fixture(scope="session")
def schema_payload(cfg):
    payload = build_split_schema("dev", cfg, db_ids=[TEST_DB], log=lambda *_: None)
    assert payload["stats"]["databases"] == 1
    return payload


@pytest.fixture(scope="session")
def db_entry(schema_payload):
    return schema_payload["databases"][0]


@pytest.fixture(scope="session")
def sqlite_path(cfg):
    return bird.db_path("dev", TEST_DB, cfg)


@pytest.fixture(scope="session")
def first_record(dev_records, db_entry):
    for record in dev_records:
        if record.db_id == db_entry["db_id"]:
            return record
    raise AssertionError("no record for the test database")
