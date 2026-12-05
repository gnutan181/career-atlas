"""Regression tests for upsert_role_milestones.

These drive the real postgrest-py client against a fake HTTP transport, so
they check the requests that would actually reach PostgREST (including the
`columns=` query parameter), not just which mock methods were called.
"""
import json
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from postgrest import SyncPostgrestClient

from app.roadmap_generation import service


class FakePostgrest:
    """Records every request and emulates the PostgREST behaviours that matter."""

    def __init__(self, existing, fail_writes=False):
        self.existing = existing
        self.fail_writes = fail_writes
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        qs = parse_qs(urlparse(str(request.url)).query)
        self.requests.append((request.method, qs, body))

        if request.method == "GET":
            return httpx.Response(200, json=self.existing)
        if request.method == "DELETE":
            return httpx.Response(200, json=[])
        if request.method == "POST":
            if self.fail_writes:
                return httpx.Response(500, json={"message": "boom"})
            # PostgREST fills absent keys from the `columns` list with NULL.
            columns = qs.get("columns", [None])[0]
            if columns:
                cols = [c.strip('"') for c in columns.split(",")]
                for row in body:
                    if "id" in cols and row.get("id") is None:
                        return httpx.Response(
                            400,
                            json={"message": 'null value in column "id" violates not-null constraint'},
                        )
            return httpx.Response(201, json=body)
        return httpx.Response(405)

    def writes(self):
        return [r for r in self.requests if r[0] == "POST"]

    def deletes(self):
        return [r for r in self.requests if r[0] == "DELETE"]


@pytest.fixture
def fake_db(monkeypatch):
    def make(existing, fail_writes=False):
        fake = FakePostgrest(existing, fail_writes)
        http = httpx.Client(
            base_url="http://pg.test/rest/v1",
            transport=httpx.MockTransport(fake.handler),
        )
        client = SyncPostgrestClient("http://pg.test/rest/v1", http_client=http)
        monkeypatch.setattr(service, "db_client", type("DB", (), {"table": staticmethod(client.from_)})())
        return fake

    return make


def _ms(skill):
    return {"phase": 1, "title": skill, "skill": skill, "estimated_weeks": 2}


def test_rerun_with_kept_and_new_skills_saves_everything(fake_db):
    fake = fake_db(
        [
            {"id": "a", "skill": "Python", "status": "completed", "completed_at": "2026-01-01"},
            {"id": "b", "skill": "Docker", "status": "locked", "completed_at": None},
        ]
    )

    saved = service.upsert_role_milestones(
        "u1", "r1", "ML Engineer", "res1", [_ms("Python"), _ms("Kubernetes")]
    )

    # Kept + new skills are both persisted, the kept one keeps its progress.
    by_skill = {r["skill"]: r for r in saved}
    assert set(by_skill) == {"Python", "Kubernetes"}
    assert by_skill["Python"]["id"] == "a"
    assert by_skill["Python"]["status"] == "completed"
    assert "id" not in by_skill["Kubernetes"]

    # Each write request has uniform columns: no new row is sent with id=NULL.
    for _, _, body in fake.writes():
        keysets = {frozenset(row) for row in body}
        assert len(keysets) == 1

    # The stale skill is removed, and only after the writes.
    methods = [m for m, _, _ in fake.requests]
    assert methods.index("DELETE") > max(i for i, m in enumerate(methods) if m == "POST")
    assert "b" in fake.deletes()[0][1]["id"][0]


def test_failed_write_keeps_old_milestones(fake_db):
    fake = fake_db(
        [{"id": "a", "skill": "Python", "status": "completed", "completed_at": None}],
        fail_writes=True,
    )

    with pytest.raises(Exception):
        service.upsert_role_milestones("u1", "r1", "ML", None, [_ms("Go")])

    assert fake.deletes() == []


def test_duplicate_skill_in_payload_does_not_reuse_row(fake_db):
    fake = fake_db([{"id": "a", "skill": "Python", "status": "locked", "completed_at": None}])

    saved = service.upsert_role_milestones("u1", "r1", "ML", None, [_ms("Python"), _ms("python")])

    ids = [r.get("id") for r in saved]
    assert ids.count("a") == 1
    assert fake.deletes() == []
