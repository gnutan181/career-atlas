"""GET /api/analyze-gaps/ must not mix gaps from different target roles."""
from unittest.mock import MagicMock, patch

import pytest

from app.gap_analysis.router import get_saved_gaps

ROWS = [
    {"skill": "Spark", "target_role": "Data Engineer", "created_at": "2026-01-01T00:00:00Z"},
    {"skill": "Airflow", "target_role": "Data Engineer", "created_at": "2026-01-01T00:00:00Z"},
    {"skill": "PyTorch", "target_role": "ML Engineer", "created_at": "2026-03-01T00:00:00Z"},
]


@pytest.fixture
def db():
    with patch("app.gap_analysis.router.latest_resume_id", return_value="res1"), patch(
        "app.gap_analysis.router.db_client"
    ) as mock:
        resp = MagicMock()
        resp.data = list(ROWS)
        mock.table.return_value.select.return_value.eq.return_value.execute.return_value = resp
        yield mock


@pytest.mark.asyncio
async def test_defaults_to_most_recent_role_only(db):
    out = await get_saved_gaps(target_role=None, user_id="u1")
    assert out["target_role"] == "ML Engineer"
    assert [g["skill"] for g in out["gaps"]] == ["PyTorch"]


@pytest.mark.asyncio
async def test_filters_by_requested_role(db):
    out = await get_saved_gaps(target_role="data engineer", user_id="u1")
    assert out["target_role"] == "Data Engineer"
    assert {g["skill"] for g in out["gaps"]} == {"Spark", "Airflow"}
    assert all(g["target_role"] == "Data Engineer" for g in out["gaps"])


@pytest.mark.asyncio
async def test_unknown_role_returns_no_gaps(db):
    out = await get_saved_gaps(target_role="Designer", user_id="u1")
    assert out["gaps"] == []
