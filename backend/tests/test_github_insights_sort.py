import asyncio
from unittest.mock import MagicMock, patch

from app.github_analysis import router as gh


def test_skill_evidence_sorted_high_medium_low():
    rows = [
        {"skill": "Docker", "confidence": "medium"},
        {"skill": "Rust", "confidence": "low"},
        {"skill": "Python", "confidence": "high"},
        {"skill": "Go", "confidence": "high"},
        {"skill": "Odd", "confidence": None},
    ]

    def table(name):
        t = MagicMock()
        resp = MagicMock()
        resp.data = rows if name == "github_skill_evidence" else []
        t.select.return_value.eq.return_value.execute.return_value = resp
        return t

    db = MagicMock()
    db.table.side_effect = table
    with patch.object(gh, "db_client", db):
        out = asyncio.run(gh.get_github_insights(user_id="u1"))
    assert [r["confidence"] for r in out["skill_evidence"]] == ["high", "high", "medium", "low", None]
    assert [r["skill"] for r in out["skill_evidence"][:2]] == ["Go", "Python"]
