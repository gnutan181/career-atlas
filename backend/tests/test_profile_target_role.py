"""The saved target role is served from the backend, not only the browser."""
from unittest.mock import MagicMock, patch

from app.resume_extraction.router import get_profile


def _db(profile_rows, role_rows):
    db = MagicMock()

    def table(name):
        t = MagicMock()
        resp = MagicMock()
        resp.data = profile_rows if name == "profiles" else role_rows
        t.select.return_value.eq.return_value.limit.return_value.execute.return_value = resp
        return t

    db.table.side_effect = table
    return db


def test_returns_saved_target_role():
    with patch("app.resume_extraction.router.db_client", _db([{"target_role_id": "r1"}], [{"title": "Data Scientist"}])):
        out = get_profile(user_id="u1")
    assert out == {"success": True, "target_role_id": "r1", "target_role_title": "Data Scientist"}


def test_no_profile_row():
    with patch("app.resume_extraction.router.db_client", _db([], [])):
        out = get_profile(user_id="u1")
    assert out["target_role_id"] is None and out["target_role_title"] is None
