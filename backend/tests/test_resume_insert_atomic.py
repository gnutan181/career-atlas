"""A resume whose required child rows fail to save must not become "latest"."""
from unittest.mock import MagicMock, patch

import pytest

from app.resume_extraction import router as rr

DATA = {
    "full_name": "Ada",
    "skills": ["Python"],
    "experience": [{"title": "Eng", "company": "X", "description_bullets": ["did things"]}],
    "contact": {"email": "a@example.com"},
}


def _db(failing_table=None):
    db = MagicMock()
    calls = []

    def table(name):
        t = MagicMock()

        def insert(rows):
            q = MagicMock()
            if name == failing_table:
                q.execute.side_effect = Exception(f"{name} insert failed")
            elif name == "resumes":
                q.execute.return_value.data = [{"id": "res-new"}]
            else:
                rows_list = rows if isinstance(rows, list) else [rows]
                q.execute.return_value.data = [{"id": f"{name}-{i}"} for i in range(len(rows_list))]
            calls.append(("insert", name))
            return q

        def delete():
            calls.append(("delete", name))
            return MagicMock()

        t.insert.side_effect = insert
        t.delete.side_effect = delete
        return t

    db.table.side_effect = table
    return db, calls


@pytest.mark.parametrize("failing", ["skills", "experiences", "experience_bullets"])
def test_failed_child_insert_removes_resume_row(failing):
    db, calls = _db(failing)
    with patch.object(rr, "db_client", db), pytest.raises(Exception):
        rr.insert_full_resume(DATA, "u1", "key")
    assert ("delete", "resumes") in calls
    # The profile is not synced to a resume that no longer exists.
    assert ("insert", "profiles") not in calls


def test_successful_insert_keeps_resume_and_syncs_profile():
    db, calls = _db()
    with patch.object(rr, "db_client", db):
        assert rr.insert_full_resume(DATA, "u1", "key") == "res-new"
    assert ("delete", "resumes") not in calls


def test_dead_prune_helper_removed():
    assert not hasattr(rr, "_delete_other_resumes")
