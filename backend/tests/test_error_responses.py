"""Server errors must not echo raw exception text to clients, and a bad
repository selection is a client error (400), not a 500."""
import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app.github_analysis import router as gh
from app.github_analysis.schemas import RepoSelection
from app.github_analysis.service import NoMatchingRepositoriesError
from app.job_hunter import router as jobs
from app.resume_extraction import router as resumes
from app.resume_extraction.router import ProfileUpdate
from app.target_roles import router as roles

SECRET = "postgres://admin:hunter2@db.internal:5432 relation \"x\" does not exist"


def _boom_db():
    db = MagicMock()
    db.table.side_effect = Exception(SECRET)
    return db


def _assert_safe(exc_info, status=500):
    assert exc_info.value.status_code == status
    assert "hunter2" not in str(exc_info.value.detail)
    assert "postgres" not in str(exc_info.value.detail)


def test_target_roles_error_is_generic():
    with patch.object(roles, "db_client", _boom_db()), pytest.raises(HTTPException) as e:
        roles.list_target_roles()
    _assert_safe(e)


def test_research_jobs_error_is_generic():
    with patch.object(jobs, "db_client", _boom_db()), pytest.raises(HTTPException) as e:
        jobs.research_jobs(jobs.ResearchJobsRequest(target_role_id="r1"), user_id="u1")
    _assert_safe(e)


def test_list_job_matches_error_is_generic():
    with patch.object(jobs, "db_client", _boom_db()), pytest.raises(HTTPException) as e:
        jobs.list_job_matches(user_id="u1")
    _assert_safe(e)


def test_profile_update_error_is_generic():
    with patch.object(resumes, "db_client", _boom_db()), pytest.raises(HTTPException) as e:
        resumes.update_profile(ProfileUpdate(target_role_id="r1"), user_id="u1")
    _assert_safe(e)


def test_analyze_gaps_error_is_generic(monkeypatch):
    from app.gap_analysis import router as gaps
    from app.gap_analysis.schemas import AnalyzeGapsRequest

    async def boom(*a, **k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(gaps, "generate_gaps_for_user", boom)
    with patch.object(gaps, "db_client", _boom_db()), pytest.raises(HTTPException) as e:
        asyncio.run(gaps.analyze_gaps(AnalyzeGapsRequest(target_role_title="Data Scientist"), user_id="u1"))
    _assert_safe(e)


def test_no_matching_repositories_is_400(monkeypatch):
    db = MagicMock()
    db.table.return_value.select.return_value.eq.return_value.execute.return_value.data = [
        {"access_token": "t"}
    ]

    async def none_found(*a, **k):
        raise NoMatchingRepositoriesError("No matching repositories found")

    monkeypatch.setattr(gh, "analyze_selected_repositories", none_found)
    with patch.object(gh, "db_client", db), pytest.raises(HTTPException) as e:
        asyncio.run(gh.analyze_github_repos(RepoSelection(repos=["me/missing"]), user_id="u1"))
    assert e.value.status_code == 400
