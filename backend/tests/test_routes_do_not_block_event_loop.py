"""Routes that call the synchronous Supabase client directly must be plain
`def`, so FastAPI runs them in its threadpool instead of on the event loop."""
import inspect

import pytest

from app.job_hunter import router as jobs
from app.resume_extraction import router as resumes
from app.roadmap_generation import router as roadmap

SYNC_ROUTES = [
    jobs.research_jobs,
    resumes.select_resume,
    resumes.update_profile,
    resumes.add_skill,
    resumes.delete_skill,
    resumes.create_experience,
    resumes.update_experience,
    resumes.delete_experience,
    resumes.create_education,
    resumes.update_education,
    resumes.delete_education,
    resumes.create_project,
    resumes.update_project,
    resumes.delete_project,
    roadmap.list_milestones,
    roadmap.update_milestone_status,
]


@pytest.mark.parametrize("route", SYNC_ROUTES, ids=lambda r: r.__name__)
def test_route_runs_in_threadpool(route):
    assert not inspect.iscoroutinefunction(route)
