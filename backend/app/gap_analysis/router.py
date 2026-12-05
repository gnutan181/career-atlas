"""
Gap Analysis Agent — API Router.

POST /api/analyze-gaps/
  - Fetches user skills from DB
  - Resolves target role
  - Runs hybrid retrieval + LLM gap analysis
  - Stores results in DB
  - Returns ranked gaps
"""
import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException
from app.dependencies.auth import require_user_id
from app.dependencies.database import db_client
from app.gap_analysis.service import generate_gaps_for_user
from app.security.output_guards import SAFE_ERROR_MESSAGE, OutputGuardError
from app.gap_analysis.hybrid_retrieval import resolve_role_slug
from app.gap_analysis.taxonomy_gen import RoleTitleRejected, TaxonomyQuotaExceeded
from app.utils.resumes import latest_resume_id

from app.gap_analysis.schemas import AnalyzeGapsRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/analyze-gaps", tags=["Gaps"])


def _gaps_for_one_role(rows: list[dict], target_role: str | None) -> tuple[str | None, list[dict]]:
    """Keep only one role's gaps: the requested role, else the most recently
    analysed one. A resume can hold gaps for several roles."""
    if not rows:
        return None, []
    if target_role:
        wanted = target_role.strip().lower()
        picked = [r for r in rows if (r.get("target_role") or "").strip().lower() == wanted]
        return (picked[0]["target_role"] if picked else target_role), picked
    latest = max(rows, key=lambda r: r.get("created_at") or "")
    role = latest.get("target_role")
    return role, [r for r in rows if r.get("target_role") == role]


@router.get("/")
async def get_saved_gaps(
    target_role: str | None = None,
    user_id: str = Depends(require_user_id, use_cache=True),
):
    """Return the user's latest stored skill gaps so results reload on re-sign-in.

    Gaps are for a single role: `target_role` if given, otherwise the role
    analysed most recently on the latest resume.
    """
    try:
        # Resolve latest resume for this user — strictly scoped to user_id.
        resume_id = await asyncio.to_thread(latest_resume_id, user_id)
        if not resume_id:
            return {"success": True, "gaps": [], "target_role": None}

        gaps_resp = await asyncio.to_thread(db_client.table("skill_gaps")            .select("*")            .eq("resume_id", resume_id)            .execute)

        role, gaps = _gaps_for_one_role(gaps_resp.data or [], target_role)

        return {
            "success": True,
            "target_role": role,
            "gaps": gaps,
            "retrieval_source": "database",
        }
    except Exception:
        logger.exception("get_saved_gaps failed for user %s", user_id)
        return {"success": True, "gaps": [], "target_role": None}


@router.post("/")
async def analyze_gaps(
    req: AnalyzeGapsRequest,
    user_id: str = Depends(require_user_id, use_cache=True),
):
    try:
        # 1. Fetch user data from DB (using schema from Resume_Extraction_Agent.ipynb)
        user_skills = []
        user_headline = ""
        resume_id = None
        try:
            # Strictly scoped to user_id — never a global resume lookup.
            resume_resp = await asyncio.to_thread(db_client.table("resumes")\
                .select("*")\
                .eq("user_id", user_id)\
                .order("created_at", desc=True)\
                .limit(1)\
                .execute)

            if resume_resp.data:
                resume = resume_resp.data[0]
                resume_id = resume["id"]
                user_headline = resume.get("headline", "")

                # Fetch skills scoped to this resume only, running queries concurrently
                skills_task = asyncio.to_thread(db_client.table("skills").select("skill").eq("resume_id", resume_id).execute)
                langs_task = asyncio.to_thread(db_client.table("programming_languages").select("language").eq("resume_id", resume_id).execute)
                confirmed_task = asyncio.to_thread(db_client.table("github_skill_evidence").select("skill").eq("user_id", user_id).eq("confirmed", True).execute)
                github_task = asyncio.to_thread(db_client.table("github_profiles").select("analysis_summary,coding_behavior").eq("user_id", user_id).execute)

                skills_resp, langs_resp, confirmed_resp, github_resp = await asyncio.gather(
                    skills_task, langs_task, confirmed_task, github_task
                )

                user_skills.extend([s["skill"] for s in skills_resp.data if s.get("skill")])

                # Fetch programming languages from 'programming_languages' table
                user_skills.extend([lang_item["language"] for lang_item in langs_resp.data if lang_item.get("language")])

                # CATRK-14: only CONFIRMED GitHub skills count toward the profile —
                # quarantined guesses must never feed gap analysis. We only ADD skills
                # here, so a skill absent from GitHub can never widen a gap.
                user_skills.extend([e["skill"] for e in (confirmed_resp.data or []) if e.get("skill")])

                # GitHub prose stays as context only (never a counted skill).
                if github_resp.data:
                    github_summary = github_resp.data[0].get("analysis_summary", "")
                    github_behavior = github_resp.data[0].get("coding_behavior", "")
                    if github_summary or github_behavior:
                        user_headline += f"\n\nGitHub Profile Context:\nSummary: {github_summary}\nCoding Behavior: {github_behavior}"
        except Exception:
            # Fall back to empty skills/headline if the DB read fails, but never
            # silently — a schema mismatch here quietly degrades gap analysis.
            logger.warning("gap analysis skill/profile fetch failed for user %s", user_id, exc_info=True)

        # 2. Use target role title directly (Dynamic Mode)
        role_title = req.target_role_title
        role_slug = resolve_role_slug(role_title)

        # ── SMART CACHE CHECK (Linked to Resume ID) ────────────────────────
        # DESIGN IMPROVEMENT: Link gaps to resume_id. 
        # If the resume changes (new ID), the cache automatically busts.
        if resume_id and not req.force:
            try:
                existing_gaps_resp = await asyncio.to_thread(db_client.table("skill_gaps")\
                    .select("*")\
                    .eq("resume_id", resume_id)\
                    .eq("target_role", role_title)\
                    .execute)
                
                if existing_gaps_resp.data:
                    logger.info("[CACHE] Found valid gaps for resume %s; skipping AI run.", resume_id)
                    return {
                        "success": True,
                        "target_role": role_title,
                        "role_slug": role_slug,
                        "gaps": existing_gaps_resp.data,
                        "retrieval_source": "database_cache",
                        "explainability": {
                            "role_slug": role_slug,
                            "input_skill_count": len(user_skills),
                            "retrieved_requirements": [],
                            "note": "Served from cached DB gaps; retrieval trace unavailable for this run.",
                        },
                    }
            except Exception:
                logger.warning("cached gap lookup failed for resume %s", resume_id, exc_info=True)

        # 3. Run gap analysis pipeline (Only if cache miss)
        try:
            identified_gaps, explainability = await generate_gaps_for_user(
                user_skills, role_title, user_headline, user_id=user_id
            )
        except RoleTitleRejected as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except TaxonomyQuotaExceeded as e:
            raise HTTPException(status_code=429, detail=str(e)) from e

        # 4. Optional: Save gaps to DB for Deep Researcher
        if resume_id:
            try:
                # Clear previous gaps for this specific resume and role
                await asyncio.to_thread(db_client.table("skill_gaps").delete()\
                    .eq("resume_id", resume_id)\
                    .eq("target_role", role_title)\
                    .execute)
                
                gap_data = [
                    {
                        "resume_id": resume_id, # Linking solely via Resume ID
                        "target_role": role_title,
                        "skill": gap.skill,
                        "category": gap.category,
                        "relevance": gap.relevance,
                        "difficulty": gap.difficulty,
                        "level_required": gap.level_required,
                        "prerequisites": gap.prerequisites,
                        "why": gap.why,
                    }
                    for gap in identified_gaps
                ]
                if gap_data:
                    await asyncio.to_thread(db_client.table("skill_gaps").insert(gap_data).execute)
            except Exception:
                logger.warning("could not persist gaps to DB for resume %s", resume_id, exc_info=True)

        return {
            "success": True,
            "target_role": role_title,
            "role_slug": role_slug,
            "gaps": [g.model_dump() for g in identified_gaps],
            "retrieval_source": "hybrid",
            "explainability": explainability,
        }

    except HTTPException:
        raise
    except OutputGuardError as e:
        raise HTTPException(status_code=502, detail=SAFE_ERROR_MESSAGE) from e
    except Exception as e:
        logger.exception("analyze_gaps failed for user %s", user_id)
        raise HTTPException(status_code=500, detail="Gap analysis failed. Please try again.") from e
