import logging
import httpx
import asyncio
from fastapi import APIRouter, Depends, HTTPException
from app.dependencies.auth import require_user_id
from app.dependencies.database import db_client
from app.config import settings
from app.github_analysis.schemas import GitHubOAuthCallback, RepoSelection, GitHubReposResponse, SkillAction
from app.github_analysis.service import (
    NoMatchingRepositoriesError,
    analyze_selected_repositories,
    fetch_top_repositories,
)
from app.github_analysis.github_api import GitHubAuthenticationError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/github", tags=["GitHub Analysis"])

@router.post("/oauth/callback")
async def github_oauth_callback(
    req: GitHubOAuthCallback,
    user_id: str = Depends(require_user_id)
):
    if not settings.github_client_id or not settings.github_client_secret:
        raise HTTPException(status_code=500, detail="GitHub OAuth is not configured on the server")

    # Exchange code for token
    async with httpx.AsyncClient() as client:
        token_request = {
            "client_id": settings.github_client_id,
            "client_secret": settings.github_client_secret,
            "code": req.code,
        }
        # Match the callback URI used when GitHub issued the authorization code.
        # It is configured on the server, never accepted from the browser.
        if settings.github_oauth_redirect_uri:
            token_request["redirect_uri"] = settings.github_oauth_redirect_uri

        token_resp = await client.post(
            "https://github.com/login/oauth/access_token",
            data=token_request,
            headers={"Accept": "application/json"}
        )

        if token_resp.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to get access token from GitHub")

        token_data = token_resp.json()
        if "error" in token_data:
            raise HTTPException(status_code=400, detail=token_data.get("error_description", "OAuth error"))

        access_token = token_data.get("access_token")
        if not access_token:
            raise HTTPException(status_code=400, detail="No access token received")

        # Get GitHub user info
        user_resp = await client.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github.v3+json",
                "X-GitHub-Api-Version": "2022-11-28"
            }
        )

        if user_resp.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to fetch GitHub user info")

        github_user = user_resp.json()
        github_user_id = str(github_user.get("id"))
        github_username = github_user.get("login")

        # Save token to database.
        # CATRK-7 token storage review: token is never returned by any endpoint
        # (status->username, /profile->no token) nor logged (errors carry response
        # bodies, token lives only in request headers). RLS + service-key-only access
        # + Supabase at-rest disk encryption is the baseline. App-layer column
        # encryption (pgcrypto/Vault) deferred — defense-in-depth, not a missing
        # control; add if tokens ever need to survive a DB-read compromise.
        await asyncio.to_thread(
            lambda: db_client.table("github_tokens").upsert({
                "user_id": user_id,
                "access_token": access_token,
                "github_user_id": github_user_id,
                "github_username": github_username
            }, on_conflict="user_id").execute()
        )

        return {"success": True, "github_username": github_username}

@router.get("/repos", response_model=GitHubReposResponse)
async def get_github_repos(user_id: str = Depends(require_user_id)):
    try:
        token_resp = await asyncio.to_thread(lambda: db_client.table("github_tokens").select("access_token").eq("user_id", user_id).execute())
        if not token_resp.data:
            raise HTTPException(status_code=400, detail="GitHub not connected")

        access_token = token_resp.data[0]["access_token"]
        repos = await fetch_top_repositories(access_token)

        return {"success": True, "repos": repos}
    except HTTPException:
        raise
    except GitHubAuthenticationError as exc:
        # A token row can remain after a user revokes the OAuth grant in GitHub.
        # Tell the client to reconnect instead of presenting this as a server error.
        raise HTTPException(
            status_code=401,
            detail="GitHub connection expired or was revoked. Please reconnect GitHub.",
        ) from exc
    except Exception:
        logger.exception("Failed to fetch github repos")
        raise HTTPException(status_code=500, detail="Failed to fetch repositories.")

@router.post("/analyze", response_model=dict)
async def analyze_github_repos(
    req: RepoSelection,
    user_id: str = Depends(require_user_id)
):
    try:
        token_resp = await asyncio.to_thread(lambda: db_client.table("github_tokens").select("access_token").eq("user_id", user_id).execute())
        if not token_resp.data:
            raise HTTPException(status_code=400, detail="GitHub not connected")

        access_token = token_resp.data[0]["access_token"]

        # Analyze selected repos
        analysis_data = await analyze_selected_repositories(user_id, req.repos, access_token)

        profile = analysis_data["profile"]
        repo_analyses = analysis_data["repo_analyses"]

        # Save profile (display summary + flat skill-name list for the headline).
        await asyncio.to_thread(
            lambda: db_client.table("github_profiles").upsert({
                "user_id": user_id,
                "analysis_summary": profile["summary"],
                "coding_behavior": profile["coding_behavior"],
                "inferred_skills": profile["skills"]
            }, on_conflict="user_id").execute()
        )

        # Save per-repo structured facts (languages%, commit activity) for the panel.
        # One upsert for every repo rather than one per repo: the round trips
        # dominated the endpoint on users with many selected repos.
        repo_rows = [
            {
                "user_id": user_id,
                "repo_name": repo_name,
                "analysis_summary": analysis["summary"],
                "coding_behavior": analysis["coding_behavior"],
                "languages": analysis.get("languages"),
                "commit_count": analysis.get("commit_count"),
                "first_commit_at": analysis.get("first_commit_at"),
                "last_commit_at": analysis.get("last_commit_at"),
            }
            for repo_name, analysis in repo_analyses.items()
        ]
        if repo_rows:
            await asyncio.to_thread(
                lambda: db_client.table("github_repositories").upsert(
                    repo_rows, on_conflict="user_id, repo_name"
                ).execute()
            )

        # CATRK-10 + UX-3: inferred skills land in github_skill_evidence.
        # Every inference is quarantined until the user confirms it. Evidence is
        # visible to the user, but neither a language statistic nor an LLM
        # confidence score is permission to alter their verified profile.
        # ignore_duplicates: never clobber a prior user confirm/reject decision on
        # re-analyze. ponytail: full re-sync (re-score changed repos) is a later task.
        evidence_rows = [
            {
                "user_id": user_id,
                "skill": ev.skill,
                "evidence": ev.evidence,
                "evidence_type": ev.evidence_type,
                "confidence": ev.confidence,
                "source_repo": repo_name,
                "confirmed": False,
            }
            for repo_name, analysis in repo_analyses.items()
            for ev in analysis["inferred_skills"]
        ]
        # Chunked so one oversized request can't fail the whole write. A failed
        # chunk logs the skills it carried, so the old per-skill diagnostics
        # survive the move to batching.
        EVIDENCE_BATCH_SIZE = 100
        for i in range(0, len(evidence_rows), EVIDENCE_BATCH_SIZE):
            batch = evidence_rows[i:i + EVIDENCE_BATCH_SIZE]
            try:
                await asyncio.to_thread(
                    lambda batch=batch: db_client.table("github_skill_evidence").upsert(
                        batch, on_conflict="user_id, skill, source_repo", ignore_duplicates=True
                    ).execute()
                )
            except Exception as e:
                skills = ", ".join(row["skill"] for row in batch)
                logger.warning(f"Failed to store evidence batch [{skills}]: {e}")

        return {
            "success": True,
            "summary": profile["summary"],
            "coding_behavior": profile["coding_behavior"],
            "skills": profile["skills"],
            # Files Prompt Shields flagged (or could not check) and therefore skipped.
            "skipped_files": {
                repo_name: analysis["skipped_files"]
                for repo_name, analysis in repo_analyses.items()
                if analysis.get("skipped_files")
            },
        }

    except HTTPException:
        raise
    except NoMatchingRepositoriesError as exc:
        raise HTTPException(
            status_code=400,
            detail="None of the selected repositories were found on your GitHub account.",
        ) from exc
    except GitHubAuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="GitHub connection expired or was revoked. Please reconnect GitHub.",
        ) from exc
    except Exception:
        logger.exception("Failed to analyze github repos")
        raise HTTPException(status_code=500, detail="Failed to analyze repositories.")

_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}


def _sort_by_confidence(rows: list[dict]) -> list[dict]:
    """high, medium, low (then unknown). `confidence` is a text column, so a
    database ORDER BY would sort it alphabetically: medium, low, high."""
    return sorted(
        rows,
        key=lambda r: (
            _CONFIDENCE_RANK.get(str(r.get("confidence") or "").lower(), len(_CONFIDENCE_RANK)),
            str(r.get("skill") or "").lower(),
        ),
    )


@router.get("/profile")
async def get_github_insights(user_id: str = Depends(require_user_id)):
    """Powers the insights panel: stored profile + per-repo facts + quarantined
    skill suggestions (with evidence/confidence/confirmed)."""
    # sync Supabase client blocks the event loop — run the 3 reads concurrently off-thread
    profile_resp, repos_resp, evidence_resp = await asyncio.gather(
        asyncio.to_thread(lambda: db_client.table("github_profiles").select("*").eq("user_id", user_id).execute()),
        asyncio.to_thread(lambda: db_client.table("github_repositories").select("*").eq("user_id", user_id).execute()),
        asyncio.to_thread(lambda: db_client.table("github_skill_evidence").select("*").eq("user_id", user_id).execute())
    )

    return {
        "success": True,
        "profile": profile_resp.data[0] if profile_resp.data else None,
        "repositories": repos_resp.data or [],
        "skill_evidence": _sort_by_confidence(evidence_resp.data or []),
    }


@router.post("/skills/confirm")
async def confirm_github_skills(req: SkillAction, user_id: str = Depends(require_user_id)):
    """Promote suggested skills into the verified profile (confirmed=true). Gap
    analysis only counts confirmed GitHub skills."""
    if not req.evidence_ids:
        return {"success": True, "updated": 0}

    resp = await asyncio.to_thread(
        lambda: db_client.table("github_skill_evidence").update({"confirmed": True})
        .eq("user_id", user_id).in_("id", req.evidence_ids).execute()
    )
    return {"success": True, "updated": len(resp.data or [])}


@router.post("/skills/reject")
async def reject_github_skills(req: SkillAction, user_id: str = Depends(require_user_id)):
    """Discard suggested skills. ponytail: reject = delete the row; re-analyze
    re-suggests it if the evidence is still there."""
    if not req.evidence_ids:
        return {"success": True, "deleted": 0}

    resp = await asyncio.to_thread(
        lambda: db_client.table("github_skill_evidence").delete()
        .eq("user_id", user_id).in_("id", req.evidence_ids).execute()
    )
    return {"success": True, "deleted": len(resp.data or [])}


@router.get("/status")
async def get_github_status(user_id: str = Depends(require_user_id)):
    try:
        resp = await asyncio.to_thread(lambda: db_client.table("github_tokens").select("github_username").eq("user_id", user_id).execute())
        if resp.data:
            return {"success": True, "connected": True, "github_username": resp.data[0]["github_username"]}
        return {"success": True, "connected": False}
    except Exception as e:
        logger.error(f"Failed to get github status: {e}")
        return {"success": True, "connected": False}
