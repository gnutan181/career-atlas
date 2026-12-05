"""
On-the-fly role taxonomy generation (council "one thing": remove the role ceiling).

The gap-analysis retrieval pipeline is already role-agnostic — it just needs
taxonomy rows for the role in Pinecone. We curated 8 tech roles by hand; for any
OTHER role (unlisted tech, or non-tech) we lazily LLM-generate ~20 skill rows in
the exact same schema, embed + upsert them tagged source="llm", and cache them
forever. This makes gap analysis work for ANY role the user types, without a
hand-built taxonomy per role.

Generated taxonomies are tagged source="llm" so they are auditable and the UI can
label them "experimental" — we never silently render them as curated truth.
ponytail: this is the lazy-generate path; grounding generation in real Adzuna
postings (higher fidelity) is the planned phase-2 quality booster.
"""
import asyncio
import hashlib
import logging
import re
import time
from collections import defaultdict, deque
from typing import List

from pydantic import BaseModel, Field

from app.dependencies.pinecone import get_pinecone_index
from app.gap_analysis.ai_services import ai_service
from app.gap_analysis.hybrid_retrieval import resolve_role_slug, ROLE_SLUG_MAP
from app.config import settings
from app.utils.llm_factory import get_groq_model

logger = logging.getLogger(__name__)

NAMESPACE = "taxonomy"
EMBED_DIM = 3072  # gemini-embedding-2 dimension, matches the curated rows

# The 8 hand-curated slugs — skip probe/generation for these (they always exist).
CURATED_SLUGS = set(ROLE_SLUG_MAP.values())


class RoleTitleRejected(ValueError):
    """The role title is not something we will generate a shared taxonomy for."""


class TaxonomyQuotaExceeded(RuntimeError):
    """Too many new taxonomies generated recently (per user or overall)."""


_TITLE_ALLOWED = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 &/+#.,()'\-]*$")
MAX_TITLE_LEN = 80


def normalize_role_title(title: str) -> str:
    """Collapse whitespace and reject titles that cannot be a job role.

    Every distinct title costs an LLM call plus ~20 embeddings and leaves rows
    in the shared namespace, so junk (prompts, URLs, huge strings) is refused.
    """
    cleaned = " ".join((title or "").split())
    if not (2 <= len(cleaned) <= MAX_TITLE_LEN):
        raise RoleTitleRejected(f"Role title must be 2-{MAX_TITLE_LEN} characters.")
    if not _TITLE_ALLOWED.match(cleaned) or sum(c.isalpha() for c in cleaned) < 2:
        raise RoleTitleRejected("Role title may only contain letters, numbers and basic punctuation.")
    if len(cleaned.split()) > 8:
        raise RoleTitleRejected("Role title is too long; use the job title only.")
    return cleaned


_DAY = 24 * 3600
_user_generations: dict[str, deque[float]] = defaultdict(deque)
_global_generations: deque[float] = deque()
_slug_locks: dict[str, asyncio.Lock] = {}


def _within_quota(user_id: str | None, now: float) -> None:
    cutoff = now - _DAY
    while _global_generations and _global_generations[0] <= cutoff:
        _global_generations.popleft()
    if len(_global_generations) >= settings.taxonomy_gen_global_per_day:
        raise TaxonomyQuotaExceeded("New role analysis is temporarily unavailable. Please try again later.")
    if user_id:
        q = _user_generations[user_id]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= settings.taxonomy_gen_per_user_per_day:
            raise TaxonomyQuotaExceeded(
                "You have analysed too many new roles today. Pick a listed role or try again tomorrow."
            )
        # Drop users with no recent generations so the dict cannot grow forever.
        for uid in [u for u, d in _user_generations.items() if not d]:
            del _user_generations[uid]


def _record_generation(user_id: str | None, now: float) -> None:
    _global_generations.append(now)
    if user_id:
        _user_generations[user_id].append(now)


def _row_id(role_slug: str, skill_name: str) -> str:
    # Same scheme as scripts/ingest_taxonomy.py so generated rows are addressable
    # and idempotent (re-generating a role updates in place, no duplicates).
    h = hashlib.sha1(f"{role_slug}|{skill_name}".encode("utf-8")).hexdigest()[:16]
    return f"tax_{h}"


class _GenSkill(BaseModel):
    skill_name: str = Field(description="Concise skill/technology/competency name.")
    description: str = Field(description="One sentence on what it is and why the role needs it.")
    category: str = Field(description="One of: framework | language | concept | tool | soft")
    level_required: str = Field(description="One of: beginner | intermediate | advanced")
    prerequisites: List[str] = Field(default_factory=list, description="Skills from THIS list that should come first.")


class _GenTaxonomy(BaseModel):
    skills: List[_GenSkill] = Field(description="18-22 skills covering the role end to end.")


_PROMPT = (
    "You are a senior hiring manager and curriculum designer. List the 18-22 most "
    "important skills genuinely required to be hired and succeed as a \"{role}\".\n\n"
    "Cover the role realistically and completely: core domain knowledge, the tools and "
    "methods actually used day to day, and the key soft skills. Categorize each as "
    "framework, language, concept, tool, or soft. Set level_required to beginner, "
    "intermediate, or advanced. List prerequisites only from skills in your own list.\n\n"
    "CRITICAL: tailor to THIS role's real field. If the role is non-technical "
    "(marketing, nursing, finance, design, sales, teaching, etc.), do NOT invent "
    "software-engineering skills — list the competencies that field actually demands."
)


async def _generate_rows(role_title: str) -> List[_GenSkill]:
    model = get_groq_model(temperature=0.2)
    chain = model.with_structured_output(_GenTaxonomy)
    result: _GenTaxonomy = await chain.ainvoke(_PROMPT.format(role=role_title))
    # Drop blanks / dedupe by name (LLM occasionally repeats).
    seen, rows = set(), []
    for s in result.skills:
        key = (s.skill_name or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            rows.append(s)
    return rows


async def ensure_role_taxonomy(role_title: str, user_id: str | None = None) -> str:
    """Guarantee taxonomy rows exist for this role.

    Returns the taxonomy source:
      "curated"     — one of the 8 hand-built roles (or already generated earlier)
      "generated"   — freshly LLM-generated this call (caller should bust the BM25 cache)
      "unavailable" — generation produced nothing (caller must avoid rendering fake gaps)

    Raises RoleTitleRejected for titles that are not plausible job titles and
    TaxonomyQuotaExceeded when a new taxonomy would exceed the daily limits.
    """
    role_slug = resolve_role_slug(role_title)
    if role_slug in CURATED_SLUGS:
        return "curated"
    role_title = normalize_role_title(role_title)
    role_slug = resolve_role_slug(role_title)

    # One generation per role at a time: concurrent requests for the same new
    # role wait and then find the rows instead of paying twice.
    lock = _slug_locks.setdefault(role_slug, asyncio.Lock())
    async with lock:
        return await _ensure_locked(role_title, role_slug, user_id)


async def _ensure_locked(role_title: str, role_slug: str, user_id: str | None) -> str:
    index = get_pinecone_index()

    # Already generated on a prior run? (zero-vector probe — same hack the BM25
    # corpus builder uses; fine for this small namespace.)
    try:
        # Offload synchronous Pinecone query to a thread to avoid blocking the event loop
        probe = await asyncio.to_thread(
            index.query,
            vector=[0.0] * EMBED_DIM, top_k=1, namespace=NAMESPACE,
            filter={"role": {"$eq": role_slug}}, include_metadata=False,
        )
        if probe.get("matches"):
            return "curated"  # rows exist → treat as ready
    except Exception as e:
        logger.warning("taxonomy probe failed for %s: %s", role_slug, e)

    now = time.time()
    _within_quota(user_id, now)
    _record_generation(user_id, now)

    rows = await _generate_rows(role_title)
    if not rows:
        return "unavailable"

    records = []
    for r in rows:
        text = f"{r.skill_name}: {r.description}"
        try:
            vec = (await ai_service.get_embeddings([text], task_type="retrieval_document"))[0]
        except Exception as e:
            logger.warning("embed failed for generated skill %s: %s", r.skill_name, e)
            continue
        records.append({
            "id": _row_id(role_slug, r.skill_name),
            "values": vec,
            "metadata": {
                "skill_name": r.skill_name,
                "description": r.description,
                "category": r.category,
                "level_required": r.level_required,
                "prerequisites": r.prerequisites,
                "role": role_slug,
                "namespace": NAMESPACE,
                "source": "llm",
                # Audit trail so generated rows can be reviewed and cleaned up.
                "generated_at": int(now),
                "generated_by": hashlib.sha256((user_id or "").encode()).hexdigest()[:16],
            },
        })

    if not records:
        return "unavailable"

    # Offload synchronous Pinecone upsert to a thread to avoid blocking the event loop
    await asyncio.to_thread(index.upsert, vectors=records, namespace=NAMESPACE)
    logger.info("generated %d taxonomy rows for role '%s' (%s)", len(records), role_title, role_slug)
    return "generated"
