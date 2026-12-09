"""
Pure correction logic: threshold/confidence fusion, margin gating, and
word-boundary replacement.

No I/O, no network calls — fully testable without infrastructure.
"""

import logging
import re

from backend.correction.models import (
    AppliedCorrection,
    CandidateAudit,
    CorrectionConfig,
    ExtractionCandidate,
    ReviewFlag,
)
from backend.rag.match import MedicalMatch

log = logging.getLogger(__name__)

# Wire-format category (lowercase, from Gemini) -> RAG database category (capitalized).
_CATEGORY_DB_MAP = {
    "medication": "Medication",
    "disease": "Disease",
    "treatment": "Treatment",
}


def db_category(category: str) -> str | None:
    """Map a wire-format category to its RAG database value, or None if unmapped."""
    return _CATEGORY_DB_MAP.get(category.lower())


def _out_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


def replacement_text(match: MedicalMatch, use_alias_replacement: bool = True) -> str:
    """
    The text a correction would write. For a match through an ingredient alias
    this is the ingredient itself, not the combination product's canonical name.
    """
    if use_alias_replacement and match.get("replacement"):
        return match["replacement"]
    return match["term"]


def runner_up(
    matches: list[MedicalMatch], config: CorrectionConfig
) -> MedicalMatch | None:
    """The match the margin is measured against (None if there is no rival)."""
    if len(matches) < 2:
        return None
    if not config.margin_over_distinct_outputs:
        return matches[1]
    best_out = _out_key(replacement_text(matches[0], config.use_alias_replacement))
    for m in matches[1:]:
        if _out_key(replacement_text(m, config.use_alias_replacement)) != best_out:
            return m
    return None


def raw_span_gate_on(config: CorrectionConfig) -> bool:
    return config.raw_span_min_sim >= 0 or config.raw_span_min_margin >= 0


def evaluate_candidate(
    candidate: ExtractionCandidate,
    matches: list[MedicalMatch],
    config: CorrectionConfig,
) -> tuple[str, CandidateAudit, AppliedCorrection | None, ReviewFlag | None]:
    """
    Decide whether to auto-correct, flag for review, or ignore a candidate,
    fusing Gemini's extraction confidence with RAG similarity and a
    top1/top2 confidence-margin check.

    Decision rule:
      1. similarity >= auto_correct_threshold AND confidence >= confidence_threshold
         AND margin (top1 - top2 similarity) >= margin_threshold
         AND (raw-span gate off, or the raw span supports the edit)
            -> corrected
      1b. Same as (1) but the raw-span gate rejects it
            -> review_required (the transcript text does not support the edit)
      2. Same as (1) but margin < margin_threshold
            -> review_required (ambiguous: top1 and top2 are too close to trust)
      3. similarity >= auto_correct_threshold AND confidence < confidence_threshold
            -> flagged (RAG found a strong match, but extraction wasn't confident)
      4. similarity >= review_threshold
            -> flagged
      5. otherwise
            -> ignored

    The audit record always carries top1/top2 term+score and the computed
    margin, plus matched_term/category for the best match — even when the
    final action is "ignored" — so retrieval near-misses remain inspectable.

    Returns: (action, audit, correction_or_None, flag_or_None)
    """
    conf = candidate.confidence

    if not matches:
        audit = CandidateAudit(
            raw_term=candidate.raw_term,
            action="ignored",
            similarity=0.0,
            normalized_term=candidate.normalized_term,
            confidence=conf,
            model=candidate.model,
        )
        return "ignored", audit, None, None

    best = matches[0]
    sim = best["similarity"]
    top2 = runner_up(matches, config)
    out_text = replacement_text(best, config.use_alias_replacement)
    top2_score = top2["similarity"] if top2 else 0.0
    margin = sim - top2_score

    base_audit_kwargs = dict(
        raw_term=candidate.raw_term,
        matched_term=out_text,
        category=best["category"],
        normalized_term=candidate.normalized_term,
        confidence=conf,
        matched_via=best.get("matched_via"),
        top1_term=best["term"],
        top1_score=sim,
        top2_term=top2["term"] if top2 else None,
        top2_score=top2_score if top2 else None,
        margin=margin,
        model=candidate.model,
    )

    would_auto_correct = (
        sim >= config.auto_correct_threshold and conf >= config.confidence_threshold
    )

    raw_ok = True
    if would_auto_correct and margin >= config.margin_threshold and raw_span_gate_on(config):
        from backend.correction.raw_span import raw_span_passes, raw_span_signal
        rs = raw_span_signal(candidate.raw_term, out_text)
        raw_ok = raw_span_passes(rs, config.raw_span_min_sim, config.raw_span_min_margin)
        base_audit_kwargs.update(raw_span_sim=rs.raw_sim, raw_span_margin=rs.raw_margin)
        if not raw_ok:
            flag = ReviewFlag(
                original_term=candidate.raw_term,
                suggested_term=out_text,
                category=best["category"],
                similarity=sim,
                reason=(
                    f"The transcript text {candidate.raw_term!r} does not support {out_text!r}: "
                    f"character similarity {rs.raw_sim:.3f}, margin {rs.raw_margin:.3f} over the "
                    f"closest different dictionary term ({rs.rival_text!r}). Needs human review."
                ),
            )
            audit = CandidateAudit(
                action="review_required", similarity=sim, review_required=True,
                **base_audit_kwargs,
            )
            return "review_required", audit, None, flag

    if would_auto_correct and margin < config.margin_threshold:
        top2_name = top2["term"] if top2 else "n/a"
        flag = ReviewFlag(
            original_term=candidate.raw_term,
            suggested_term=out_text,
            category=best["category"],
            similarity=sim,
            reason=(
                f"Top match ({best['term']!r}, sim={sim:.3f}) is too close to the "
                f"runner-up ({top2_name!r}, sim={top2_score:.3f}) "
                f"— margin {margin:.3f} is below {config.margin_threshold}. "
                f"Ambiguous; needs human review."
            ),
        )
        audit = CandidateAudit(
            action="review_required", similarity=sim, review_required=True,
            **base_audit_kwargs,
        )
        return "review_required", audit, None, flag

    if would_auto_correct:
        correction = AppliedCorrection(
            original_term=candidate.raw_term,
            corrected_term=out_text,
            category=best["category"],
            similarity=sim,
            term_id=best["id"],
        )
        audit = CandidateAudit(action="corrected", similarity=sim, **base_audit_kwargs)
        return "corrected", audit, correction, None

    if sim >= config.auto_correct_threshold and conf < config.confidence_threshold:
        flag = ReviewFlag(
            original_term=candidate.raw_term,
            suggested_term=out_text,
            category=best["category"],
            similarity=sim,
            reason=(
                f"High similarity ({sim:.3f}) but low extraction confidence "
                f"({conf:.3f}) — extractor was unsure of this term."
            ),
        )
        audit = CandidateAudit(action="flagged", similarity=sim, **base_audit_kwargs)
        return "flagged", audit, None, flag

    if sim >= config.review_threshold:
        flag = ReviewFlag(
            original_term=candidate.raw_term,
            suggested_term=out_text,
            category=best["category"],
            similarity=sim,
            reason=(
                f"Similarity {sim:.3f} is below the auto-correct threshold "
                f"({config.auto_correct_threshold})."
            ),
        )
        audit = CandidateAudit(action="flagged", similarity=sim, **base_audit_kwargs)
        return "flagged", audit, None, flag

    audit = CandidateAudit(action="ignored", similarity=sim, **base_audit_kwargs)
    return "ignored", audit, None, None


def check_identity_protection(
    candidate: ExtractionCandidate,
    exact_match: MedicalMatch | None,
) -> CandidateAudit | None:
    """
    If candidate.raw_term already exactly matches a canonical term or alias
    (case-insensitive), it needs no correction at all — return an
    "identity_protected" audit record. Returns None if exact_match is None
    (caller should proceed to similarity-based evaluation).
    """
    if exact_match is None:
        return None

    return CandidateAudit(
        raw_term=candidate.raw_term,
        action="identity_protected",
        similarity=1.0,
        matched_term=exact_match["term"],
        category=exact_match["category"],
        normalized_term=candidate.normalized_term,
        confidence=candidate.confidence,
        matched_via=exact_match.get("matched_via"),
        identity_protected=True,
        model=candidate.model,
    )


def summarize_actions(audit_log: list[CandidateAudit]) -> dict[str, int]:
    """Safety/decision metrics derived from an audit log."""
    return {
        "auto_correct_count": sum(1 for a in audit_log if a.action == "corrected"),
        "review_required_count": sum(1 for a in audit_log if a.action == "review_required"),
        "ambiguous_candidate_count": sum(1 for a in audit_log if a.review_required),
        "identity_protected_count": sum(1 for a in audit_log if a.identity_protected),
        "flagged_count": sum(1 for a in audit_log if a.action == "flagged"),
        "ignored_count": sum(1 for a in audit_log if a.action == "ignored"),
    }


def apply_corrections(
    transcript: str,
    corrections: list[AppliedCorrection],
) -> str:
    """
    Apply approved corrections to the transcript using word-boundary replacement.
    Matching is case-insensitive; the corrected term's casing is preserved.
    """
    result = transcript
    for corr in corrections:
        if corr.original_term == corr.corrected_term:
            continue
        pattern = re.compile(
            r"\b" + re.escape(corr.original_term) + r"\b",
            flags=re.IGNORECASE,
        )
        result = pattern.sub(corr.corrected_term, result)
    return result
