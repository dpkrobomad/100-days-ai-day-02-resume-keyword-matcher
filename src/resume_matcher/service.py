"""TF-IDF + cosine similarity; overlap and gap terms for the UI."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Tunables: keep small docs fast and lists readable
_MAX_FEATURES = 8000
_TOP_MATCH = 20
_MIN_RATIO_FOR_MISSING = 0.12  # resume weight must be < this * jd weight to "miss"
_JD_INDEX_SCAN = 80  # only consider strongest JD features for "missing" (speed + noise)
_MAX_MISSING = 15
_MAX_SUGGESTIONS = 6


def _suggestions_from_missing(
    missing: list[str], matching: list[str]
) -> list[str]:
    if not missing and not matching:
        return [
            "Paste a fuller job description to surface stronger term overlap.",
        ]
    out: list[str] = []
    if missing:
        head = ", ".join(f"'{k}'" for k in missing[:3])
        out.append(
            f"Job text emphasizes {head}. Add concrete examples or bullets that "
            f"show those skills if you have them."
        )
    if len(matching) < 3:
        out.append(
            "Increase overlap: mirror important nouns and tools from the posting "
            "in your experience section (honestly)."
        )
    if len(missing) > 8:
        out.append(
            "Many gaps often mean a stretch role — shortlist 5 must-have terms and "
            "address those first."
        )
    if len(out) < 2 and matching:
        out.append(
            f"Good overlap on: {', '.join(matching[:4])}. Deepen 1–2 of those with metrics."
        )
    return out[:_MAX_SUGGESTIONS]


def match_resume_to_job(
    resume: str, job_description: str
) -> tuple[float, list[str], list[str], list[str]]:
    """
    Return (cosine in [0,1], matching terms, missing terms, suggestions).

    Fitted on the two documents together so IDF is shared; cosine measures
    angle between sparse vectors, not a semantic embedding match.
    """
    texts = [resume, job_description]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        max_df=0.98,
        max_features=_MAX_FEATURES,
    )
    x = vectorizer.fit_transform(texts)
    r = x[0].toarray().ravel()
    j = x[1].toarray().ravel()
    sim = float(cosine_similarity(x[0:1], x[1:2])[0, 0])
    if np.isnan(sim):
        sim = 0.0
    sim = max(0.0, min(1.0, sim))
    names = vectorizer.get_feature_names_out()
    if len(names) == 0:
        return sim, [], [], _suggestions_from_missing([], [])

    # Matching: product of tf-idf mass on both sides (both must be > 0)
    prod = r * j
    match_idx = np.where((r > 0) & (j > 0))[0]
    if len(match_idx) == 0:
        matching: list[str] = []
    else:
        sc = prod[match_idx]
        order = np.argsort(-sc)
        picked = [names[match_idx[i]] for i in order[:_TOP_MATCH]]
        matching = [str(p) for p in picked]

    # Missing: high on JD, weak on resume
    j_order = np.argsort(-j)
    seen: set[str] = set()
    missing: list[str] = []
    for pos, idx in enumerate(j_order):
        if pos >= _JD_INDEX_SCAN or j[idx] < 0.01:
            break
        wj, wr = j[idx], r[idx]
        if wr < _MIN_RATIO_FOR_MISSING * wj:
            term = str(names[idx])
            if len(term) > 1 and not term.isdigit():
                if term not in seen:
                    seen.add(term)
                    missing.append(term)
        if len(missing) >= _MAX_MISSING:
            break
    missing = missing[:_MAX_MISSING]

    suggestions = _suggestions_from_missing(missing, matching)
    return sim, matching, missing, suggestions
