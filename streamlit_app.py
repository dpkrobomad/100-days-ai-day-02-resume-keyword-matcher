"""
Streamlit — same TF–IDF engine as the API.
Run: pip install -e .[ui] && streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_src = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import streamlit as st  # noqa: E402

from resume_matcher.service import match_resume_to_job  # noqa: E402

st.set_page_config(
    page_title="Resume ↔ Job match",
    page_icon="◇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SAMPLE_JD = """Senior Backend Engineer — Platform team

We build payment and risk services at scale. You will design and operate REST
and gRPC services, work with PostgreSQL and Redis, and improve reliability and
observability. Strong Python (FastAPI or Django) required. Experience with
Kubernetes, message queues, and production debugging is a plus."""


SAMPLE_CV = """Deepak R. — Software Engineer
Email: you@example.com

Experience:
- 4 years building Python microservices; FastAPI, PostgreSQL, Docker.
- Led migration of legacy APIs to versioned REST; cut p99 latency by 35%.
- On-call for payment pipeline; used Grafana and structured logging.

Education: B.Eng. Computer Engineering

Tools: Python, Git, Linux, AWS basics.
"""

if "rs" not in st.session_state:
    st.session_state.rs = ""
if "jd" not in st.session_state:
    st.session_state.jd = ""


def _load_sample() -> None:
    st.session_state.rs = SAMPLE_CV
    st.session_state.jd = SAMPLE_JD


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; max-width: 1100px; }
    .stApp {
      background: linear-gradient(165deg, #0c0f14 0%, #0a0b10 40%, #08090d 100%);
      color: #e8ecf4;
    }
    h1 { font-weight: 700; letter-spacing: -0.03em; }
    [data-testid="stTextArea"] textarea {
      background: #12161d !important; color: #e8ecf4 !important;
      border: 1px solid #2a3142 !important; border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns([1, 1, 0.4])
with c1:
    st.title("Resume keyword matcher")
with c2:
    st.caption("TF–IDF + cosine · overlap and gaps (lexical, not semantic)")
with c3:
    st.button("Load sample", on_click=_load_sample, use_container_width=True)

left, right = st.columns(2, gap="medium")
with left:
    st.text_area(
        "Resume",
        key="rs",
        height=240,
        placeholder="Paste your resume or CV here…",
    )
with right:
    st.text_area(
        "Job description",
        key="jd",
        height=240,
        placeholder="Paste the job posting or role summary…",
    )

if st.button("Analyze match", type="primary", use_container_width=True):
    resume = st.session_state.get("rs", "").strip()
    job = st.session_state.get("jd", "").strip()
    if not resume or not job:
        st.warning("Add both a resume and a job description (non-empty).")
    else:
        score, match_kw, miss_kw, sugg = match_resume_to_job(
            " ".join(resume.split()), " ".join(job.split())
        )
        pct = 100.0 * score
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #141a24 0%, #10141c 100%);
              border: 1px solid #2a3550; border-radius: 14px; padding: 1.1rem 1.25rem;
              margin: 0.5rem 0 1.25rem; box-shadow: 0 16px 40px rgba(0,0,0,0.35);">
              <div style="font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#7d8a9a;">Relevance (cosine)</div>
              <div style="font-size:1.75rem; font-weight:700; color:#5b8cff; margin:0.2rem 0 0.6rem;">{pct:.1f}%</div>
              <div style="height:8px; background:rgba(255,255,255,0.06); border-radius:4px; overflow:hidden;">
                <div style="width:{pct}%; max-width:100%; height:100%;
                  background: linear-gradient(90deg, #2a4a9c, #5b8cff, #7eb0ff); border-radius:4px;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Matching terms", "Likely gaps", "Suggestions", "API JSON"]
        )
        with tab1:
            st.write(
                ", ".join(match_kw) if match_kw else "— (no overlapping weighted terms)"
            )
        with tab2:
            st.write(
                ", ".join(miss_kw) if miss_kw else "— (no strong job terms flagged as low on resume)"
            )
        with tab3:
            for s in sugg:
                st.markdown(f"- {s}")
        with tab4:
            st.code(
                json.dumps(
                    {
                        "relevance_score": round(score, 4),
                        "matching_keywords": match_kw,
                        "missing_keywords": miss_kw,
                        "suggestions": sugg,
                    },
                    indent=2,
                ),
                language="json",
            )
