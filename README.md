# Resume keyword matcher (Day 2)

**Author:** [Deepak Radhakrishnan](https://www.deepakradhakrishnan.com) — aerospace, AI, and robotics. This repo is a small, honest NLP utility: it scores how much your **resume** overlaps a **job description** using **TF–IDF** vectors and **cosine similarity**, then surfaces shared terms, likely keyword gaps, and short improvement nudges.

> **Limitation:** This is **lexical** overlap (word and phrase statistics), not deep semantic matching. Use it to tighten word choice; pair with a human read of the role.

## What it does

- Builds a single vectorizer on your resume and the posting, then **cosine similarity** between the two rows → a **0–1 relevance** score.
- **Matching keywords:** n-grams that carry weight in **both** texts.
- **Missing keywords (heuristic):** strong posting terms with comparatively low weight in the resume.
- **Suggestions** — illustrative copy ideas, not legal or career advice.

## Requirements

- Python 3.9+

## Quick start (API)

```bash
cd projects/day-02-resume-keyword-matcher
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .[dev]
cp .env.example .env         # optional
uvicorn resume_matcher.main:app --reload --host 0.0.0.0 --port 8000
```

- **OpenAPI / Swagger:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health:** `GET /health`
- **Match:** `POST /api/v1/match` with JSON body `{"resume": "...", "job_description": "..."}`

## Streamlit (optional)

```bash
pip install -e .[ui]
streamlit run streamlit_app.py
```

## Tests

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
