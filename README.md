# AI Candidate Ranker — Redrob Hackathon

A CPU-only, no-network hybrid candidate ranking system.

## Architecture

Six-signal weighted scorer with honeypot detection:
```
| Signal | Weight | Method |
|--------|-------:|--------|
| Semantic similarity | 30% | MiniLM sentence embeddings (TF-IDF fallback) |
| Skills match | 25% | Direct + trust-weighted by endorsements/years |
| Experience fit | 15% | Range-centered bell curve |
| Title/seniority | 12% | Token overlap + level alignment |
| Activity signals | 10% | Response rate, recency, notice period |
| Career trajectory | 8% | Job-hopping penalty, education, growth verbs |
```
Honeypot penalty (multiplicative 0–0.9) for profiles with impossible claims
like tenure exceeding company age.

## Setup

```bash
pip install -r requirements.txt
```

Reproduce submission
```bash
python rank.py \
  --candidates ./data/candidates.jsonl \
  --jd ./data/job_description.docx \
  --out ./output/submission.csv
```
Runs in ~2-3 minutes on CPU for full candidate pool. No GPU, no network.

Validate
```bash
python docs/validate_submission.py ./output/submission.csv
```
Compute constraints met
✅ CPU only
✅ No network during ranking
✅ < 5 minutes wall-clock
✅ < 16 GB RAM

---
