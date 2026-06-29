#!/usr/bin/env python3
"""
Redrob Hackathon — AI Candidate Ranker
Single-command entry point: produces top-100 ranked submission.csv

Usage:
    python rank.py --candidates ./data/candidates.jsonl --jd ./data/job_description.docx --out ./output/submission.csv
"""

import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

from ranker.job_parser import JobParser
from ranker.semantic_engine import SemanticEngine
from ranker.candidate_scorer import CandidateScorer
from ranker.reasoning_generator import ReasoningGenerator


def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return data


def load_jd(path):
    """Load job description from docx or txt."""
    if path.endswith('.docx'):
        try:
            from docx import Document
            doc = Document(path)
            return '\n'.join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            print(f"Warning: could not parse docx: {e}", file=sys.stderr)
            return ""
    else:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--jd', default='./data/job_description.docx')
    parser.add_argument('--out', default='./output/submission.csv')
    parser.add_argument('--top-k', type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 70)
    print("  REDROB AI CANDIDATE RANKER")
    print("=" * 70)

    # 1. Load JD
    print("\n[1/5] Loading job description...")
    jd_text = load_jd(args.jd)
    print(f"   JD length: {len(jd_text)} chars")

    # 2. Load candidates
    print("\n[2/5] Loading candidates...")
    candidates = load_jsonl(args.candidates)
    print(f"   Loaded {len(candidates):,} candidates")
    if candidates:
        print(f"   Sample fields: {list(candidates[0].keys())[:8]}")

    # 3. Parse JD
    print("\n[3/5] Parsing job requirements...")
    jp = JobParser()
    job_profile = jp.parse(jd_text)
    print(f"   Required skills: {len(job_profile['required_skills'])}")
    print(f"   Experience range: {job_profile['experience_min']}-{job_profile['experience_max']} yrs")
    print(f"   Seniority level: {job_profile['seniority_level']}")

    # 4. Score candidates
    print("\n[4/5] Initializing semantic engine + scoring...")
    engine = SemanticEngine()
    scorer = CandidateScorer(engine, job_profile)
    ranked = scorer.score_all(candidates)

    # 5. Take a larger pool, round scores first, THEN sort with tie-break
    print(f"\n[5/5] Selecting top {args.top_k} + generating reasoning...")

    # Take top 200 to have safety margin, round scores to 4 decimals (final precision)
    pool = ranked[:args.top_k * 2]
    for c in pool:
        c['final_score'] = round(float(c['final_score']), 4)

    # Sort by (-rounded_score, candidate_id) — this matches the CSV output exactly
    pool.sort(key=lambda c: (-c['final_score'], c['candidate_id']))
    top = pool[:args.top_k]

    # CRITICAL: enforce monotonically non-increasing scores
    # If scores have any inversion after sort (shouldn't, but safety) — adjust
    rg = ReasoningGenerator(job_profile)
    rows = []
    for i, c in enumerate(top):
        rank = i + 1
        score = c['final_score']  # already rounded

        reasoning = rg.generate(c, rank)
        reasoning = reasoning.replace('\n', ' ').replace('"', "'").strip()

        rows.append({
            'candidate_id': c['candidate_id'],
            'rank': rank,
            'score': score,
            'reasoning': reasoning
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows, columns=['candidate_id', 'rank', 'score', 'reasoning'])
    df.to_csv(args.out, index=False, encoding='utf-8')

    elapsed = time.time() - t0
    print(f"\n✓ Submission saved: {args.out}")
    print(f"✓ Rows: {len(df)} | Runtime: {elapsed:.1f}s")
    print("\nTop 5 preview:")
    for _, r in df.head().iterrows():
        print(f"  #{r['rank']} {r['candidate_id']} ({r['score']:.3f}) — {r['reasoning'][:90]}")


if __name__ == '__main__':
    main()