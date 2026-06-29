"""Multi-dimensional candidate scorer."""
import re
import numpy as np
from datetime import datetime


class CandidateScorer:
    WEIGHTS = {
        'semantic': 0.30,
        'skills': 0.25,
        'experience': 0.15,
        'title_fit': 0.12,
        'activity': 0.10,
        'trajectory': 0.08,
    }

    def __init__(self, engine, job_profile):
        self.engine = engine
        self.job = job_profile

    def score_all(self, candidates_raw: list) -> list:
        # Build profiles
        profiles = [self._build_profile(c) for c in candidates_raw]

        # Honeypot detection — flag impossible profiles, push to bottom
        for p in profiles:
            p['honeypot_penalty'] = self._detect_honeypot(p)

        # Semantic scoring (batched)
        print(f"   Computing semantic similarity for {len(profiles):,} candidates...")
        texts = [p['full_text'] for p in profiles]
        sem_raw = self.engine.batch_similarity(self.job['full_text'], texts)

        # Normalize 0-1
        if len(sem_raw) > 0:
            lo, hi = float(sem_raw.min()), float(sem_raw.max())
            sem_norm = (sem_raw - lo) / (hi - lo) if hi > lo else np.full_like(sem_raw, 0.5)
        else:
            sem_norm = np.full(len(profiles), 0.5)

        # Per-candidate scores
        for i, p in enumerate(profiles):
            p['semantic_score'] = float(sem_norm[i])
            p['skill_score'] = self._score_skills(p)
            p['experience_score'] = self._score_experience(p)
            p['title_score'] = self._score_title(p)
            p['activity_score'] = self._score_activity(p)
            p['trajectory_score'] = self._score_trajectory(p)

            base = (
                self.WEIGHTS['semantic'] * p['semantic_score'] +
                self.WEIGHTS['skills'] * p['skill_score'] +
                self.WEIGHTS['experience'] * p['experience_score'] +
                self.WEIGHTS['title_fit'] * p['title_score'] +
                self.WEIGHTS['activity'] * p['activity_score'] +
                self.WEIGHTS['trajectory'] * p['trajectory_score']
            )
            # Honeypot penalty: multiply by (1 - penalty)
            p['final_score'] = base * (1.0 - p['honeypot_penalty'])

        # Sort by score desc, then candidate_id asc for deterministic ties
        profiles.sort(key=lambda x: (-x['final_score'], x['candidate_id']))
        return profiles

    # ---------- profile building ----------
    def _build_profile(self, cand: dict) -> dict:
        p = {'raw': cand, 'activity_data': {}}

        # ID
        p['candidate_id'] = (cand.get('candidate_id') or cand.get('id') or
                             cand.get('user_id') or '')

        # Name
        p['name'] = cand.get('name') or cand.get('full_name') or ''

        # Title — try several
        p['title'] = str(cand.get('title') or cand.get('current_title') or
                         cand.get('designation') or cand.get('role') or '')

        # Skills (could be list of strings or list of dicts)
        skills_raw = cand.get('skills', [])
        skills_list = []
        skills_meta = []  # list of (skill_name, years, endorsements, proficiency)
        if isinstance(skills_raw, list):
            for s in skills_raw:
                if isinstance(s, str):
                    skills_list.append(s.lower())
                elif isinstance(s, dict):
                    name = (s.get('name') or s.get('skill') or s.get('skill_name') or '').lower()
                    if name:
                        skills_list.append(name)
                        skills_meta.append({
                            'name': name,
                            'years': float(s.get('years', s.get('years_used', 0)) or 0),
                            'endorsements': int(s.get('endorsements', 0) or 0),
                            'proficiency': str(s.get('proficiency', s.get('level', ''))).lower(),
                        })
        elif isinstance(skills_raw, str):
            skills_list = [s.strip().lower() for s in re.split(r'[,;|]', skills_raw)]
        p['skills'] = [s for s in skills_list if s]
        p['skills_meta'] = skills_meta

        # Experience
        p['years_exp'] = self._extract_years(cand)

        # Work history
        wh = cand.get('work_history', cand.get('experience', cand.get('employment', [])))
        if not isinstance(wh, list):
            wh = []
        p['work_history'] = wh

        # Education
        edu = cand.get('education', [])
        if not isinstance(edu, list):
            edu = [edu] if edu else []
        p['education'] = edu

        # Location
        p['location'] = str(cand.get('location') or cand.get('city') or '').lower()

        # Summary / bio
        p['summary'] = str(cand.get('summary') or cand.get('about') or
                           cand.get('bio') or cand.get('headline') or '')

        # Activity signals — Redrob may store them under several keys
        for key in ['signals', 'activity', 'engagement', 'platform_activity',
                    'redrob_signals', 'behavioral_signals', 'metrics']:
            val = cand.get(key)
            if isinstance(val, dict):
                for k, v in val.items():
                    if isinstance(v, (int, float)):
                        p['activity_data'][k] = float(v)

        # Top-level numeric signals
        for key in ['response_rate', 'profile_completeness', 'last_active_days',
                    'login_count', 'profile_views', 'endorsements_total',
                    'engagement_score', 'notice_period_days']:
            v = cand.get(key)
            if isinstance(v, (int, float)):
                p['activity_data'][key] = float(v)

        # Full text for semantic matching (flatten everything)
        text_parts = []
        self._flatten(cand, text_parts)
        p['full_text'] = ' '.join(str(t) for t in text_parts)[:4000]

        return p

    def _flatten(self, obj, out, depth=0):
        if depth > 4:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    self._flatten(v, out, depth + 1)
                elif v is not None:
                    out.append(f"{k}: {v}")
        elif isinstance(obj, list):
            for item in obj:
                self._flatten(item, out, depth + 1)
        elif obj is not None:
            out.append(str(obj))

    def _extract_years(self, cand) -> float:
        for key in ['years_of_experience', 'total_experience', 'yoe',
                    'experience_years', 'years_exp']:
            v = cand.get(key)
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, str):
                m = re.search(r'(\d+\.?\d*)', v)
                if m:
                    return float(m.group(1))
        # Try summing work history
        wh = cand.get('work_history', cand.get('experience', []))
        if isinstance(wh, list):
            total = 0.0
            for w in wh:
                if isinstance(w, dict):
                    dur = w.get('duration_years', w.get('years'))
                    if isinstance(dur, (int, float)):
                        total += float(dur)
            if total > 0:
                return total
        return 0.0

    # ---------- scoring components ----------
    def _score_skills(self, p) -> float:
        required = set(self.job['required_skills'])
        preferred = set(self.job['preferred_skills'])
        cand_skills = set(p['skills'])
        # also search in full text as fallback
        ft = p['full_text'].lower()

        if not required and not preferred:
            return 0.5

        req_hits = sum(1 for s in required if s in cand_skills or s in ft)
        pref_hits = sum(1 for s in preferred if s in cand_skills or s in ft)

        req_score = req_hits / len(required) if required else 0.5
        pref_score = pref_hits / len(preferred) if preferred else 0.5

        # Trust multiplier — if skills_meta is available, weight by endorsements+years
        trust = 1.0
        if p['skills_meta']:
            relevant_meta = [m for m in p['skills_meta']
                             if m['name'] in required or m['name'] in preferred]
            if relevant_meta:
                avg_years = np.mean([m['years'] for m in relevant_meta])
                avg_end = np.mean([m['endorsements'] for m in relevant_meta])
                # Lazy keyword stuffing: claims skills with 0 years/endorsements
                if avg_years < 0.5 and avg_end < 1:
                    trust = 0.6
                elif avg_years >= 2 and avg_end >= 3:
                    trust = 1.1

        return min(1.0, (0.7 * req_score + 0.3 * pref_score) * trust)

    def _score_experience(self, p) -> float:
        years = p['years_exp']
        if years <= 0:
            return 0.3
        mn, mx = self.job['experience_min'], self.job['experience_max']
        if mn <= years <= mx:
            if mx < 99 and mx > mn:
                mid = (mn + mx) / 2
                dev = abs(years - mid) / max(1, (mx - mn))
                return 1.0 - 0.2 * dev
            return 1.0
        elif years < mn:
            gap = mn - years
            return max(0.1, 1.0 - (gap / max(mn, 1)) * 0.5)
        else:
            gap = years - mx
            return max(0.4, 1.0 - (gap / max(mx, 1)) * 0.25)

    def _score_title(self, p) -> float:
        title = p['title'].lower()
        jd_title = self.job['title'].lower()
        if not title:
            return 0.4
        # Token overlap with JD title
        t_tokens = set(re.findall(r'\w+', title))
        j_tokens = set(re.findall(r'\w+', jd_title))
        common = t_tokens & j_tokens - {'and', 'or', 'the', 'a', 'an', 'at', 'in', 'of'}
        overlap = len(common) / max(1, len(j_tokens))

        # Seniority alignment
        seniority_map = {'intern': 0, 'junior': 1, 'associate': 2, 'mid': 3,
                         'senior': 4, 'lead': 5, 'principal': 6, 'staff': 6,
                         'architect': 6, 'manager': 5, 'director': 7, 'head': 7}
        cand_lvl = 3
        for kw, lvl in seniority_map.items():
            if kw in title:
                cand_lvl = max(cand_lvl, lvl)
        job_lvl = self.job['seniority_level']
        lvl_score = max(0, 1.0 - abs(cand_lvl - job_lvl) * 0.2)

        return 0.6 * overlap + 0.4 * lvl_score

    def _score_activity(self, p) -> float:
        act = p['activity_data']
        if not act:
            return 0.5
        scores = []

        # Response rate — direct 0-1 signal
        if 'response_rate' in act:
            scores.append(min(1.0, act['response_rate']))

        # Profile completeness
        if 'profile_completeness' in act:
            v = act['profile_completeness']
            scores.append(min(1.0, v if v <= 1 else v / 100))

        # Recency
        if 'last_active_days' in act:
            d = act['last_active_days']
            scores.append(max(0.0, 1.0 - d / 365))

        # Engagement
        if 'engagement_score' in act:
            v = act['engagement_score']
            scores.append(min(1.0, v if v <= 1 else v / 100))

        # Notice period — shorter is better
        if 'notice_period_days' in act:
            np_d = act['notice_period_days']
            scores.append(max(0.2, 1.0 - np_d / 180))

        # Generic numeric signals
        if not scores:
            for v in act.values():
                if isinstance(v, (int, float)):
                    scores.append(min(1.0, v / (v + 10)) if v > 0 else 0.0)

        return float(np.mean(scores)) if scores else 0.5

    def _score_trajectory(self, p) -> float:
        wh = p['work_history']
        score = 0.5
        if isinstance(wh, list) and len(wh) >= 2:
            # Job-hopping penalty: many short stints
            short_stints = 0
            for w in wh:
                if isinstance(w, dict):
                    dur = w.get('duration_years', w.get('years', 0))
                    if isinstance(dur, (int, float)) and 0 < dur < 1:
                        short_stints += 1
            if short_stints >= 3:
                score -= 0.2
            elif len(wh) >= 3:
                score += 0.2

        # Education match
        edu_text = ' '.join(str(e) for e in p['education']).lower()
        if any(kw in edu_text for kw in ['bachelor', 'master', 'phd', 'b.tech',
                                          'm.tech', 'mba', 'engineering']):
            score += 0.1

        # Growth verbs in summary
        growth = ['led', 'built', 'scaled', 'shipped', 'launched', 'founded',
                  'mentored', 'architected', 'delivered', 'grew']
        gc = sum(1 for v in growth if v in p['summary'].lower())
        score += min(0.2, gc * 0.04)

        return max(0.0, min(1.0, score))

    def _detect_honeypot(self, p) -> float:
        """Return penalty 0..0.9 if profile looks impossible."""
        penalty = 0.0
        wh = p['work_history']

        # Check 1: experience at a company that didn't exist
        if isinstance(wh, list):
            for w in wh:
                if isinstance(w, dict):
                    dur = w.get('duration_years', w.get('years', 0))
                    founded = w.get('company_founded_year') or w.get('founded')
                    if founded and isinstance(dur, (int, float)) and dur > 0:
                        try:
                            current_year = datetime.now().year
                            company_age = current_year - int(founded)
                            if dur > company_age + 1:
                                penalty = max(penalty, 0.8)
                        except (ValueError, TypeError):
                            pass

        # Check 2: claims expert in many skills with 0 years used
        if p['skills_meta']:
            expert_zero = sum(
                1 for m in p['skills_meta']
                if m['proficiency'] in ('expert', 'advanced') and m['years'] < 0.5
            )
            if expert_zero >= 5:
                penalty = max(penalty, 0.7)

        # Check 3: years_exp drastically exceeds sum of work history durations
        if isinstance(wh, list) and wh and p['years_exp'] > 0:
            total_wh = 0
            for w in wh:
                if isinstance(w, dict):
                    d = w.get('duration_years', w.get('years', 0))
                    if isinstance(d, (int, float)):
                        total_wh += d
            if total_wh > 0 and p['years_exp'] > total_wh * 2.5:
                penalty = max(penalty, 0.5)

        return penalty