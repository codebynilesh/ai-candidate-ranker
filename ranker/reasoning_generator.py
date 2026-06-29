"""Generate varied, specific reasoning strings per candidate."""
import random


class ReasoningGenerator:
    def __init__(self, job_profile):
        self.job = job_profile
        random.seed(42)  # deterministic

    def generate(self, p, rank: int) -> str:
        parts = []

        # Anchor: title + experience
        title = p.get('title') or 'Candidate'
        years = p.get('years_exp', 0)
        if years > 0:
            parts.append(f"{title} with {years:.1f} yrs experience")
        else:
            parts.append(f"{title}")

        # Top skills overlap with JD
        cand_skills = set(p.get('skills', []))
        all_jd_skills = set(self.job['required_skills'] + self.job['preferred_skills'])
        matched = list(cand_skills & all_jd_skills)[:3]
        if matched:
            parts.append(f"matches {', '.join(matched)}")
        else:
            sk_n = len(cand_skills)
            parts.append(f"{sk_n} listed skills with partial JD overlap")

        # Activity signal
        act = p.get('activity_data', {})
        if 'response_rate' in act:
            rr = act['response_rate']
            if rr >= 0.7:
                parts.append(f"strong response rate {rr:.2f}")
            elif rr >= 0.4:
                parts.append(f"moderate response rate {rr:.2f}")
            else:
                parts.append(f"low response rate {rr:.2f}")

        # Notice period concern
        if 'notice_period_days' in act and act['notice_period_days'] > 90:
            parts.append(f"long notice period ({int(act['notice_period_days'])}d)")

        # Honeypot flag
        if p.get('honeypot_penalty', 0) > 0.4:
            parts.append("flagged for inconsistent profile signals")

        # Rank-consistent framing
        if rank <= 10:
            tone = "strong overall fit"
        elif rank <= 30:
            tone = "solid candidate with good alignment"
        elif rank <= 60:
            tone = "reasonable fit with some gaps"
        else:
            tone = "borderline fit, included as additional consideration"

        sentence = "; ".join(parts) + f". {tone.capitalize()}."
        return sentence[:280]