"""Parse job description into structured requirements."""
import re


class JobParser:
    TECH_SKILLS = [
        'python', 'java', 'javascript', 'typescript', 'c++', 'go', 'rust',
        'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'fastapi',
        'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform',
        'sql', 'nosql', 'mongodb', 'postgresql', 'mysql', 'redis', 'elasticsearch',
        'machine learning', 'deep learning', 'nlp', 'computer vision', 'llm', 'rag',
        'tensorflow', 'pytorch', 'scikit-learn', 'pandas', 'numpy', 'huggingface',
        'spark', 'hadoop', 'kafka', 'airflow', 'dbt', 'snowflake',
        'git', 'ci/cd', 'jenkins', 'devops', 'agile', 'scrum',
        'rest api', 'graphql', 'microservices', 'system design',
        'vector search', 'embeddings', 'transformers', 'fine-tuning',
        'tableau', 'power bi', 'statistics', 'a/b testing',
        'ios', 'android', 'flutter', 'react native', 'swift', 'kotlin',
        'figma', 'ui/ux', 'product management',
        'recruitment', 'talent acquisition', 'hr', 'sourcing',
        'sales', 'marketing', 'content', 'seo', 'sem',
        'accounting', 'finance', 'audit', 'taxation',
        'project management', 'leadership', 'mentoring',
        'mechanical', 'civil', 'electrical', 'autocad', 'solidworks',
    ]

    SENIORITY = {
        'intern': 0, 'junior': 1, 'entry': 1, 'associate': 2,
        'mid': 3, 'senior': 4, 'lead': 5, 'principal': 6, 'staff': 6,
        'architect': 6, 'manager': 5, 'director': 7, 'head': 7, 'vp': 8, 'cxo': 9
    }

    def parse(self, jd_text: str) -> dict:
        text = (jd_text or "").strip()
        lower = text.lower()

        skills = [s for s in self.TECH_SKILLS if s in lower]

        # Experience
        exp_min, exp_max = 0, 99
        m = re.search(r'(\d+)\s*[-–to]+\s*(\d+)\s*(?:\+)?\s*(?:years?|yrs?)', lower)
        if m:
            exp_min, exp_max = int(m.group(1)), int(m.group(2))
        else:
            m = re.search(r'(\d+)\+?\s*(?:years?|yrs?)', lower)
            if m:
                exp_min = int(m.group(1))
                exp_max = exp_min + 5

        # Seniority
        seniority = 3
        for kw, lvl in self.SENIORITY.items():
            if kw in lower:
                seniority = max(seniority, lvl)

        # Title (first non-empty line)
        title = ""
        for line in text.split('\n'):
            line = line.strip()
            if line and len(line) < 120:
                title = line
                break

        # Location
        loc_match = re.search(r'\b(bangalore|bengaluru|mumbai|delhi|hyderabad|chennai|pune|noida|gurgaon|remote|hybrid)\b', lower)
        location = loc_match.group(1) if loc_match else ""

        # Split skills into required (first 60%) vs preferred
        split = max(1, int(len(skills) * 0.6))
        required = skills[:split]
        preferred = skills[split:]

        return {
            'title': title,
            'full_text': text,
            'required_skills': required,
            'preferred_skills': preferred,
            'all_skills': skills,
            'experience_min': exp_min,
            'experience_max': exp_max,
            'seniority_level': seniority,
            'location': location,
        }