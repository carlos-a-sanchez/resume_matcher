# Resume Matcher Agent

An AI-powered agent that analyzes how well a resume matches a job description. It uses a LangChain tool-calling agent backed by OpenAI GPT-4o to:

1. **Extract** skills, experience, education, and key attributes from the resume.
2. **Parse** required and preferred qualifications from the job description.
3. **Score** the overall match (0–100) across skills, experience, and education.
4. **Recommend** specific improvements the candidate can make to strengthen their application.

---

## Requirements

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/carlos-a-sanchez/resume_matcher.git
cd resume_matcher

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env
# Open .env and replace the placeholder with your actual OpenAI API key
```

---

## Usage

```bash
python agent.py --resume <resume_file_or_text> --job <job_description_file_or_text>
```

### Examples

Pass file paths:

```bash
python agent.py --resume resume.txt --job job_description.txt
```

Pass raw text directly:

```bash
python agent.py \
  --resume "Software engineer with 5 years of Python experience..." \
  --job "We are looking for a senior Python developer..."
```

### Sample Output

```
🤖 Resume Matcher Agent starting analysis...

> Entering new AgentExecutor chain...
  [Tool calls: extract_resume_skills, extract_job_requirements, compute_match_score]
> Finished chain.

============================================================
📊 ANALYSIS COMPLETE
============================================================
**Overall Match Score: 78/100**

✅ Matched Skills: Python, REST APIs, Docker, PostgreSQL
❌ Missing Skills: Kubernetes, Terraform

📝 Recommendations:
1. Add Kubernetes experience or take a certification course.
2. Highlight your Docker experience more prominently.
3. Tailor your summary to emphasize cloud-native development.
```

---

## Project Structure

```
resume_matcher/
├── agent.py          # LangChain agent with resume/job parsing and scoring tools
├── requirements.txt  # Python dependencies
├── .env.example      # Template for environment variables
└── README.MD
```

---

## How It Works

The agent is built with **LangChain's tool-calling agent** pattern:

| Tool | Description |
|------|-------------|
| `extract_resume_skills` | Parses skills, experience, education, and certifications from a resume |
| `extract_job_requirements` | Parses required/preferred skills and qualifications from a job posting |
| `compute_match_score` | Computes an overall match score and generates recommendations |

The orchestrating agent (GPT-4o) calls these tools in sequence and synthesizes a human-friendly report.
