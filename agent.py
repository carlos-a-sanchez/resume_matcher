"""Resume Matcher Agent

An AI-powered agent that analyzes how well a resume matches a job description.
It extracts skills and requirements from both documents, computes a match score,
and provides actionable recommendations.

Usage:
    python agent.py --resume <path_or_text> --job <path_or_text>
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def extract_resume_skills(resume_text: str) -> str:
    """Extract skills, experience, education, and key attributes from a resume.

    Args:
        resume_text: The full text content of the candidate's resume.

    Returns:
        A JSON string with keys: skills, experience_years, education, certifications,
        job_titles, and summary.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = (
        "You are a resume parser. Extract the following information from the resume "
        "and return ONLY a valid JSON object with these keys:\n"
        "- skills: list of technical and soft skills\n"
        "- experience_years: total years of professional experience (integer)\n"
        "- education: list of degrees/institutions\n"
        "- certifications: list of certifications\n"
        "- job_titles: list of previous job titles\n"
        "- summary: one-sentence professional summary\n\n"
        f"Resume:\n{resume_text}"
    )
    response = llm.invoke(prompt)
    return response.content


@tool
def extract_job_requirements(job_description: str) -> str:
    """Extract required and preferred skills, experience, and qualifications from a job description.

    Args:
        job_description: The full text of the job posting.

    Returns:
        A JSON string with keys: required_skills, preferred_skills, min_experience_years,
        required_education, responsibilities, and role_summary.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = (
        "You are a job requirements parser. Extract the following information from the "
        "job description and return ONLY a valid JSON object with these keys:\n"
        "- required_skills: list of mandatory skills\n"
        "- preferred_skills: list of nice-to-have skills\n"
        "- min_experience_years: minimum years of experience required (integer, 0 if not specified)\n"
        "- required_education: required education level\n"
        "- responsibilities: list of main responsibilities\n"
        "- role_summary: one-sentence summary of the role\n\n"
        f"Job Description:\n{job_description}"
    )
    response = llm.invoke(prompt)
    return response.content


@tool
def compute_match_score(resume_data: str, job_data: str) -> str:
    """Compute a match score between a parsed resume and parsed job requirements.

    Args:
        resume_data: JSON string output from extract_resume_skills.
        job_data: JSON string output from extract_job_requirements.

    Returns:
        A JSON string with keys: overall_score (0-100), skills_score, experience_score,
        education_score, matched_skills, missing_skills, and recommendations.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = (
        "You are a recruitment specialist. Given a candidate's parsed resume data and "
        "parsed job requirements, compute a match score and return ONLY a valid JSON "
        "object with these keys:\n"
        "- overall_score: integer 0-100 representing overall fit\n"
        "- skills_score: integer 0-100 for skill alignment\n"
        "- experience_score: integer 0-100 for experience level match\n"
        "- education_score: integer 0-100 for education fit\n"
        "- matched_skills: list of skills the candidate has that the job requires\n"
        "- missing_skills: list of required skills the candidate lacks\n"
        "- recommendations: list of 3-5 actionable suggestions to improve the match\n\n"
        f"Resume Data:\n{resume_data}\n\n"
        f"Job Requirements:\n{job_data}"
    )
    response = llm.invoke(prompt)
    return response.content


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a professional Resume Matcher agent. Your job is to:

1. Extract skills and attributes from the candidate's resume using the extract_resume_skills tool.
2. Extract requirements from the job description using the extract_job_requirements tool.
3. Compute a comprehensive match score using the compute_match_score tool.
4. Present the final results in a clear, human-friendly format.

Always use all three tools in sequence, then summarize the findings in a structured report that includes:
- Overall match score (percentage)
- Skills breakdown (matched vs missing)
- Experience and education fit
- Top recommendations for improving the candidate's application

Be encouraging but honest in your assessment.
"""


def build_agent() -> AgentExecutor:
    """Build and return the resume matcher agent executor."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    tools = [extract_resume_skills, extract_job_requirements, compute_match_score]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


def read_input(source: str) -> str:
    """Read text from a file path or return the string directly."""
    path = Path(source)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return source


def format_result(result: dict[str, Any]) -> str:
    """Format the agent's output for display."""
    return result.get("output", "")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume Matcher Agent – scores how well a resume fits a job description."
    )
    parser.add_argument(
        "--resume",
        required=True,
        help="Path to a plain-text resume file or raw resume text.",
    )
    parser.add_argument(
        "--job",
        required=True,
        help="Path to a job description file or raw job description text.",
    )
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(
            "Error: OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        sys.exit(1)

    resume_text = read_input(args.resume)
    job_text = read_input(args.job)

    agent_executor = build_agent()

    user_message = (
        f"Please analyze how well this candidate's resume matches the job description.\n\n"
        f"=== RESUME ===\n{resume_text}\n\n"
        f"=== JOB DESCRIPTION ===\n{job_text}"
    )

    print("\n🤖 Resume Matcher Agent starting analysis...\n")
    result = agent_executor.invoke({"input": user_message})
    print("\n" + "=" * 60)
    print("📊 ANALYSIS COMPLETE")
    print("=" * 60)
    print(format_result(result))


if __name__ == "__main__":
    main()
