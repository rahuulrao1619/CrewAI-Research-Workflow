"""CrewAI agents, tasks, and local Ollama integration."""

import os
from typing import Callable, Optional

import requests
from crewai import Agent, Crew, LLM, Process, Task


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
HEALTH_CHECK_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_HEALTH_CHECK_TIMEOUT_SECONDS", "5")
)


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelMissingError(RuntimeError):
    """Raised when the required model is not present in the local Ollama server."""


class OllamaTimeoutError(RuntimeError):
    """Raised when a request to the local Ollama server times out."""


class WorkflowExecutionError(RuntimeError):
    """Raised when the crew fails or returns no usable report."""


def _check_ollama() -> None:
    """Check that Ollama is reachable and the requested model is installed."""
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=HEALTH_CHECK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise OllamaTimeoutError(
            "Timed out while checking Ollama. Confirm the server is responsive "
            "and try again."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise OllamaUnavailableError(
            "Could not connect to Ollama. Start Ollama and confirm it is listening "
            f"at {OLLAMA_BASE_URL}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise OllamaUnavailableError(
            f"Ollama returned an error while checking installed models: {exc}"
        ) from exc

    try:
        installed_models = {
            model.get("name", "") for model in response.json().get("models", [])
        }
    except (ValueError, AttributeError) as exc:
        raise OllamaUnavailableError(
            "Ollama returned an invalid response while listing installed models."
        ) from exc

    model_names = {OLLAMA_MODEL, f"{OLLAMA_MODEL}:latest"}
    if not installed_models.intersection(model_names):
        raise OllamaModelMissingError(
            f"The Ollama model '{OLLAMA_MODEL}' is not installed. Run "
            f"`ollama pull {OLLAMA_MODEL}` and try again."
        )


def _make_agents(llm: LLM):
    """Create the three distinct agents used in the sequential workflow."""
    researcher = Agent(
        role="Researcher",
        goal=(
            "Create a detailed evidence brief on the user's topic, separating "
            "well-established knowledge from uncertainty."
        ),
        backstory=(
            "You are a careful research analyst. You organize relevant facts, "
            "examples, benefits, and challenges. You never invent facts, quotations, "
            "or references, and you clearly disclose when information or sources "
            "cannot be independently verified."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    writer = Agent(
        role="Professional Report Writer",
        goal=(
            "Turn the researcher's evidence brief into a clear, balanced, "
            "well-structured Markdown report."
        ),
        backstory=(
            "You are an experienced nonfiction writer. You preserve the limits and "
            "uncertainties in the evidence brief, use descriptive headings, and "
            "include references only when the brief supplies them."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    reviewer = Agent(
        role="Report Reviewer",
        goal=(
            "Return a complete final report that is clear, complete, grammatically "
            "polished, and supported by the supplied evidence."
        ),
        backstory=(
            "You are a meticulous editor and evidence reviewer. You compare the "
            "report with both the research brief and draft, remove or qualify "
            "unsupported claims, preserve uncertainty, and never add fabricated "
            "citations."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    return researcher, writer, reviewer


def run_research_workflow(
    topic: str,
    task_callback: Optional[Callable] = None,
) -> str:
    """Run the sequential research, writing, and review tasks and return Markdown."""
    if not topic.strip():
        raise WorkflowExecutionError("Research topic cannot be empty.")

    _check_ollama()

    try:
        llm = LLM(
            model=f"ollama/{OLLAMA_MODEL}",
            base_url=OLLAMA_BASE_URL,
            timeout=OLLAMA_TIMEOUT_SECONDS,
            temperature=0.2,
        )
        researcher, writer, reviewer = _make_agents(llm)

        research_task = Task(
            description=(
                "Prepare a detailed evidence brief about: {topic}\n\n"
                "Identify relevant facts, examples, benefits, and challenges. "
                "Distinguish established information from uncertainty. Do not "
                "invent statistics, quotations, or references. Because you have "
                "no web-browsing tool, do not claim sources were checked or "
                "verified. Include source names only when you can identify them "
                "reliably, and label any source details that still require "
                "verification. State important limitations."
            ),
            expected_output=(
                "A detailed evidence brief with topic scope, key points, benefits, "
                "challenges, relevant examples, uncertainty, and carefully qualified "
                "source information."
            ),
            agent=researcher,
        )
        writing_task = Task(
            description=(
                "Write a professional Markdown research report about {topic} using "
                "the researcher's evidence brief. Use a descriptive title, an "
                "introduction, informative section headings, and a conclusion. "
                "Preserve qualifications and limitations; do not add unsupported "
                "facts or references."
            ),
            expected_output=(
                "A complete, readable Markdown report based only on the evidence "
                "brief, with appropriate headings and an honest references or "
                "source-limitations section."
            ),
            agent=writer,
            context=[research_task],
        )
        review_task = Task(
            description=(
                "Review the research brief and draft report about {topic}. Check "
                "clarity, completeness, evidence use, unsupported claims, grammar, "
                "and structure. Correct issues and return the complete refined "
                "Markdown report only. Do not invent facts or citations."
            ),
            expected_output=(
                "The complete final reviewed Markdown report, ready to display and "
                "download."
            ),
            agent=reviewer,
            context=[research_task, writing_task],
        )

        crew = Crew(
            agents=[researcher, writer, reviewer],
            tasks=[research_task, writing_task, review_task],
            process=Process.sequential,
            verbose=False,
            task_callback=task_callback,
        )
        result = crew.kickoff(inputs={"topic": topic})
    except (OllamaTimeoutError, OllamaUnavailableError, OllamaModelMissingError):
        raise
    except Exception as exc:
        error_text = str(exc).lower()
        if "timeout" in error_text or "timed out" in error_text:
            raise OllamaTimeoutError(
                "The Ollama model request timed out. Try again, or increase "
                "OLLAMA_TIMEOUT_SECONDS."
            ) from exc
        raise WorkflowExecutionError(
            f"CrewAI could not complete the report: {exc}"
        ) from exc

    report = getattr(result, "raw", None)
    if not isinstance(report, str) or not report.strip():
        raise WorkflowExecutionError(
            "The workflow completed but returned an empty report."
        )
    return report.strip()
