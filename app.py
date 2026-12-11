"""Streamlit interface for the local CrewAI research workflow."""

from pathlib import Path

import streamlit as st

from crew_workflow import (
    OllamaModelMissingError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    WorkflowExecutionError,
    run_research_workflow,
)


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_DIR / "output" / "final_report.md"

st.set_page_config(
    page_title="CrewAI Researcher-Writer-Reviewer",
    page_icon=":memo:",
    layout="wide",
)

st.title("CrewAI Researcher-Writer-Reviewer Workflow")
st.markdown(
    "Generate a structured research report with three collaborating agents "
    "powered entirely by your local **Ollama `llama3.1:8b` model**. "
    "The agents work from the model's existing knowledge; they do not browse "
    "the web or independently verify sources."
)

if "final_report" not in st.session_state:
    st.session_state.final_report = ""

topic = st.text_area(
    "Research topic",
    placeholder="For example: Benefits and challenges of using solar energy in cities",
    height=120,
    help="Be specific about the subject and any scope you want the report to cover.",
)

if st.button("Generate Report", type="primary", use_container_width=True):
    if not topic.strip():
        st.error("Enter a research topic before generating a report.")
    else:
        completed_agents = []
        agent_names = ["Researcher", "Writer", "Reviewer"]

        with st.status("Preparing the local Ollama workflow...", expanded=True) as status:
            progress_area = st.empty()

            def update_progress(_task_output):
                completed_agents.append(agent_names[len(completed_agents)])
                if len(completed_agents) < len(agent_names):
                    next_agent = agent_names[len(completed_agents)]
                    status.update(label=f"{next_agent} agent is working...")
                else:
                    status.update(label="All agents completed the report.")
                progress_area.markdown(
                    "\n".join(f"- [x] {name} complete" for name in completed_agents)
                    + (
                        f"\n- [...] {agent_names[len(completed_agents)]} in progress"
                        if len(completed_agents) < len(agent_names)
                        else ""
                    )
                )

            try:
                status.update(label="Researcher agent is working...")
                progress_area.markdown("- [...] Researcher in progress")
                with st.spinner("The three agents are generating your report..."):
                    report = run_research_workflow(
                        topic.strip(),
                        task_callback=update_progress,
                    )
                if not report.strip():
                    raise WorkflowExecutionError(
                        "The workflow completed without producing a report."
                    )

                st.session_state.final_report = report.strip()
                REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
                REPORT_PATH.write_text(report.rstrip() + "\n", encoding="utf-8")
                status.update(label="Report generated and saved.", state="complete")
            except OllamaUnavailableError as exc:
                status.update(label="Ollama is unavailable.", state="error")
                st.error(str(exc))
            except OllamaModelMissingError as exc:
                status.update(label="The required Ollama model is missing.", state="error")
                st.error(str(exc))
            except OllamaTimeoutError as exc:
                status.update(label="Ollama request timed out.", state="error")
                st.error(str(exc))
            except WorkflowExecutionError as exc:
                status.update(label="Report generation failed.", state="error")
                st.error(str(exc))
            except OSError as exc:
                status.update(label="Could not save the report.", state="error")
                st.error(f"Could not save the report to {REPORT_PATH}: {exc}")

if st.session_state.final_report:
    st.divider()
    st.subheader("Final reviewed report")
    st.markdown(st.session_state.final_report)
    st.download_button(
        label="Download Final Report",
        data=st.session_state.final_report + "\n",
        file_name="final_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
