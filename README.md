# CrewAI Researcher-Writer-Reviewer Workflow

A Streamlit application that uses three sequential CrewAI agents and a local
Ollama model to create a reviewed Markdown research report. No OpenAI API key
or hosted LLM is used.

> **Source limitations:** The agents do not have a web-search tool. They work
> from the local model's existing knowledge and the requested topic, so the
> application cannot independently verify current facts or references. The
> prompts instruct the agents not to fabricate citations and to disclose
> uncertainty.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download) installed and running
- Enough memory and disk space to run the `llama3.1:8b` model locally

## Installation

Open a terminal in the `crewai_research_workflow` directory.

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and start Ollama

Install Ollama using the instructions for your operating system at
[ollama.com/download](https://ollama.com/download). Start the Ollama
application; on systems where the CLI is available, you can also run:

```bash
ollama serve
```

In another terminal, download the required model:

```bash
ollama pull llama3.1:8b
```

The application checks the local Ollama server and confirms the model is
installed before starting a report.

### 4. Run the application

From this directory:

```bash
streamlit run app.py
```

## Usage

1. Enter a focused topic in the research-topic field.
2. Select **Generate Report** and allow the three agents to complete.
3. Read the reviewed report in the application or use **Download Final Report**
   to save it as Markdown.
4. The generated report is also saved at `output/final_report.md`.

The application retains the latest report in Streamlit session state so it
remains available while you interact with the current session.

## Configuration

Optional environment variables:

- `OLLAMA_BASE_URL` — Ollama server URL; defaults to
  `http://localhost:11434`.
- `OLLAMA_MODEL` — local model name; defaults to `llama3.1:8b`.
- `OLLAMA_TIMEOUT_SECONDS` — model request timeout; defaults to `300`.
- `OLLAMA_HEALTH_CHECK_TIMEOUT_SECONDS` — server check timeout; defaults to
  `5`.

## Workflow

The application creates a **Researcher**, **Writer**, and **Reviewer** with
distinct roles, goals, and backstories. The CrewAI process is sequential:

1. Researcher creates an evidence brief.
2. Writer drafts a structured report with `context=[research_task]`.
3. Reviewer checks the brief and draft with
   `context=[research_task, writing_task]` and returns the complete final
   report.
