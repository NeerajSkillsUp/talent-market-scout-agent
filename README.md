# Talent Market Scout Agent

## Overview

The Talent Market Scout Agent helps Customer Success Managers (CSMs), customer
success leaders, and recruiters make better-informed hiring decisions. Give it a
role and location (for example, “Customer Success Manager, Toronto”) and it
researches job-posting demand, recent activity, disclosed compensation, common
skills, and hiring recommendations. The workflow can also be used for other
professional roles.

The agent searches public Adzuna job listings, filters for role relevance, computes
market metrics in Python, and produces a structured market brief with an executive
Markdown version. Gemini is used for language understanding and structured
classification; numeric aggregation is deterministic Python.

## Architecture & Graph Flow

```mermaid
graph TD
    START --> intake
    intake -->|unclear and questions exist| clarify
    intake -->|otherwise| plan_search
    clarify --> plan_search
    plan_search --> fetch_postings
    fetch_postings -->|under 10 postings and fewer than 2 retries| broaden_search
    fetch_postings -->|otherwise| analyze_market
    broaden_search --> fetch_postings
    analyze_market --> write_brief
    write_brief --> END
```

The graph is a LangGraph `StateGraph` with these nodes:

1. **`intake`** extracts the role, location, seniority, work mode, and currency,
   then determines whether the request is sufficiently specific.
2. **`clarify`** pauses for a user response when the role or geography is
   ambiguous, then resolves the request and records any assumptions.
3. **`plan_search`** creates Adzuna title variants, country code, location, and
   lookback window.
4. **`fetch_postings`** invokes the Adzuna search tool, merges results, and
   deduplicates postings.
5. **`broaden_search`** widens title/location scope and increases the age window
   after a low-yield fetch; no more than two retries are routed.
6. **`analyze_market`** classifies postings in batches, extracts canonical skills,
   and calculates demand and compensation metrics deterministically.
7. **`write_brief`** generates the Pydantic `MarketBrief` and renders Markdown.

`AgentState` carries the original request and normalized intake fields
(`raw_request`, `role`, `location`, `seniority`, `work_mode`, `currency`); HITL
fields (`is_clear`, `clarifying_questions`, `clarifying_answers`,
`clarification_reasoning`); search/fetch data (`search_plan`, `retry_count`,
`postings`, `total_found_api`, `search_notes`); computed metrics (`demand_stats`,
`compensation_stats`, `top_skills`); and outputs/diagnostics (`brief_json`,
`brief_markdown`, `errors`).

`route_after_intake` sends unclear requests with questions to `clarify`; all other
requests go to `plan_search`. `route_after_fetch` sends fewer than 10 unique
postings to `broaden_search` while fewer than two retries have run; otherwise it
continues to analysis. A `MemorySaver` checkpointer stores graph state by
`thread_id`. The `interrupt()` call suspends an ambiguous run; the CLI or UI resumes
the same thread with `Command(resume=answer)`.

### Confidence Tag Thresholds

- **High:** at least 25 postings support a consistent signal.
- **Medium:** 10–24 supporting postings.
- **Low:** fewer than 10 supporting postings.

Apply the threshold to each insight's own `evidence_count` (for example, disclosed
postings for compensation and postings for the leading skill). Partial disclosure
is a caveat to describe, not a reason to promote a sub-10 result to Medium.

## Setup & Running

1. Install Python 3.11 or newer.
2. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux, use `python3.11 -m venv .venv` and
   `source .venv/bin/activate`.
3. Install dependencies:

   ```shell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and add your Gemini API key and Adzuna app ID/key.
   Keep `.env` private; it is ignored by Git.
5. Run a request in the terminal (an ambiguous request prompts for an answer):

   ```shell
   python main.py --request "Customer Success Manager, Toronto"
   ```
6. Generate the clear and ambiguous assessment samples:

   ```shell
   python main.py --generate-samples
   ```
7. Launch the Streamlit interface:

   ```shell
   streamlit run app.py
   ```

## Known Limitations

- Public job listings often omit salary or contain estimated/predicted values.
  Compensation results may therefore reflect a small, biased disclosed subset.
- FX conversion uses static reference rates in `src/tools.py`, not live rates, and
  monthly/hourly annualization is heuristic.
- Adzuna title and location matching can include irrelevant postings or miss
  suitable ones; relevance filtering is model-based and not perfect.
- `MemorySaver` is process-local and in-memory. Paused sessions do not survive a
  server restart and are not shared across multiple app workers.
