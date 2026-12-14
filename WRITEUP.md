## Architecture

The agent uses an explicit LangGraph `StateGraph` rather than a free-form ReAct
loop so its decisions, retries, human pause, and final report follow a visible,
bounded workflow. A typed `AgentState` carries normalized intake, clarification
data, search plans, fetched postings, computed market metrics, diagnostics, and
final output between nodes. This makes the handoffs inspectable and keeps each
node responsible for one stage.

Language tasks use Gemini with Pydantic structured outputs: role/location
clarification, search planning, relevance and skill extraction, and the final
`MarketBrief`. In contrast, `tools.py` handles API normalization, deduplication,
recency, employer counts, salary statistics, FX conversion, and skill aggregation
with deterministic Python. This split avoids asking a language model to calculate
percentiles or silently reconcile duplicate postings. The graph also bounds
search broadening to two retries, while analysis processes postings in batches to
control context size.

## Human-in-the-Loop

After intake, `route_after_intake` sends a request to clarification only when the
role or geography is unclear and the model has produced questions. The
`clarify_node` calls LangGraph `interrupt()` with the questions and reasoning.
With a `MemorySaver` checkpointer and a stable `thread_id`, the graph stores its
pending execution and returns control to the CLI or Streamlit UI. The interface
shows the questions, and resumes that exact run with
`Command(resume=user_answer)` rather than starting the workflow over.

The clarification node makes a second structured extraction from the original
request and response. If the reply is vague (for example, “any”), it applies
documented role/geography defaults, records those assumptions in the state, and
sets `is_clear=True`. This prevents an unbounded clarification loop while
preserving an audit trail of what was inferred.

## Failure Modes

The most important market-data limitation is salary disclosure: public job boards
often omit compensation, and disclosed or predicted values may not represent the
whole market. The resulting median and middle range can be skewed by the small
subset that publishes pay. Hourly/monthly annualization is heuristic, and FX
conversion uses static reference rates rather than current exchange data.

Adzuna search results can contain title and location noise. Broadening a search
may improve recall while reducing precision, and model-based relevance filtering
can still retain or reject the wrong posting. API errors are recorded, but a
network outage or missing credentials can leave too little data for meaningful
conclusions. Confidence tags communicate sample size and evidence limits; they
do not remove those limitations.

`MemorySaver` stores checkpoints only in the running process. Restarting the
server loses pending pauses, and separate workers do not share the same state.
The local Adzuna response cache reduces repeated API calls, but it does not make
workflow checkpoints durable.

## What's Next

With more time, I would add a second `interrupt()` so a hiring manager can approve
or edit the proposed `SearchPlan` before API calls. Large relevance-analysis
batches could be parallelized with LangGraph's `Send` API, while preserving
deterministic aggregation after fan-in. I would replace `MemorySaver` with a
durable Postgres or SQLite checkpointer for restart-safe sessions and multi-worker
deployment. Finally, a LangGraph `Store` could persist user-approved currency,
market, and role defaults across separate runs, with clear controls for editing
or deleting those preferences.
