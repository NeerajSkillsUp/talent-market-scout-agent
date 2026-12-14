"""Typed state carried between nodes in the LangGraph workflow."""

from typing import Optional, TypedDict


class AgentState(TypedDict):
    """Shared inputs, intermediate results, and outputs for one agent run.

    Each LangGraph node reads the fields it needs and returns a partial mapping
    containing the fields it updates.
    """

    # User intake
    raw_request: str  # Original, unmodified user request.
    role: str  # Normalized job role being researched.
    location: str  # Normalized target city or region.
    seniority: Optional[str]  # Stated seniority, if provided.
    work_mode: Optional[str]  # Stated work mode, if provided.
    currency: str  # Currency code used to normalize compensation reporting.

    # Clarification and human-in-the-loop exchange
    is_clear: bool  # Whether role and location are specific enough to search.
    clarifying_questions: list[str]  # Questions presented when intake is ambiguous.
    clarifying_answers: str  # User's response to the clarifying questions.
    clarification_reasoning: str  # Explanation of the clarity decision.

    # Search and fetch
    search_plan: Optional[dict]  # Search parameters, or None before planning.
    retry_count: int  # Number of search broadening retries already executed.
    postings: list[dict]  # Fetched job postings retained for analysis.
    total_found_api: int  # Total postings reported by the jobs API.
    search_notes: list[str]  # Search decisions, broadening steps, and caveats.

    # Computed market metrics
    demand_stats: dict  # Aggregated demand metrics computed from relevant postings.
    compensation_stats: dict  # Aggregated salary data normalized to one currency/period.
    top_skills: list[dict]  # Ranked skill names and supporting occurrence data.

    # Final output and diagnostics
    brief_json: Optional[dict]  # Serialized MarketBrief, or None until generated.
    brief_markdown: Optional[str]  # Rendered report, or None until generated.
    errors: list[str]  # Errors encountered during the run, with useful context.
