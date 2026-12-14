"""LangGraph nodes for the Talent Market Scout Agent."""

from __future__ import annotations

from collections import Counter
import json
import os
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from src.schemas import (
    BatchSkillResult,
    ClarificationDecision,
    MarketBrief,
    SearchPlan,
)
from src.state import AgentState
from src.tools import (
    aggregate_skills,
    compute_compensation_stats,
    compute_demand_stats,
    deduplicate_postings,
    search_adzuna_jobs,
)

load_dotenv()


def get_llm(temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required to run the agent.")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not model:
        model = "gemini-2.5-flash"
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=api_key,
    )


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _is_vague_answer(answer: str) -> bool:
    normalized = " ".join(answer.casefold().strip().split())
    vague_answers = {
        "any",
        "anywhere",
        "anything",
        "any is fine",
        "anywhere is fine",
        "doesn't matter",
        "does not matter",
        "no preference",
        "not sure",
        "standard",
        "whatever",
        "whatever you think",
        "you decide",
    }
    return normalized in vague_answers or normalized in {"idk", "i don't know"}


def _default_country_location(currency: str) -> str:
    country_by_currency = {
        "AUD": "Australia",
        "CAD": "Canada",
        "EUR": "Germany",
        "GBP": "United Kingdom",
        "INR": "India",
        "USD": "United States",
    }
    return country_by_currency.get(currency.upper(), "United States")


def _is_broad_location(location: str) -> bool:
    parts = [part.strip().casefold() for part in location.split(",")]
    us_states = {
        "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
        "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
        "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
        "maine", "maryland", "massachusetts", "michigan", "minnesota",
        "mississippi", "missouri", "montana", "nebraska", "nevada",
        "new hampshire", "new jersey", "new mexico", "new york",
        "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
        "pennsylvania", "rhode island", "south carolina", "south dakota",
        "tennessee", "texas", "utah", "vermont", "virginia", "washington",
        "west virginia", "wisconsin", "wyoming",
    }
    return bool(parts) and parts[0] in us_states and len(parts) <= 2


def _resolve_vague_role(role: str) -> str:
    normalized = " ".join(role.casefold().split())
    if normalized in {"engineer", "developer", "software professional"}:
        return "Software Engineer"
    if normalized in {"analyst", "data professional"}:
        return "Data Analyst"
    if normalized in {"", "unknown", "any"}:
        return "Software Engineer"
    return role.strip()


def intake_node(state: AgentState) -> dict:
    """Extract role and location and decide whether clarification is needed."""
    prefilled = {
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency", "USD"),
    }
    prompt = (
        "Analyze this job-market request for a job search. Return a structured "
        "ClarificationDecision. The role must identify a specific discipline, not "
        "just 'Engineer' or another broad family. The location must identify a "
        "searchable city or an explicitly statewide/countrywide scope; a state or "
        "large region without scope is ambiguous. Ask one to three concise questions "
        "only for missing or ambiguous details. Do not invent user preferences.\n\n"
        f"Raw request:\n{state.get('raw_request', '')}\n\n"
        f"Pre-filled intake fields:\n{_json(prefilled)}"
    )
    decision = get_llm().with_structured_output(
        ClarificationDecision,
        method="json_schema",
    ).invoke(prompt)

    return {
        "role": decision.extracted_role,
        "location": decision.extracted_location,
        "seniority": decision.extracted_seniority or prefilled["seniority"],
        "work_mode": decision.extracted_work_mode or prefilled["work_mode"],
        "currency": decision.inferred_currency,
        "is_clear": decision.is_clear,
        "clarifying_questions": decision.questions,
        "clarification_reasoning": decision.reasoning,
        "clarifying_answers": state.get("clarifying_answers", "None required"),
        "retry_count": state.get("retry_count", 0),
        "postings": state.get("postings", []),
        "total_found_api": state.get("total_found_api", 0),
        "search_notes": state.get("search_notes", []),
        "errors": state.get("errors", []),
    }


def clarify_node(state: AgentState) -> dict:
    """Pause for user input, then resolve the request without looping."""
    answer = interrupt(
        {
            "questions": state["clarifying_questions"],
            "reasoning": state["clarification_reasoning"],
        }
    )
    answer_text = (
        answer
        if isinstance(answer, str)
        else json.dumps(answer, ensure_ascii=False, default=str)
    )
    prompt = (
        "Resolve the job-market request using the user's clarification. Return a "
        "ClarificationDecision with is_clear=true and no further questions. If the "
        "answer is vague, use the most reasonable explicit defaults and explain "
        "them in reasoning; do not ask another question.\n\n"
        f"Original request: {state.get('raw_request', '')}\n"
        f"Current role and location: {_json({'role': state.get('role', ''), 'location': state.get('location', '')})}\n"
        f"Clarifying questions: {_json(state.get('clarifying_questions', []))}\n"
        f"User's answer: {answer_text}\n"
        f"Other known preferences: {_json({'seniority': state.get('seniority'), 'work_mode': state.get('work_mode'), 'currency': state.get('currency', 'USD')})}"
    )
    decision = get_llm().with_structured_output(
        ClarificationDecision,
        method="json_schema",
    ).invoke(prompt)

    role = decision.extracted_role.strip() or str(state.get("role", "")).strip()
    location = decision.extracted_location.strip() or str(
        state.get("location", "")
    ).strip()
    assumptions: list[str] = []
    if _is_vague_answer(answer_text) or not decision.is_clear:
        original_role = role
        role = _resolve_vague_role(role)
        if role != original_role:
            assumptions.append(
                f"Interpreted the broad role {original_role or 'not specified'!r} "
                f"as {role!r} because the clarification was non-specific."
            )

        if not location or location.casefold() in {
            "any",
            "anywhere",
            "unknown",
        }:
            location = _default_country_location(
                decision.inferred_currency or state.get("currency", "USD")
            )
            assumptions.append(
                f"Used {location} as the search geography because the clarification "
                "did not specify a location."
            )
        elif (
            (not decision.is_clear or _is_broad_location(location))
            and not any(
                scope in location.casefold()
                for scope in (
                    "statewide",
                    "nationwide",
                    "metro-wide",
                    "region-wide",
                )
            )
        ):
            location = f"{location} (statewide/region-wide)"
            assumptions.append(
                f"Interpreted {location!r} as a broad-area search because no city "
                "or narrower scope was selected."
            )
        if _is_vague_answer(answer_text):
            assumptions.append(
                "The user's clarification was non-specific; reasonable defaults "
                "were selected to allow the search to proceed."
            )

    search_notes = list(state.get("search_notes", []))
    search_notes.extend(assumptions)
    return {
        "role": role or "Software Engineer",
        "location": location or _default_country_location(decision.inferred_currency),
        "seniority": decision.extracted_seniority or state.get("seniority"),
        "work_mode": decision.extracted_work_mode or state.get("work_mode"),
        "currency": decision.inferred_currency or state.get("currency", "USD"),
        "is_clear": True,
        "clarifying_answers": answer_text,
        "clarification_reasoning": decision.reasoning,
        "search_notes": search_notes,
    }


def plan_search_node(state: AgentState) -> dict:
    """Generate an Adzuna search plan from the resolved intake."""
    context = {
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency", "USD"),
    }
    prompt = (
        "Create a practical Adzuna SearchPlan for relevant job postings. Return two "
        "to four title variants, ordered from the exact role to slightly broader "
        "synonyms. Preserve the resolved geography and choose the matching lowercase "
        "two-letter Adzuna country code. Use a 30-day lookback and target at least "
        "30 relevant postings unless the context supports another choice. Do not "
        "include seniority or work mode in every variant unless it improves search "
        f"precision.\n\nResolved intake:\n{_json(context)}"
    )
    plan = get_llm().with_structured_output(
        SearchPlan,
        method="json_schema",
    ).invoke(prompt)
    return {"search_plan": plan.model_dump()}


def fetch_postings_node(state: AgentState) -> dict:
    """Search Adzuna using Gemini tool calls and merge unique results."""
    plan = state.get("search_plan") or {}
    title_variants = plan.get("title_variants") or [state.get("role", "")]
    location = plan.get("location", state.get("location", ""))
    country = plan.get("country_code", "us")
    max_days_old = plan.get("max_days_old", 30)
    planned_calls = [
        {
            "what": title,
            "where": location,
            "country": country,
            "max_days_old": max_days_old,
            "results_per_page": 50,
        }
        for title in title_variants
    ]
    prompt = (
        "Search Adzuna for the planned job titles. Call the search_adzuna_jobs tool "
        "once for each title variant using the exact planned location, country, "
        "max_days_old, and results_per_page=50. Do not answer from memory; execute "
        f"the searches.\n\nPlanned searches:\n{_json(planned_calls)}"
    )
    errors = list(state.get("errors", []))
    tool_calls: list[dict] = []
    try:
        response = get_llm(0.0).bind_tools([search_adzuna_jobs]).invoke(prompt)
        tool_calls = getattr(response, "tool_calls", []) or []
    except Exception as error:
        errors.append(
            "Gemini tool-call planning failed "
            f"({type(error).__name__}); deterministic Adzuna calls were used."
        )

    if tool_calls:
        call_arguments = [tool_call.get("args", {}) for tool_call in tool_calls]
    else:
        call_arguments = planned_calls

    new_postings: list[dict] = []
    total_found_this_fetch = 0
    for arguments in call_arguments:
        if not isinstance(arguments, dict):
            errors.append("Gemini emitted an invalid Adzuna tool-call argument object.")
            continue
        try:
            result = search_adzuna_jobs.invoke(arguments)
        except Exception as error:
            errors.append(
                "Adzuna tool invocation failed "
                f"({type(error).__name__}) for {arguments.get('what', 'a planned title')}."
            )
            continue
        if not isinstance(result, dict):
            errors.append("Adzuna tool returned an invalid response.")
            continue
        if result.get("status") == "error":
            errors.append(
                f"Adzuna search for {arguments.get('what', 'a planned title')} failed: "
                f"{result.get('error', 'unknown API error')}"
            )
            continue
        try:
            total_found_this_fetch += max(int(result.get("total_count", 0)), 0)
        except (TypeError, ValueError):
            errors.append("Adzuna returned an invalid total count.")
        results = result.get("results", [])
        if isinstance(results, list):
            new_postings.extend(
                posting for posting in results if isinstance(posting, dict)
            )
        else:
            errors.append("Adzuna returned a non-list results value.")

    merged_postings = deduplicate_postings(
        list(state.get("postings", [])) + new_postings
    )
    return {
        "postings": merged_postings,
        "total_found_api": state.get("total_found_api", 0)
        + total_found_this_fetch,
        "errors": errors,
    }


def broaden_search_node(state: AgentState) -> dict:
    """Widen the search plan after a low-yield Adzuna fetch."""
    retry_count = state.get("retry_count", 0) + 1
    previous_plan = state.get("search_plan") or {}
    expected_days_old = min(30 + retry_count * 30, 90)
    prompt = (
        "Broaden this Adzuna SearchPlan after it returned fewer than ten postings. "
        "Keep the role relevant, add wider title synonyms, and broaden the location "
        "to a metro/region or use an empty where value for country-wide search if "
        "appropriate. Increase max_days_old for this retry. Keep the correct country "
        "code and return two to four title variants.\n\n"
        f"Retry number: {retry_count}\n"
        f"Minimum requested lookback: {expected_days_old} days\n"
        f"Previous plan:\n{_json(previous_plan)}\n"
        f"Resolved role and location:\n{_json({'role': state.get('role', ''), 'location': state.get('location', '')})}"
    )
    plan = get_llm().with_structured_output(
        SearchPlan,
        method="json_schema",
    ).invoke(prompt)
    plan_data = plan.model_dump()
    plan_data["max_days_old"] = min(
        max(plan_data["max_days_old"], expected_days_old),
        90,
    )
    note = (
        f"Search retry {retry_count} broadened titles and/or geography; "
        f"lookback is now {plan_data['max_days_old']} days. {plan_data['rationale']}"
    )
    return {
        "search_plan": plan_data,
        "retry_count": retry_count,
        "search_notes": list(state.get("search_notes", [])) + [note],
    }


def analyze_market_node(state: AgentState) -> dict:
    """Classify postings in bounded batches and compute market metrics in Python."""
    postings = list(state.get("postings", []))
    errors = list(state.get("errors", []))
    search_notes = list(state.get("search_notes", []))
    relevant_postings: list[dict] = []
    all_skills_per_posting: list[list[str]] = []
    batch_size = 40

    for start in range(0, len(postings), batch_size):
        batch = postings[start : start + batch_size]
        batch_items = [
            {
                "index": index,
                "title": posting.get("title", ""),
                "company": posting.get("company", ""),
                "location": posting.get("location", ""),
                "description": str(posting.get("description", ""))[:600],
                "contract_time": posting.get("contract_time"),
            }
            for index, posting in enumerate(batch)
        ]
        prompt = (
            "For this batch of job postings, identify only postings genuinely "
            "relevant to the requested role and extract canonical, deduplicated "
            "skills from each relevant posting. Return BatchSkillResult. Indices "
            "are zero-based relative to this batch, and skills_per_posting must "
            "align in the same order as relevant_indices. Do not infer skills that "
            "are not supported by the posting.\n\n"
            f"Requested role: {state.get('role', '')}\n"
            f"Requested seniority: {state.get('seniority') or 'not specified'}\n"
            f"Postings batch:\n{_json(batch_items)}"
        )
        try:
            batch_result = get_llm().with_structured_output(
                BatchSkillResult,
                method="json_schema",
            ).invoke(prompt)
        except Exception as error:
            errors.append(
                f"Relevance/skill analysis failed for batch starting at {start} "
                f"({type(error).__name__}); retained that batch without extracted skills."
            )
            relevant_postings.extend(batch)
            all_skills_per_posting.extend([[] for _ in batch])
            search_notes.append(
                "A posting batch could not be classified; its postings were retained "
                "and no skills were inferred for that batch."
            )
            continue

        for result_index, skills in zip(
            batch_result.relevant_indices,
            batch_result.skills_per_posting,
        ):
            if result_index < 0 or result_index >= len(batch):
                errors.append(
                    f"Model returned out-of-range posting index {result_index} "
                    f"for batch starting at {start}."
                )
                continue
            relevant_postings.append(batch[result_index])
            all_skills_per_posting.append(skills)

    if postings and not relevant_postings:
        relevant_postings = postings
        all_skills_per_posting = [[] for _ in postings]
        search_notes.append(
            "Relevance filtering found no postings; all fetched postings were retained "
            "to avoid dropping the available sample."
        )

    if not postings:
        search_notes.append(
            "No postings were fetched; market metrics contain no observed job-market data."
        )

    demand_stats = compute_demand_stats(
        relevant_postings,
        state.get("total_found_api", 0),
    )
    compensation_stats = compute_compensation_stats(
        relevant_postings,
        target_currency=state.get("currency", "USD"),
    )
    top_skills = aggregate_skills(all_skills_per_posting, top_n=15)
    return {
        "postings": relevant_postings,
        "demand_stats": demand_stats,
        "compensation_stats": compensation_stats,
        "top_skills": top_skills,
        "search_notes": search_notes,
        "errors": errors,
    }


def write_brief_node(state: AgentState) -> dict:
    """Generate the structured market brief from computed metrics."""
    postings = state.get("postings", [])
    title_counts = Counter(
        str(posting.get("title", "")).strip()
        for posting in postings
        if str(posting.get("title", "")).strip()
    )
    sample_titles = [
        {"title": title, "count": count}
        for title, count in sorted(
            title_counts.items(),
            key=lambda item: (-item[1], item[0].casefold()),
        )[:10]
    ]
    demand_stats = state.get("demand_stats", {})
    compensation_stats = state.get("compensation_stats", {})
    top_skills = state.get("top_skills", [])
    relevant_count = demand_stats.get("relevant_count", len(postings))
    recency_shares = {
        "posted_last_7_days_pct": round(
            demand_stats.get("posted_last_7_days", 0) / relevant_count * 100,
            1,
        )
        if relevant_count
        else 0.0,
        "posted_last_30_days_pct": round(
            demand_stats.get("posted_last_30_days", 0) / relevant_count * 100,
            1,
        )
        if relevant_count
        else 0.0,
    }
    assumptions = list(state.get("search_notes", []))
    assumptions.extend(compensation_stats.get("notes", []))
    if len(postings) < 10:
        assumptions.append(
            f"Thin sample: only {len(postings)} relevant posting(s) were analyzed; "
            "market conclusions should be treated as low confidence."
        )
    if not compensation_stats.get("disclosed_count"):
        assumptions.append(
            "No usable salary disclosures were available; compensation estimates "
            "should not be inferred from this sample."
        )
    if not top_skills:
        assumptions.append(
            "No market-derived skills were available; any skills recommendation "
            "must be labeled as a role-based baseline rather than observed demand."
        )
    assumptions = list(dict.fromkeys(assumptions))

    context = {
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "demand_stats": demand_stats,
        "recency_shares": recency_shares,
        "compensation_stats": compensation_stats,
        "top_skills": top_skills,
        "clarifying_questions": state.get("clarifying_questions", []),
        "clarifying_answers": state.get("clarifying_answers", "None required"),
        "retry_count": state.get("retry_count", 0),
        "search_notes": state.get("search_notes", []),
        "sample_top_titles": sample_titles,
        "sample_top_employers": demand_stats.get("top_employers", []),
        "postings_analysed": len(postings),
        "assumptions_to_record": assumptions,
    }
    prompt = (
        "Write an executive-ready MarketBrief using only the supplied data. Include "
        "at least one dedicated insight for EACH of these three dimensions: "
        "(1) demand and volume, covering total relevant postings, 7/30-day recency "
        "shares, and top hiring employers; (2) compensation, covering median annual "
        "salary, the p25-p75 middle-50-percent range, and pay disclosure rate; "
        "(3) skills, covering the most-requested normalized skills and their posting "
        "counts. If a dimension has no observations, still include its insight and "
        "state that evidence is unavailable without inventing values. Every number "
        "in insights and recommendations MUST exactly match a supplied computed "
        "metric or sample count below; do not invent or recalculate percentages. "
        "For a multi-skill claim, make the leading skill the claim's evidence basis "
        "and keep each other skill's count explicitly paired with its name. Set "
        "evidence_count to the exact number of supporting postings for that claim. "
        "Confidence must follow exact supporting-posting thresholds: High requires "
        "at least 25 postings with a consistent signal; Medium requires 10-24 "
        "supporting postings; Low requires fewer than 10. Assign confidence using "
        "the insight's own evidence_count, not the overall analyzed sample. For "
        "compensation use disclosed_count as evidence_count; for a skill insight "
        "use the leading skill's posting count. Partial disclosure does not promote "
        "an insight with fewer than 10 supporting postings above Low. Choose "
        "hiring_outlook only "
        "from Favourable, Competitive, or Hard to fill and explain it in one crisp "
        "line. Use only the computed annual salary range for salary_band; if salary "
        "data is absent, say it is unavailable rather than guessing. Choose skills "
        "from top_skills; if fewer than five are available, use role-based baseline "
        "skills only to satisfy the list and state that assumption in run_notes. "
        "Record questions asked, answers, exact postings analyzed, retries, all "
        "currency/period normalization notes, search assumptions, and thin-sample "
        "caveats in run_notes.assumptions.\n\n"
        f"Computed data and run context:\n{_json(context)}"
    )
    brief = get_llm().with_structured_output(
        MarketBrief,
        method="json_schema",
    ).invoke(prompt)
    if not isinstance(brief, MarketBrief):
        brief = MarketBrief.model_validate(brief)
    return {
        "brief_json": brief.model_dump(),
        "brief_markdown": brief.to_markdown(),
    }
