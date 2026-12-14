"""Single-page Streamlit interface for the Talent Market Scout Agent."""

import json
import uuid

from dotenv import load_dotenv
import streamlit as st
from langgraph.types import Command

from src.graph import graph

load_dotenv()


def _initialize_session() -> None:
    defaults = {
        "thread_id": None,
        "status": "idle",
        "interrupt_payload": None,
        "result_state": None,
        "run_error": None,
        "request_input": "",
        "seniority_input": "",
        "work_mode_input": "",
        "currency_input": "USD",
        "clarification_answer": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_session() -> None:
    st.session_state["thread_id"] = None
    st.session_state["status"] = "idle"
    st.session_state["interrupt_payload"] = None
    st.session_state["result_state"] = None
    st.session_state["run_error"] = None
    st.session_state["request_input"] = ""
    st.session_state["seniority_input"] = ""
    st.session_state["work_mode_input"] = ""
    st.session_state["currency_input"] = "USD"
    st.session_state["clarification_answer"] = ""


def _set_request_example(request: str) -> None:
    st.session_state["request_input"] = request


def _get_interrupt_payload(snapshot) -> dict:
    for task in getattr(snapshot, "tasks", ()):
        for paused_interrupt in getattr(task, "interrupts", ()):
            payload = getattr(paused_interrupt, "value", None)
            if isinstance(payload, dict):
                return payload
    values = getattr(snapshot, "values", {})
    return {
        "questions": values.get("clarifying_questions", []),
        "reasoning": values.get("clarification_reasoning", ""),
    }


def _snapshot_state(snapshot, result) -> dict:
    values = getattr(snapshot, "values", None)
    if isinstance(values, dict):
        return values
    return result if isinstance(result, dict) else {}


def _thread_config() -> dict:
    return {
        "configurable": {
            "thread_id": st.session_state["thread_id"],
        }
    }


def _start_search(
    request: str,
    seniority: str,
    work_mode: str,
    currency: str,
) -> None:
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["status"] = "idle"
    st.session_state["interrupt_payload"] = None
    st.session_state["result_state"] = None
    st.session_state["run_error"] = None
    st.session_state["clarification_answer"] = ""
    graph_input = {
        "raw_request": request,
        "seniority": seniority.strip() or None,
        "work_mode": work_mode.strip() or None,
        "currency": currency.strip().upper() or "USD",
    }

    try:
        with st.spinner("Analyzing the request and searching the job market..."):
            result = graph.invoke(graph_input, config=_thread_config())
        snapshot = graph.get_state(_thread_config())
    except Exception as error:
        st.session_state["run_error"] = (
            f"The market scout could not start: {type(error).__name__}: {error}"
        )
        return

    if snapshot.next:
        st.session_state["status"] = "paused"
        st.session_state["interrupt_payload"] = _get_interrupt_payload(snapshot)
    else:
        st.session_state["status"] = "complete"
        st.session_state["result_state"] = _snapshot_state(snapshot, result)


def _resume_search(user_answers: str) -> None:
    try:
        with st.spinner("Resuming the market scout..."):
            result = graph.invoke(
                Command(resume=user_answers),
                config=_thread_config(),
            )
        snapshot = graph.get_state(_thread_config())
    except Exception as error:
        st.session_state["run_error"] = (
            f"The paused market scout could not resume: "
            f"{type(error).__name__}: {error}"
        )
        return

    if snapshot.next:
        st.session_state["status"] = "paused"
        st.session_state["interrupt_payload"] = _get_interrupt_payload(snapshot)
    else:
        st.session_state["status"] = "complete"
        st.session_state["result_state"] = _snapshot_state(snapshot, result)
        st.session_state["interrupt_payload"] = None


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Agent Pipeline")
        st.markdown(
            "1. Intake\n"
            "2. Clarify Pause\n"
            "3. Search Plan & Adzuna Fetch\n"
            "4. Retry Loop\n"
            "5. Batched Analysis\n"
            "6. Market Brief"
        )
        st.button(
            "New Search / Reset",
            use_container_width=True,
            on_click=_reset_session,
        )
        with st.expander("Workflow Mermaid diagram"):
            st.code(graph.get_graph().draw_mermaid(), language="mermaid")


def _render_input_form() -> None:
    st.subheader("Describe the role you are hiring for")
    example_col_1, example_col_2 = st.columns(2)
    with example_col_1:
        st.button(
            "Example: Data Analyst, Bangalore",
            on_click=_set_request_example,
            args=("Data Analyst, Bangalore",),
            use_container_width=True,
        )
    with example_col_2:
        st.button(
            "Example: Engineer, Texas",
            on_click=_set_request_example,
            args=("Engineer, Texas",),
            use_container_width=True,
        )

    with st.form("market_scout_form"):
        request = st.text_input(
            "Hiring request",
            placeholder="e.g., Senior Data Analyst, Bangalore",
            key="request_input",
        )
        seniority_col, work_mode_col, currency_col = st.columns(3)
        with seniority_col:
            seniority = st.text_input(
                "Seniority (optional)",
                placeholder="e.g., Senior",
                key="seniority_input",
            )
        with work_mode_col:
            work_mode = st.text_input(
                "Work mode (optional)",
                placeholder="e.g., Hybrid",
                key="work_mode_input",
            )
        with currency_col:
            currency = st.text_input(
                "Currency (optional)",
                key="currency_input",
            )
        submitted = st.form_submit_button(
            "Run Market Scout",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not request.strip():
            st.warning("Enter a hiring request to start a search.")
        else:
            _start_search(request.strip(), seniority, work_mode, currency)


def _render_clarification_form() -> None:
    payload = st.session_state.get("interrupt_payload") or {}
    questions = payload.get("questions", [])
    st.info("The agent needs a little more detail before searching.")
    if payload.get("reasoning"):
        st.caption(payload["reasoning"])
    for index, question in enumerate(questions, start=1):
        st.markdown(f"**{index}. {question}**")

    with st.form("clarification_form"):
        user_answers = st.text_input(
            "Your answers",
            placeholder="Answer the questions above",
            key="clarification_answer",
        )
        submitted = st.form_submit_button(
            "Submit Answers & Resume",
            type="primary",
        )
    if submitted:
        if not user_answers.strip():
            st.warning("Please provide an answer before resuming.")
        else:
            _resume_search(user_answers.strip())


def _format_salary(value, currency: str) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{currency} {float(value):,.0f} / year"
    except (TypeError, ValueError):
        return "N/A"


def _render_brief() -> None:
    result_state = st.session_state.get("result_state") or {}
    brief_json = result_state.get("brief_json")
    brief_markdown = result_state.get("brief_markdown")
    if not isinstance(brief_json, dict) or not isinstance(brief_markdown, str):
        st.warning("The graph completed without producing a market brief.")
        return

    run_notes = brief_json.get("run_notes", {})
    compensation = result_state.get("compensation_stats", {})
    currency = compensation.get("currency", "USD")
    postings_analysed = run_notes.get(
        "postings_analysed",
        len(result_state.get("postings", [])),
    )
    median_salary = _format_salary(compensation.get("median_salary"), currency)
    disclosure_rate = compensation.get("disclosure_rate_pct")
    disclosure_text = (
        f"{disclosure_rate:.1f}%"
        if isinstance(disclosure_rate, (int, float))
        else "N/A"
    )
    outlook = brief_json.get("hiring_outlook", "N/A")

    st.subheader("Market Snapshot")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Postings Analysed", postings_analysed)
    metric_columns[1].metric("Median Annual Salary", median_salary)
    metric_columns[2].metric("Salary Disclosure %", disclosure_text)
    metric_columns[3].metric("Hiring Outlook", outlook)

    st.markdown(brief_markdown)
    with st.expander("Structured JSON"):
        st.json(brief_json)
    download_col_1, download_col_2 = st.columns(2)
    with download_col_1:
        st.download_button(
            "Download JSON",
            data=json.dumps(brief_json, ensure_ascii=False, indent=2),
            file_name="talent_market_brief.json",
            mime="application/json",
            use_container_width=True,
        )
    with download_col_2:
        st.download_button(
            "Download Markdown",
            data=brief_markdown,
            file_name="talent_market_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )

    errors = result_state.get("errors", [])
    if errors:
        with st.expander("Run warnings"):
            for error in errors:
                st.warning(error)


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout Agent",
        layout="wide",
    )
    _initialize_session()
    _render_sidebar()
    st.title("Talent Market Scout Agent")
    st.caption(
        "Explore job-market demand, compensation, and skills for your next hire."
    )
    _render_input_form()

    if st.session_state.get("run_error"):
        st.error(st.session_state["run_error"])
    if st.session_state["status"] == "paused":
        _render_clarification_form()
    elif st.session_state["status"] == "complete":
        _render_brief()


if __name__ == "__main__":
    main()
