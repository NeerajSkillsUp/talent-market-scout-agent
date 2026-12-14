"""CLI runner and assessment sample generator for the Talent Market Scout Agent."""

import argparse
import json
from pathlib import Path
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import graph

load_dotenv()


def _interrupt_payload(snapshot) -> dict:
    """Return the first LangGraph interrupt payload from a state snapshot."""
    for task in getattr(snapshot, "tasks", ()):
        for paused_interrupt in getattr(task, "interrupts", ()):
            payload = getattr(paused_interrupt, "value", None)
            if isinstance(payload, dict):
                return payload
    return {}


def run_agent_session(
    raw_request: str,
    auto_answer: str | None = None,
    thread_id: str | None = None,
) -> dict:
    """Run one graph session and interactively resume a clarification pause."""
    config = {
        "configurable": {
            "thread_id": thread_id or str(uuid.uuid4()),
        }
    }
    result = graph.invoke({"raw_request": raw_request}, config=config)
    snapshot = graph.get_state(config)
    questions_asked: list[str] = []
    answers_given = "None required"

    if snapshot.next:
        payload = _interrupt_payload(snapshot)
        questions_asked = list(payload.get("questions", []))
        reasoning = payload.get("reasoning", "")
        print("\nThe agent needs clarification:")
        for index, question in enumerate(questions_asked, start=1):
            print(f"  {index}. {question}")
        if reasoning:
            print(f"\nReason: {reasoning}")
        if auto_answer is not None:
            user_answer = auto_answer
            print(f"\nUsing supplied answer: {user_answer}")
        else:
            user_answer = input("\nYour answer: ")
        answers_given = str(user_answer)
        result = graph.invoke(Command(resume=user_answer), config=config)
        snapshot = graph.get_state(config)

    final_state = getattr(snapshot, "values", None)
    if not isinstance(final_state, dict):
        final_state = result if isinstance(result, dict) else {}
    if not questions_asked:
        questions_asked = list(final_state.get("clarifying_questions", []))
    if answers_given == "None required":
        answers_given = str(
            final_state.get("clarifying_answers", "None required")
        )

    return {
        "questions_asked": questions_asked,
        "answers_given": answers_given,
        "brief_json": final_state.get("brief_json"),
        "brief_markdown": final_state.get("brief_markdown"),
        "errors": list(final_state.get("errors", [])),
    }


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _save_sample(
    output_dir: Path,
    result: dict,
    clarification: bool = False,
) -> None:
    brief_json = result.get("brief_json")
    brief_markdown = result.get("brief_markdown")
    if not isinstance(brief_json, dict) or not isinstance(brief_markdown, str):
        raise RuntimeError(
            f"The run did not produce a complete market brief for {output_dir}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_json(output_dir / "brief.json", brief_json)
    (output_dir / "brief.md").write_text(brief_markdown + "\n", encoding="utf-8")
    if clarification:
        questions = result.get("questions_asked", [])
        question_lines = "\n".join(f"- {question}" for question in questions) or "- None"
        clarification_text = (
            f"Questions asked:\n{question_lines}\n\n"
            f"Answer given:\n{result.get('answers_given', 'None required')}\n"
        )
        (output_dir / "clarification.txt").write_text(
            clarification_text,
            encoding="utf-8",
        )


def generate_samples() -> None:
    """Run and save the required clear and ambiguous assessment examples."""
    samples_dir = Path(__file__).resolve().parent / "samples"

    print('Running clear sample: "Data Analyst, Bangalore"...')
    clear_result = run_agent_session("Data Analyst, Bangalore")
    _save_sample(samples_dir / "clear_run", clear_result)
    print(f"Saved clear sample files to {samples_dir / 'clear_run'}")
    if clear_result["errors"]:
        print("Clear sample warnings:")
        for error in clear_result["errors"]:
            print(f"  - {error}")

    print('\nRunning ambiguous sample: "Engineer, Texas"...')
    ambiguous_result = run_agent_session(
        "Engineer, Texas",
        auto_answer="Senior Backend Software Engineer, Austin or Dallas, full-time in USD",
    )
    _save_sample(
        samples_dir / "ambiguous_run",
        ambiguous_result,
        clarification=True,
    )
    print(f"Saved ambiguous sample files to {samples_dir / 'ambiguous_run'}")
    if ambiguous_result["errors"]:
        print("Ambiguous sample warnings:")
        for error in ambiguous_result["errors"]:
            print(f"  - {error}")
    print("Sample generation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Talent Market Scout Agent or generate assessment samples."
    )
    parser.add_argument(
        "--request",
        help="Hiring request to run interactively in the terminal.",
    )
    parser.add_argument(
        "--generate-samples",
        action="store_true",
        help="Run and save the clear and ambiguous assessment examples.",
    )
    args = parser.parse_args()

    if not args.request and not args.generate_samples:
        parser.print_help()
        return

    if args.request:
        print(f"Running market scout for: {args.request}")
        result = run_agent_session(args.request)
        if result["brief_markdown"]:
            print("\n" + result["brief_markdown"])
        if result["errors"]:
            print("\nRun warnings:")
            for error in result["errors"]:
                print(f"  - {error}")

    if args.generate_samples:
        generate_samples()


if __name__ == "__main__":
    main()
