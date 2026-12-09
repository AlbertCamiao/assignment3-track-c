"""Run the tutorial prompt search (R2) or current-error feedback search (R3)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from openai import APIError, OpenAI

from track_c import (
    ROOT, PromptConfig, TargetModel, evaluate_prompt, load_config, load_visible, read_json, save_json,
)

PROVIDERS = {
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "GROQ_API_KEY"),
}


def config_record(config: PromptConfig) -> dict:
    return {"instruction": config.instruction, "demo_ids": list(config.demo_ids)}


def optimizer_key(provider: str) -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.getenv(PROVIDERS[provider][2]) or os.getenv("IMPROVER_API_KEY")
    if not key:
        try:
            from google.colab.userdata import get, NotebookAccessError, SecretNotFoundError
        except ImportError:
            pass
        else:
            try:
                key = get("IMPROVER_API_KEY")
            except (NotebookAccessError, SecretNotFoundError):
                pass
    if not key:
        raise ValueError(f"Configure {PROVIDERS[provider][2]} or IMPROVER_API_KEY for agent search.")
    return key


def failure_feedback(records: list[dict], include_output: bool) -> list[dict]:
    failures = [record for record in records if not record["correct"]]
    if include_output:
        groups = {}
        for record in failures:
            if record["finish_reason"] == "length":
                category = "reached generation limit"
            elif not record["strict_format"]:
                category = "wrong answer without a valid final marker"
            else:
                category = "wrong answer with a valid final marker"
            groups.setdefault(category, record)
        selected = list(groups.values())
        selected_ids = {record["row_id"] for record in selected}
        selected.extend(record for record in failures if record["row_id"] not in selected_ids)
    else:
        selected = failures
    notes = []
    for record in selected[:4 if include_output else 3]:
        entry = {
            "question": record["question"] if include_output else record["question"][:200],
            "prediction": record["prediction"],
            "gold": record["gold"],
        }
        if include_output:
            entry.update(output=record["response"][-640:], finish_reason=record["finish_reason"])
        notes.append(entry)
    return notes


def make_prompt(
    round_name: str, config: PromptConfig, history: list[dict], feedback: list[dict],
    demos: list[dict], component: str,
) -> str:
    context = {
        "current_configuration": config_record(config),
        "recent_proposals": [
            {"config": trial["config"], "dev_subset_accuracy": trial["score"]}
            for trial in history if "score" in trial
        ][-5:],
        "failed_dev_examples": feedback,
    }
    constraints = (
        "You optimize prompts for a small frozen model solving GSM8K. "
        "It must finish with a new line in the format #### <number>. "
        "Return one JSON object with an instruction string and a demo_ids array of zero to three "
        "distinct indices from 0 through 19. The instruction must be at most 400 characters. "
        "Describe general strategies without including any dev question or its answer. "
    )
    if round_name == "r3":
        context["demo_pool"] = [
            {"id": i, "question": example["question"][:165]} for i, example in enumerate(demos)
        ]
        constraints += (
            f"Change only the {component} field. Keep the other field exactly as given. "
            "Also include a short rationale grounded in the observable errors. "
        )
    return constraints + "\n\n" + json.dumps(context, ensure_ascii=False)


def get_candidate(raw: str, parent: PromptConfig, round_name: str, component: str) -> PromptConfig:
    response = json.loads(raw)
    if round_name == "r2":
        # Preserve the tutorial's ordering, filtering, and truncation of proposed values.
        demo_ids = sorted({int(i) for i in response.get("demo_ids", []) if 0 <= int(i) < 20})[:3]
        response = {"instruction": str(response.get("instruction", ""))[:400], "demo_ids": demo_ids}
    candidate = load_config(response)
    if len(candidate.instruction) > 400:
        raise ValueError("Proposed instruction exceeds the length cap.")
    if round_name == "r3":
        changed = [field for field in ("instruction", "demo_ids")
                   if getattr(candidate, field) != getattr(parent, field)]
        if changed != [component]:
            raise ValueError(f"Proposal must change only {component}.")
    return candidate


def completed_baseline(path: Path, examples: list[dict], target: TargetModel) -> dict:
    record = read_json(path)
    if [item["row_id"] for item in record["records"]] != [item["row_id"] for item in examples]:
        raise ValueError(f"{path} does not contain the full dev split.")
    if record["settings"]["runtime"] != target.runtime():
        raise ValueError(f"Run the search with the same runtime as {path}.")
    return record


def evaluate_search(args) -> dict:
    device = args.device
    target = TargetModel(device)
    examples, demos = load_visible()
    dev_dir = args.runs_dir / "dev"
    trial_dir = args.runs_dir / "search" / args.round
    baselines = {
        name: completed_baseline(dev_dir / f"{name}.json", examples, target)
        for name in (["r0", "r1"] if args.round == "r2" else ["r0", "r1", "r2"])
    }
    parent_name = max(baselines, key=lambda name: baselines[name]["metrics"]["accuracy"])
    base = load_config(baselines[parent_name]["settings"]["config"])
    current = base
    screening_size = 20 if args.round == "r2" else 40
    screening = examples[:screening_size]
    screening_batch = 20 if args.round == "r2" else args.batch_size
    screening_tokens = 200 if args.round == "r2" else 256
    settings = {
        "provider": args.provider, "model": args.model, "budget": args.budget,
        "parent": parent_name, "parent_config": config_record(base),
        "runtime": target.runtime(), "screening_ids": [item["row_id"] for item in screening],
    }
    settings_path = trial_dir / "search.json"
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError(f"Search settings differ from the record at {settings_path}.")
    save_json(settings_path, settings)

    if args.round == "r2":
        proxy_best = -1.0
        records = baselines[parent_name]["records"]
    else:
        parent_proxy = evaluate_prompt(
            target, base, screening, demos, screening_batch, screening_tokens, trial_dir / "parent.json"
        )
        proxy_best = parent_proxy["metrics"]["accuracy"]
        records = parent_proxy["records"]

    history = []
    client = None
    for index in range(args.budget):
        component = ("instruction", "demo_ids")[index % 2]
        proposal_path = trial_dir / f"proposal-{index + 1:02}.json"
        search_feedback = records
        if args.round == "r2":
            # This deliberately reproduces the reference R2 feedback behavior.
            source_round = "r1" if proxy_best < 0 and parent_name == "r1" else "r0"
            search_feedback = baselines[source_round]["records"]
        feedback = failure_feedback(search_feedback, include_output=args.round == "r3")
        if proposal_path.exists():
            trial = read_json(proposal_path)
        else:
            if client is None:
                client = OpenAI(
                    api_key=optimizer_key(args.provider), base_url=PROVIDERS[args.provider][0],
                    max_retries=0, timeout=45,
                )
            trial = {"parent": config_record(current), "feedback": feedback}
            api_options = (
                {"max_tokens": 650, "extra_body": {"thinking": {"type": "disabled"}}}
                if args.provider == "deepseek" else {"max_completion_tokens": 650}
            )
            try:
                completion = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": make_prompt(
                        args.round, current, history, feedback, demos, component
                    )}],
                    temperature=1.0,
                    response_format={"type": "json_object"},
                    **api_options,
                )
                trial["usage"] = completion.usage.model_dump() if completion.usage else None
                trial["raw"] = completion.choices[0].message.content or ""
                trial["config"] = config_record(get_candidate(trial["raw"], current, args.round, component))
            except (APIError, ValueError, KeyError, TypeError) as error:
                trial["error"] = type(error).__name__
                if isinstance(error, APIError):
                    trial["status"] = getattr(error, "status_code", None)
            save_json(proposal_path, trial)
        if "config" not in trial:
            print(f"{proposal_path.stem}: {trial['error']} {trial.get('status') or ''}", flush=True)
            history.append(trial)
            continue
        candidate = load_config(trial["config"])
        result = evaluate_prompt(
            target, candidate, screening, demos, screening_batch, screening_tokens,
            trial_dir / f"screen-{index + 1:02}.json",
        )
        trial["score"] = result["metrics"]["accuracy"]
        trial["screen_elapsed_seconds"] = result["elapsed_seconds"]
        trial["index"] = index + 1
        history.append(trial)
        if trial["score"] > proxy_best:
            current, proxy_best, records = candidate, trial["score"], result["records"]
        print(f"{proposal_path.stem}: proxy accuracy {trial['score']:.1%}", flush=True)

    ranked = sorted(
        (trial for trial in history if "score" in trial),
        key=lambda trial: -trial["score"],
    )
    if not ranked:
        raise ValueError("No agent proposal was evaluated. Inspect the proposal logs before resuming.")
    if args.round == "r2":
        winner = current
        result = evaluate_prompt(
            target, winner, examples, demos, args.batch_size, 256, dev_dir / "r2.json"
        )
    else:
        finalists = [(base, baselines[parent_name])]
        for trial in ranked[:2]:
            candidate = load_config(trial["config"])
            result = evaluate_prompt(
                target, candidate, examples, demos, args.batch_size, 256,
                trial_dir / f"full-{trial['index']:02}.json",
            )
            trial["full_dev_score"] = result["metrics"]["accuracy"]
            finalists.append((candidate, result))
        winner, result = max(finalists, key=lambda choice: choice[1]["metrics"]["accuracy"])
        save_json(dev_dir / "r3.json", result)
    save_json(trial_dir / "summary.json", {
        "settings": settings, "parent": config_record(base), "selected": config_record(winner),
        "accuracy": result["metrics"]["accuracy"], "attempts": history,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=["r2", "r3"], required=True)
    parser.add_argument("--provider", choices=list(PROVIDERS), default="deepseek")
    parser.add_argument("--model")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    args.model = args.model or PROVIDERS[args.provider][1]
    cap = 8 if args.round == "r2" else 6
    args.budget = cap if args.budget is None else args.budget
    if not 1 <= args.budget <= cap or args.batch_size < 1:
        parser.error(f"--budget must be 1–{cap} and --batch-size must be positive.")
    try:
        result = evaluate_search(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
