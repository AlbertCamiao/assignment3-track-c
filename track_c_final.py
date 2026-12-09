"""Compare decoding strategies, freeze the experiment, and evaluate held-out data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from track_c import (
    ROOT, TEST_SIZE, TargetModel, can_stop_after_two, evaluate_prompt, load_config, load_split,
    load_visible, read_json, save_json, summarize,
)

ROUNDS = ("r0", "r1", "r2", "r3", "r4")


def evaluator_digest() -> str:
    return hashlib.sha256((ROOT / "track_c.py").read_bytes()).hexdigest()


def selection_key(result: dict) -> tuple:
    metrics = result["metrics"]
    return (
        metrics["accuracy"],
        -metrics["mean_generations"],
        -metrics["mean_input_tokens"] - metrics["mean_output_tokens"],
    )


def completed_run(path: Path, example_ids: list[int]) -> dict:
    run = read_json(path)
    if [row["row_id"] for row in run["records"]] != example_ids:
        raise ValueError(f"Expected a complete dev evaluation at {path}.")
    return run


def replay_adaptive(fixed: dict) -> tuple[dict, list[dict]]:
    records, stoppable = [], []
    for row in fixed["records"]:
        first, second, third = row["samples"]
        if can_stop_after_two(first["text"], second["text"]):
            # A third vote cannot overturn two equal valid votes.
            stoppable.append(row)
            row = {
                **row,
                "samples": [first, second],
                "generations": 2,
                "input_tokens": row["input_tokens"] - third["input_tokens"],
                "output_tokens": row["output_tokens"] - third["output_tokens"],
            }
        records.append(row)
    result = {
        "settings": {**fixed["settings"], "decoding": "adaptive"},
        "elapsed_seconds": None,
        "replayed_from": "fixed3.json",
        "records": records,
        "metrics": summarize(records),
    }
    return result, stoppable


def compare_decoding(args) -> dict:
    dev, demos = load_visible()
    dev_ids = [row["row_id"] for row in dev]
    base = completed_run(args.runs_dir / "dev" / "r3.json", dev_ids)
    config = load_config(base["settings"]["config"])
    target = TargetModel(args.device)
    if base["settings"]["runtime"] != target.runtime():
        raise ValueError("Run R4 under the same environment used for R3.")
    comparison_dir = args.runs_dir / "decoding"
    fixed = evaluate_prompt(
        target, config, dev, demos, args.batch_size, 256,
        comparison_dir / "fixed3.json", decoding="fixed3", seed=args.seed,
    )
    adaptive, stoppable = replay_adaptive(fixed)
    save_json(comparison_dir / "adaptive.json", adaptive)
    strategies = {"greedy": base, "fixed3": fixed, "adaptive": adaptive}
    selected = max(("fixed3", "adaptive"), key=lambda strategy: selection_key(strategies[strategy]))
    save_json(args.runs_dir / "dev" / "r4.json", strategies[selected])
    summary = {
        "seed": args.seed,
        "selected": selected,
        "strategies": {
            strategy: {**run["metrics"], "elapsed_seconds": run["elapsed_seconds"]}
            for strategy, run in strategies.items()
        },
        "fixed3_replay": {
            "early_stop_questions": len(stoppable),
            "early_stop_correct": sum(row["correct"] for row in stoppable),
            "avoidable_output_tokens": sum(row["samples"][2]["output_tokens"] for row in stoppable),
            "avoidable_input_tokens": sum(row["samples"][2]["input_tokens"] for row in stoppable),
        },
    }
    save_json(comparison_dir / "summary.json", summary)
    return summary


def freeze_experiment(directory: Path) -> dict:
    dev, _ = load_visible()
    ids = [row["row_id"] for row in dev]
    runs = {key: completed_run(directory / "dev" / f"{key}.json", ids) for key in ROUNDS}
    reference = runs["r0"]["settings"]
    for key, run in runs.items():
        settings = run["settings"]
        for field in ("example_ids", "demo_pool_ids", "split_seed", "runtime", "revisions"):
            if settings[field] != reference[field]:
                raise ValueError(f"{key} has a different {field}.")
    chosen = max(runs, key=lambda name: selection_key(runs[name]))
    artifact = {}
    for name, run in runs.items():
        settings = run["settings"]
        artifact[name] = {
            "config": settings["config"],
            "decoding": settings.get("decoding", "greedy"),
            "seed": settings.get("seed", reference["split_seed"]),
            "batch_size": settings["batch_size"],
            "max_new_tokens": settings["max_new_tokens"],
            "dev": run["metrics"],
        }
    manifest = {
        "selected": chosen, "runtime": reference["runtime"], "revisions": reference["revisions"],
        "split_seed": reference["split_seed"], "test_size": TEST_SIZE, "artifacts": artifact,
        "evaluator_sha256": evaluator_digest(),
    }
    path = directory / "frozen.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("The immutable final manifest already describes different settings.")
    else:
        save_json(path, manifest)
    return manifest


def test_once(directory: Path, device: str) -> dict:
    manifest_path = directory / "frozen.json"
    manifest = read_json(manifest_path)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    final_dir = directory / "final"
    summary_path = final_dir / "summary.json"
    if summary_path.exists():
        result = read_json(summary_path)
        if result["manifest_sha256"] != digest:
            raise ValueError("The final results belong to another manifest.")
        return result
    if manifest["evaluator_sha256"] != evaluator_digest():
        raise ValueError("The scorer and generation code differ from the frozen evaluation plan.")

    import fcntl

    final_dir.mkdir(parents=True, exist_ok=True)
    with (final_dir / "session.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("A final evaluation is already active.") from error
        if summary_path.exists():
            result = read_json(summary_path)
            if result["manifest_sha256"] != digest:
                raise ValueError("The final results belong to another manifest.")
            return result
        journal = final_dir / "manifest.json"
        if journal.exists() and read_json(journal)["sha256"] != digest:
            raise ValueError("A final evaluation previously started with another manifest.")
        target = TargetModel(device)
        if target.runtime() != manifest["runtime"]:
            raise ValueError("Final evaluation must use the locked dev runtime.")
        save_json(journal, {"sha256": digest, "manifest": manifest})
        return evaluate_frozen(target, manifest, digest, final_dir, summary_path)


def evaluate_frozen(
    target: TargetModel, manifest: dict, digest: str, final_dir: Path, summary_path: Path,
) -> dict:
    test = list(load_split("test", manifest["test_size"]))
    _, demos = load_visible()
    results = {}
    for name, row in manifest["artifacts"].items():
        plan = {field: value for field, value in row.items() if field != "dev"}
        signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
        run_path = final_dir / f"run-{signature}.json"
        trial = evaluate_prompt(
            target, load_config(row["config"]), test, demos,
            row["batch_size"], row["max_new_tokens"], run_path,
            decoding=row["decoding"], seed=row["seed"],
        )
        results[name] = {
            "dev_accuracy": row["dev"]["accuracy"],
            "test_accuracy": trial["metrics"]["accuracy"],
            "gap_pp": round(100 * (row["dev"]["accuracy"] - trial["metrics"]["accuracy"]), 8),
            "records_file": run_path.name,
            "elapsed_seconds": trial["elapsed_seconds"],
        }
    summary = {"manifest_sha256": digest, "selected": manifest["selected"], "rounds": results}
    save_json(summary_path, summary)
    return summary


def plot_results(directory: Path, figure: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    results = read_json(directory / "final" / "summary.json")
    comparison = read_json(directory / "decoding" / "summary.json")["strategies"]
    rounds = results["rounds"]
    positions = list(range(len(rounds)))
    labels = [name.upper() for name in rounds]

    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.5), layout="constrained")
    axes[0].plot(positions, [100 * row["dev_accuracy"] for row in rounds.values()],
                 marker="o", label="Dev", color="#21676C")
    axes[0].plot(positions, [100 * row["test_accuracy"] for row in rounds.values()],
                 marker="s", linestyle="--", label="Held-out test", color="#A55031")
    axes[0].set(xticks=positions, xticklabels=labels, xlabel="RSI round", ylabel="Accuracy (%)")
    axes[0].legend(frameon=False)
    names = {"greedy": "Greedy", "fixed3": "Fixed 3", "adaptive": "Adaptive"}
    offsets = {"greedy": (5, 7), "fixed3": (5, -14), "adaptive": (5, 8)}
    styles = {"greedy": ("o", "#21676C"), "fixed3": ("s", "#A55031"), "adaptive": ("D", "#4F5380")}
    for strategy, stats in comparison.items():
        x, y = stats["mean_output_tokens"], stats["accuracy"] * 100
        marker, color = styles[strategy]
        axes[1].scatter(x, y, color=color, marker=marker)
        axes[1].annotate(names[strategy], (x, y), textcoords="offset points", xytext=offsets[strategy])
    axes[1].set(xlabel="Mean generated tokens per question", ylabel="Dev accuracy (%)")
    axes[1].margins(x=0.19, y=0.25)
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    actions = parser.add_subparsers(dest="action", required=True)
    decode = actions.add_parser("decode", help="Run the R4 dev decoding comparison.")
    decode.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    decode.add_argument("--batch-size", type=int, default=25)
    decode.add_argument("--seed", type=int, default=42)
    actions.add_parser("freeze", help="Commit the final evaluation plan without loading test data.")
    final = actions.add_parser("final", help="Execute the locked test evaluation once.")
    final.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    plot = actions.add_parser("plot", help="Plot the saved final results and dev decoding costs.")
    plot.add_argument("--output", type=Path, default=ROOT / "runs" / "rsi_results.pdf")
    args = parser.parse_args()
    try:
        if args.action == "decode":
            if args.batch_size <= 0:
                parser.error("--batch-size must be positive.")
            result = compare_decoding(args)
        elif args.action == "freeze":
            result = freeze_experiment(args.runs_dir)
        elif args.action == "final":
            result = test_once(args.runs_dir, args.device)
        else:
            plot_results(args.runs_dir, args.output)
            result = {"figure": str(args.output)}
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
