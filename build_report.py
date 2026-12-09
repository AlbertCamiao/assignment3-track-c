"""Rebuild report tables, case summaries, and figure from saved evaluations."""

from __future__ import annotations

import random
from pathlib import Path

from track_c import ROOT, read_json, strict_answer
from track_c_final import ROUNDS, plot_results

TEX_SPECIAL = {
    "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_", "{": r"\{",
    "}": r"\}", "\\": r"\textbackslash{}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "×": r"\ensuremath{\times}", "÷": r"\ensuremath{\div}",
    "–": "--", "−": "-", "’": "'", "“": '"', "”": '"',
}


def tex(text: str) -> str:
    return "".join(TEX_SPECIAL.get(char, char) for char in text)


def percent(fraction: float) -> str:
    return rf"{100 * fraction:.0f}\%"


def number(value) -> str:
    return "unparsed" if value is None else f"{value:g}"


def paired_interval(before: list[dict], after: list[dict]) -> tuple[float, float]:
    assert [item["row_id"] for item in before] == [item["row_id"] for item in after]
    changes = [int(y["correct"]) - int(x["correct"]) for x, y in zip(before, after, strict=True)]
    rng = random.Random(314159)
    draws = sorted(sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(10000))
    return 100 * draws[250], 100 * draws[9750]


def case_text(label: str, description: str, prior: dict, after: dict) -> str:
    tail = " ".join(prior["response"].split())[-135:].strip()
    return (
        rf"\textbf{{{label}.}} {tex(description)} "
        rf"Dev source row {prior['row_id']}. \emph{{Question.}} {tex(prior['question'])} "
        rf"\emph{{Prior output excerpt.}} \emph{{\ldots {tex(tail)}}}. "
        f"The scored prediction changed from {number(prior['prediction'])} "
        f"to {number(after['prediction'])}. The gold answer is {number(prior['gold'])}."
        "\n\n\\medskip\n"
    )


def get_search_case(search: dict, original: dict, improved: dict, label: str) -> str:
    feedback = next(trial["feedback"][0] for trial in search["attempts"] if trial["feedback"])
    prior = next(row for row in original["records"] if row["question"].startswith(feedback["question"]))
    after = next(row for row in improved["records"] if row["row_id"] == prior["row_id"])
    return case_text(label, "This problem appeared in the first proposal's error feedback.", prior, after)


def table(header: str, alignment: str, rows: list[str]) -> str:
    return (
        rf"\begin{{tabular}}{{{alignment}}}" "\n\\toprule\n"
        + header + "\\\\\n\\midrule\n" + "\\\\\n".join(rows)
        + "\\\\\n\\bottomrule\n\\end{tabular}"
    )


def write_report(directory: Path, destination: Path) -> None:
    result = read_json(directory / "final" / "summary.json")
    comparison = read_json(directory / "decoding" / "summary.json")
    search = {
        name: read_json(directory / "search" / name / "summary.json") for name in ("r2", "r3")
    }
    dev = {name: read_json(directory / "dev" / f"{name}.json") for name in ROUNDS}
    selected = result["selected"]
    stats = result["rounds"]
    final = stats[selected]
    before = read_json(directory / "final" / stats["r0"]["records_file"])["records"]
    after = read_json(directory / "final" / final["records_file"])["records"]
    low, high = paired_interval(before, after)
    delta = (final["test_accuracy"] - stats["r0"]["test_accuracy"]) * 100
    baseline_gap = stats["r0"]["gap_pp"]
    r2_test_change = (stats["r2"]["test_accuracy"] - stats["r1"]["test_accuracy"]) * 100
    r3_test_change = (stats["r3"]["test_accuracy"] - stats["r2"]["test_accuracy"]) * 100
    r4_test_change = (stats["r4"]["test_accuracy"] - stats["r3"]["test_accuracy"]) * 100
    lines = {}
    lines["AbstractResults"] = (
        f"Dev accuracy began at {percent(stats['r0']['dev_accuracy'])} in R0. "
        f"The selected configuration, {selected.upper()}, reached {percent(final['dev_accuracy'])} "
        f"on dev and {percent(final['test_accuracy'])} on the single held-out evaluation, "
        f"a gap of {final['gap_pp']:+.0f} percentage points. "
        f"R4 voting scored {percent(stats['r4']['dev_accuracy'])} on dev."
    )
    final_label = rf"\textbf{{{selected.upper()} (Final)}}$^*$"
    lines["RoundTable"] = table("Artifact & Dev (iterated on) & Test (one-shot) & Gap (pp)", "lrrr", [
        f"{final_label if name == selected else name.upper()} & "
        f"{percent(stats[name]['dev_accuracy'])} & {percent(stats[name]['test_accuracy'])} & "
        f"{stats[name]['gap_pp']:+.0f}"
        for name in ROUNDS
    ])
    for name, suffix in zip(ROUNDS, ("Zero", "One", "Two", "Three", "Four"), strict=True):
        lines[f"DevScore{suffix}"] = percent(stats[name]["dev_accuracy"])
    format_rates = ", ".join(percent(dev[name]["metrics"]["strict_format_rate"]) for name in ROUNDS)
    lines["FormatCompliance"] = (
        f"Strict final-line format rates on dev for R0--R4 were {format_rates}, respectively."
    )
    lines["Generalization"] = (
        f"$^*$ marks the configuration selected on dev before final evaluation. "
        f"I selected by dev accuracy, then generation count, then total tokens. "
        f"The held-out change against R0 was {delta:+.0f} pp "
        f"(paired bootstrap 95\\% interval {low:+.0f} to {high:+.0f} pp, 10,000 resamples). "
        f"The gap is dev minus test, from {baseline_gap:+.0f} pp at R0 to "
        f"{final['gap_pp']:+.0f} pp for the selected round. "
        "The interval measures uncertainty across the fixed test questions. "
        f"Against the previous round, the held-out changes were {r2_test_change:+.0f} pp "
        f"for R2, {r3_test_change:+.0f} pp for R3, and {r4_test_change:+.0f} pp for R4."
    )
    r2_proxy = max(trial["score"] for trial in search["r2"]["attempts"] if "score" in trial)
    r3_proxy = max(trial["score"] for trial in search["r3"]["attempts"] if "score" in trial)
    r3_parent = search["r3"]["settings"]["parent"]
    pairs = list(zip(dev["r0"]["records"], dev["r2"]["records"], strict=True))
    gains = sum(not first["correct"] and second["correct"] for first, second in pairs)
    losses = sum(first["correct"] and not second["correct"] for first, second in pairs)
    usage = [trial["usage"] for experiment in search.values() for trial in experiment["attempts"]
             if trial.get("usage")]
    requested = sum(experiment["settings"]["budget"] for experiment in search.values())
    input_tokens = sum(row["prompt_tokens"] for row in usage)
    output_tokens = sum(row["completion_tokens"] for row in usage)
    valid_r3 = sum("score" in trial for trial in search["r3"]["attempts"])
    lines["SearchAnalysis"] = (
        f"\\textbf{{Search.}} The best R2 proxy scored {percent(r2_proxy)} on 20 questions "
        f"and the chosen prompt scored {percent(stats['r2']['dev_accuracy'])} on all 100 dev "
        f"questions. Relative to R0, R2 corrected {gains} questions and introduced {losses} errors. "
        f"R3 started from {r3_parent.upper()} "
        f"({percent(stats[r3_parent]['dev_accuracy'])} on full dev). "
        f"{valid_r3} of {search['r3']['settings']['budget']} R3 proposals met the schema and edit rules. "
        "Its best proxy scored "
        f"{100*r3_proxy:.1f}\\% on 40 questions, and its selected result reached "
        f"{percent(stats['r3']['dev_accuracy'])} on full dev. "
        f"The optimizer returned {len(usage)} responses across {requested} planned calls "
        f"({input_tokens:,} input and {output_tokens:,} output tokens, excluding setup probes). "
        "R3 changed the feedback source, allowed edits, and screening size together. "
        "Its score measures the combined procedure."
    )
    rows = []
    for label, method in [("Greedy", "greedy"), ("Fixed 3", "fixed3"), ("Adaptive", "adaptive")]:
        row = comparison["strategies"][method]
        rows.append(
            f"{label} & {percent(row['accuracy'])} & {row['mean_generations']:.2f} & "
            f"{row['mean_input_tokens']:.0f} & {row['mean_output_tokens']:.0f} & "
            f"{'--' if row['elapsed_seconds'] is None else round(row['elapsed_seconds'])}"
        )
    lines["CostTable"] = table("Decode & Accuracy & Paths/item & Input/item & Output/item & Seconds",
                              "lrrrrr", rows)
    replay = comparison["fixed3_replay"]
    stops = replay["early_stop_questions"]
    correct = replay["early_stop_correct"]
    savings = replay["avoidable_output_tokens"]
    fixed_output = 100 * comparison["strategies"]["fixed3"]["mean_output_tokens"]
    fixed = read_json(directory / "decoding" / "fixed3.json")["records"]
    test_decoding = read_json(directory / "final" / stats["r4"]["records_file"])["metrics"]
    valid_path = sum(
        any(strict_answer(sample["text"]) == row["gold"] for sample in row["samples"])
        for row in fixed if row["gold"] is not None
    )
    voting_pairs = list(zip(dev["r3"]["records"], fixed, strict=True))
    vote_gains = sum(not first["correct"] and second["correct"] for first, second in voting_pairs)
    vote_losses = sum(first["correct"] and not second["correct"] for first, second in voting_pairs)
    lines["DecodingAnalysis"] = (
        f"On the shared fixed-three trace, {stops} of 100 questions could skip the third "
        f"path without changing the winner. Replay saves {savings:,} generated tokens "
        f"({100*savings/fixed_output:.1f}\\% of the fixed-three trace). "
        f"Of those {stops} early agreements, {correct} were correct. "
        f"At least one sample gave a valid correct vote on {valid_path} questions. "
        f"Against greedy decoding, fixed-three voting corrected {vote_gains} questions "
        f"and introduced {vote_losses} errors. "
        "The adaptive dev row replays the same sampled paths to isolate the stopping decision. "
        "Its token counts come from the replay and it has no separate measured dev wall time. "
        f"The held-out R4 run used {test_decoding['mean_generations']:.2f} paths per question "
        f"and took {stats['r4']['elapsed_seconds']:.0f} seconds. "
        f"Greedy R3 took {stats['r3']['elapsed_seconds']:.0f} seconds on the same questions."
    )
    timed_runs = [directory / "dev" / f"{name}.json" for name in ("r0", "r1", "r2")]
    timed_runs.extend((directory / "search").glob("r*/screen-*.json"))
    timed_runs.extend((directory / "search" / "r3").glob("full-*.json"))
    timed_runs.append(directory / "search" / "r3" / "parent.json")
    timed_runs.append(directory / "decoding" / "fixed3.json")
    timed_runs.extend((directory / "final").glob("run-*.json"))
    total_seconds = sum(read_json(path)["elapsed_seconds"] for path in timed_runs)
    lines["RuntimeResults"] = (
        f"The saved evaluation batches took {total_seconds/60:.1f} minutes in total. "
        "The total excludes API latency, model loading, and smoke checks."
    )
    text = "\n\n".join(rf"\newcommand{{\{key}}}{{{paragraph}}}" for key, paragraph in lines.items())
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.tex").write_text(text + "\n", encoding="utf-8")

    first = next(row for row in dev["r0"]["records"] if row["row_id"] == 2437)
    follow = next(row for row in dev["r1"]["records"] if row["row_id"] == 2437)
    cases = case_text("R1", "The initial output hit the length limit during the final division.", first, follow)
    r2_parent = search["r2"]["settings"]["parent"]
    cases += get_search_case(search["r2"], dev[r2_parent], dev["r2"], "R2")
    r3_proxy_data = read_json(directory / "search" / "r3" / "parent.json")
    cases += get_search_case(search["r3"], r3_proxy_data, dev["r3"], "R3")
    choices = [(a, b) for a, b in voting_pairs if not a["correct"] and b["correct"]]
    prior, improved = choices[0] if choices else (dev["r3"]["records"][0], fixed[0])
    votes = [number(strict_answer(sample["text"])) for sample in improved["samples"]]
    cases += case_text("R4", f"Fixed-three votes in sample order were {', '.join(votes)}.", prior, improved)
    (destination / "cases.tex").write_text(cases, encoding="utf-8")
    plot_results(directory, destination / "assets" / "rsi-results.pdf")


if __name__ == "__main__":
    write_report(ROOT / "runs", ROOT / "output" / "latex")
