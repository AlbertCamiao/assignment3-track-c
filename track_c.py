"""Run the Assignment 3 Track C inference and evaluation pipeline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import re
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DEV_SIZE = 100
DEMO_POOL_SIZE = 20
TEST_SIZE = 100
SPLIT_SEED = 42
SAMPLE_TOP_K = 20
SAMPLE_TOP_P = 0.95
DATA_PATH = ASSETS / "datasets" / "gsm8k" / "main"
MODEL_PATH = ASSETS / "models" / "Qwen2.5-0.5B-Instruct"

MARKED_ANSWER = re.compile(r"####\s*([\d,.\-]+)")
LAST_NUMBER = re.compile(r"-?\d*\.?\d+")
STRICT_ANSWER = re.compile(r"####[ \t]+([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")


@dataclass(frozen=True)
class PromptConfig:
    instruction: str
    demo_ids: tuple[int, ...] = ()


R0 = PromptConfig(
    "Solve the following math problem. Reason step by step, "
    "then give the final numeric answer on a new line in the format '#### <answer>'."
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_config(config: dict) -> PromptConfig:
    instruction = config["instruction"]
    indices = tuple(config.get("demo_ids", []))
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The prompt instruction must be nonempty.")
    if len(indices) > 3 or len(set(indices)) != len(indices):
        raise ValueError("Use at most three distinct demonstration indices.")
    if any(type(i) is not int or not 0 <= i < DEMO_POOL_SIZE for i in indices):
        raise ValueError("Demonstration indices must refer to the fixed demo pool.")
    return PromptConfig(instruction, indices)


def load_split(split: str, length: int):
    from datasets import Dataset

    data = Dataset.from_parquet(str(DATA_PATH / f"{split}-00000-of-00001.parquet"))
    data = data.add_column("row_id", list(range(len(data))))
    return data.shuffle(seed=SPLIT_SEED).select(range(length))


def load_visible():
    train = load_split("train", DEV_SIZE + DEMO_POOL_SIZE)
    dev = list(train.select(range(DEV_SIZE)))
    demos = list(train.select(range(DEV_SIZE, DEV_SIZE + DEMO_POOL_SIZE)))
    return dev, demos


def normalize(number: str) -> float | None:
    try:
        result = round(float(number.replace(",", "")), 2)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def extract_answer(response: str) -> float | None:
    matches = MARKED_ANSWER.findall(response)
    if not matches:
        matches = LAST_NUMBER.findall(response.replace(",", ""))
    return normalize(matches[-1]) if matches else None


def strict_answer(response: str) -> float | None:
    lines = response.strip().splitlines()
    match = STRICT_ANSWER.fullmatch(lines[-1].strip()) if lines else None
    return normalize(match[1]) if match else None


def format_demo(example: dict) -> str:
    solution, final = example["answer"].rsplit("####", 1)
    clean_solution = re.sub(r"<<[^>]*>>", "", solution).strip()
    return (
        f"Problem: {example['question']}\nSolution: {clean_solution}\n"
        f"#### {final.strip().replace(',', '')}"
    )


def render_prompt(question: str, config: PromptConfig, demos: list[dict]) -> str:
    parts = [config.instruction]
    parts.extend(format_demo(demos[demo_id]) for demo_id in config.demo_ids)
    parts.append(f"Problem: {question}\nSolution:")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str


class ShortlistSampler:
    """Sample on a compact vocabulary shortlist without a full-vocabulary sort."""

    def __init__(self, torch, temperature: float):
        self.torch = torch
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        values, token_ids = scores.topk(SAMPLE_TOP_K, dim=-1)
        probabilities = (values.float() / self.temperature).softmax(dim=-1)
        previous_mass = probabilities.cumsum(dim=-1) - probabilities
        probabilities = probabilities.masked_fill(previous_mass >= SAMPLE_TOP_P, 0)
        selected = self.torch.multinomial(probabilities, num_samples=1)
        selected_tokens = token_ids.gather(dim=1, index=selected)
        # Expose just the sampled token to Transformers' next-token argmax.
        return self.torch.full_like(scores, -float("inf")).scatter_(1, selected_tokens, 0.0)


class TargetModel:
    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.torch = torch
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, local_files_only=True, dtype=self.dtype
        ).to(device)
        self.model.requires_grad_(False).eval()

    def runtime(self) -> dict:
        return {
            "device": self.device,
            "accelerator": (
                self.torch.cuda.get_device_name() if self.device == "cuda" else platform.machine()
            ),
            "dtype": str(self.dtype),
            "python": platform.python_version(),
            "packages": {
                package: importlib.metadata.version(package)
                for package in ("torch", "transformers", "datasets")
            },
        }

    def generate(
        self,
        questions: list[str],
        config: PromptConfig,
        demos: list[dict],
        max_new_tokens: int,
        temperature: float | None = None,
    ) -> list[Generation]:
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": render_prompt(question, config, demos)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for question in questions
        ]
        tokens = self.tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)
        decoding = deepcopy(self.model.generation_config)
        decoding.max_new_tokens = max_new_tokens
        decoding.do_sample = False
        decoding.temperature = None
        decoding.top_p = None
        decoding.top_k = None
        processors = [ShortlistSampler(self.torch, temperature)] if temperature is not None else None
        with self.torch.inference_mode():
            result = self.model.generate(**tokens, generation_config=decoding, logits_processor=processors)
        outputs = result[:, tokens["input_ids"].shape[1]:].tolist()
        lengths = tokens["attention_mask"].sum(dim=1).tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        generations = []
        for input_length, output in zip(lengths, outputs, strict=True):
            stop = next((i for i, token in enumerate(output) if token in eos_ids), None)
            count = len(output) if stop is None else stop + 1
            text = self.tokenizer.decode(output[:count], skip_special_tokens=True)
            reason = "length" if stop is None else "eos"
            generations.append(Generation(text, input_length, count, reason))
        return generations


def score(example: dict, generation: Generation) -> dict:
    predicted = extract_answer(generation.text)
    gold = normalize(example["answer"].rsplit("####", 1)[-1].strip())
    correct = predicted is not None and gold is not None and abs(predicted - gold) < 1e-4
    return {
        "row_id": example["row_id"],
        "question": example["question"],
        "response": generation.text,
        "prediction": predicted,
        "gold": gold,
        "correct": correct,
        "strict_format": strict_answer(generation.text) is not None,
        "input_tokens": generation.input_tokens,
        "output_tokens": generation.output_tokens,
        "finish_reason": generation.finish_reason,
        "generations": 1,
    }


def summarize(records: list[dict]) -> dict:
    n = len(records)
    return {
        "examples": n,
        "accuracy": sum(row["correct"] for row in records) / n,
        "strict_format_rate": sum(row["strict_format"] for row in records) / n,
        "mean_input_tokens": sum(row["input_tokens"] for row in records) / n,
        "mean_output_tokens": sum(row["output_tokens"] for row in records) / n,
        "mean_generations": sum(row["generations"] for row in records) / n,
        "length_stops": sum(row["finish_reason"] == "length" for row in records),
    }


def choose_answer(samples: list[Generation]) -> Generation:
    votes = [strict_answer(sample.text) for sample in samples]
    counts = Counter(value for value in votes if value is not None)
    if not counts:
        return samples[0]
    winner = counts.most_common(1)[0][0]
    return samples[votes.index(winner)]


def can_stop_after_two(first: str, second: str) -> bool:
    first_vote = strict_answer(first)
    return first_vote is not None and first_vote == strict_answer(second)


def predict_batch(
    target: TargetModel, config: PromptConfig, batch: list[dict], demos: list[dict],
    token_limit: int, decoding: str,
) -> list[dict]:
    questions = [row["question"] for row in batch]
    if decoding == "greedy":
        output = target.generate(questions, config, demos, token_limit)
        return [score(row, answer) for row, answer in zip(batch, output, strict=True)]

    first = target.generate(questions, config, demos, token_limit, temperature=0.7)
    second = target.generate(questions, config, demos, token_limit, temperature=0.7)
    slots = []
    samples = []
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        samples.append([left, right])
        if decoding == "fixed3" or not can_stop_after_two(left.text, right.text):
            slots.append(index)
    if slots:
        pending = [questions[index] for index in slots]
        third = target.generate(pending, config, demos, token_limit, temperature=0.7)
        for index, answer in zip(slots, third, strict=True):
            samples[index].append(answer)

    records = []
    for example, bundle in zip(batch, samples, strict=True):
        selected = choose_answer(bundle)
        record = score(example, selected)
        record.update(
            input_tokens=sum(item.input_tokens for item in bundle),
            output_tokens=sum(item.output_tokens for item in bundle),
            generations=len(bundle),
            samples=[asdict(item) for item in bundle],
        )
        records.append(record)
    return records


def evaluate_prompt(
    target: TargetModel, config: PromptConfig, examples: list[dict], demos: list[dict],
    batch_size: int, token_limit: int, output: Path,
    *,
    decoding: str = "greedy",
    seed: int = SPLIT_SEED,
) -> dict:
    assets = read_json(ASSETS / "manifest.json")["assets"]
    settings = {
        "config": {"instruction": config.instruction, "demo_ids": list(config.demo_ids)},
        "example_ids": [example["row_id"] for example in examples],
        "demo_pool_ids": [demo["row_id"] for demo in demos],
        "split_seed": SPLIT_SEED,
        "batch_size": batch_size,
        "max_new_tokens": token_limit,
        "runtime": target.runtime(),
        "revisions": {item["kind"]: item["revision"] for item in assets if "revision" in item},
    }
    if decoding != "greedy":
        settings.update(decoding=decoding, seed=seed, temperature=0.7, top_k=SAMPLE_TOP_K, top_p=SAMPLE_TOP_P)
    if output.exists():
        result = read_json(output)
        if result["settings"] != settings:
            raise ValueError(f"The saved run {output} has different settings.")
    else:
        result = {"settings": settings, "elapsed_seconds": 0.0, "records": []}

    records = result["records"]
    if [record["row_id"] for record in records] != settings["example_ids"][:len(records)]:
        raise ValueError(f"The saved run {output} does not match the expected question order.")
    for start in range(len(records), len(examples), batch_size):
        batch = examples[start:start + batch_size]
        if decoding != "greedy":
            target.torch.manual_seed(seed + start)
        then = time.perf_counter()
        records.extend(predict_batch(target, config, batch, demos, token_limit, decoding))
        result["elapsed_seconds"] += time.perf_counter() - then
        result["metrics"] = summarize(records)
        save_json(output, result)
        print(f"{output.stem}: {len(records)}/{len(examples)} examples", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("dev", help="Evaluate a prompt on the visible dev set.")
    dev.add_argument("--round", choices=["r0", "r1"], default="r0")
    dev.add_argument("--config", type=Path, help="Path to the hand-designed R1 prompt.")
    dev.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    dev.add_argument("--batch-size", type=int, default=25)
    dev.add_argument("--limit", type=int, default=DEV_SIZE, help="Set a smaller dev smoke run.")
    dev.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    if not 1 <= args.limit <= DEV_SIZE or args.batch_size < 1:
        parser.error(f"--limit must be 1–{DEV_SIZE} and --batch-size must be positive.")
    if (args.round == "r1") != (args.config is not None):
        parser.error("R1 requires --config. R0 uses the tutorial prompt.")
    config = load_config(read_json(args.config)) if args.config else R0
    examples, demos = load_visible()
    scope = "dev" if args.limit == DEV_SIZE else f"smoke-{args.limit}"
    output = args.runs_dir / scope / f"{args.round}.json"
    target = TargetModel(args.device)
    result = evaluate_prompt(target, config, examples[:args.limit], demos, args.batch_size, 256, output)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
