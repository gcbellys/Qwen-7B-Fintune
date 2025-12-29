#!/usr/bin/env python3
"""
分析 `/home/duojiechen/projects/Finetune/Qwen-finetune/output` 下的评估产物，
报告核心文件的字段、样本形式和简单统计，便于理解每个 json/jsonl 的格式。
"""

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List
import json


OUTPUT_ROOT = Path("/home/duojiechen/projects/Finetune/Qwen-finetune/output")
REPORT_FILES = ["eval_results_report.jsonl", "eval_results_report0.jsonl"]


def stream_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as reader:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def truncate(text: str, max_chars: int = 240) -> str:
    cleaned = text.replace("\n", " ").replace("\r", " ")
    return cleaned if len(cleaned) <= max_chars else cleaned[: max_chars - 3] + "..."


def summarize_report(path: Path, sample_limit: int = 2) -> Dict:
    summary = {
        "total": 0,
        "gold": Counter(),
        "prediction_counts": {stage: Counter() for stage in ("direct", "cot", "tot")},
        "correct_counts": {stage: 0 for stage in ("direct", "cot", "tot")},
        "sample_lines": [],
    }

    for entry in stream_jsonl(path):
        summary["total"] += 1
        summary["gold"][entry.get("gold")] += 1

        if len(summary["sample_lines"]) < sample_limit:
            summary["sample_lines"].append(entry)

        for stage in ("direct", "cot", "tot"):
            info = entry.get(stage, {})
            pred = info.get("pred")
            if pred is not None:
                summary["prediction_counts"][stage][pred] += 1
            if info.get("correct"):
                summary["correct_counts"][stage] += 1

    return summary


def summarize_generated(path: Path, sample_limit: int = 3) -> Dict:
    summary = {
        "total": 0,
        "predict_counter": Counter(),
        "label_counter": Counter(),
        "sample_rows": [],
    }

    for row in stream_jsonl(path):
        summary["total"] += 1
        summary["predict_counter"][row.get("predict")] += 1
        summary["label_counter"][row.get("label")] += 1
        if len(summary["sample_rows"]) < sample_limit:
            summary["sample_rows"].append(row)

    return summary


def summarize_predict_results(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as reader:
        return json.load(reader)


def print_metrics(metrics: Dict):
    for key, value in sorted(metrics.items()):
        print(f"    {key}: {value}")


def describe_report(path: Path):
    print(f"\n=== 文件: {path.name} ===")
    summary = summarize_report(path)
    total = summary["total"]
    print(f"总样本数：{total}")
    print("标签分布（Top 3）：", summary["gold"].most_common(3))

    for stage in ("direct", "cot", "tot"):
        correct = summary["correct_counts"][stage]
        accuracy = f"{(correct/total*100):.2f}%" if total else "N/A"
        print(f"  {stage} 准确率: {correct}/{total} = {accuracy}")
        print(f"    常见预测（Top 3）: {summary['prediction_counts'][stage].most_common(3)}")

    if summary["sample_lines"]:
        sample = summary["sample_lines"][0]
        print("示例记录字段：", list(sample.keys()))
        for stage in ("direct", "cot", "tot"):
            raw = sample.get(stage, {}).get("raw", "")
            if raw:
                print(f"  {stage} raw (截断): {truncate(raw, 200)}")
        print(
            "  gold / direct.pred / cot.pred / tot.pred:",
            sample.get("gold"),
            sample.get("direct", {}).get("pred"),
            sample.get("cot", {}).get("pred"),
            sample.get("tot", {}).get("pred"),
        )


def describe_dataset_dir(model_dir: Path, dataset_dir: Path):
    print(f"\n模型/数据集: {model_dir.name} / {dataset_dir.name}")
    all_results = dataset_dir / "all_results.json"
    if all_results.exists():
        print("  predict_results.json 中的指标：")
        print_metrics(summarize_predict_results(all_results))
    else:
        print("  未找到 all_results.json")

    predict_results = dataset_dir / "predict_results.json"
    if predict_results.exists() and predict_results != all_results:
        print("  predict_results.json 中的指标：")
        print_metrics(summarize_predict_results(predict_results))

    generated = dataset_dir / "generated_predictions.jsonl"
    if generated.exists():
        summary = summarize_generated(generated)
        print(f"  generated_predictions.jsonl 样本总数：{summary['total']}")
        print("    常见 predict (Top 3):", summary["predict_counter"].most_common(3))
        print("    常见 label (Top 3):", summary["label_counter"].most_common(3))
        print("    记录样例 (prompt/predict/label):")
        for row in summary["sample_rows"]:
            print()
            print("      prompt:", truncate(row.get("prompt", ""), 180))
            print("      predict:", row.get("predict"))
            print("      label:", row.get("label"))
    else:
        print("  未找到 generated_predictions.jsonl")


def describe_output_root():
    print(f"输出目录根：{OUTPUT_ROOT}")
    for report_name in REPORT_FILES:
        report_path = OUTPUT_ROOT / report_name
        if report_path.exists():
            describe_report(report_path)
        else:
            print(f"\n=== 文件: {report_name} (不存在) ===")

    for model_dir in sorted(OUTPUT_ROOT.iterdir()):
        if not model_dir.is_dir():
            continue
        for dataset_dir in sorted(model_dir.iterdir()):
            if dataset_dir.is_dir():
                describe_dataset_dir(model_dir, dataset_dir)


def main():
    describe_output_root()


if __name__ == "__main__":
    main()

