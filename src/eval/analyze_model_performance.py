#!/usr/bin/env python3
"""
量化评估三个模型 (Baseline, SFT, DPO) 的表现。
支持多个数据集，并整合 Accuracy, ROUGE, BLEU 等指标。
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= 配置 =================
OUTPUT_ROOT = Path("/home/duojiechen/projects/Finetune/Qwen-finetune/output")
DATASETS = ["cmb_exam_val_alpaca", "medical_reward_valid_gen"]

# 模型目录映射 (目录名 -> 显示名)
MODEL_DIRS = {
    "Qwen2.5-7B-Instruct": "Baseline",
    "Qwen2.5-7B-Medical-SFT-Merged": "SFT",
    "Qwen2.5-7B-Medical-DPO-Final": "DPO",
}

# ================= 工具函数 =================

def extract_answer(text: str) -> str:
    """从模型生成文本中提取选项 A-E (支持单选和多选)"""
    if not isinstance(text, str):
        return "X"
    text = text.strip()
    
    # 0. 如果本身就是纯字母组合 (如 "A" 或 "ABC")，直接返回
    if re.match(r"^[A-E]+$", text):
        return "".join(sorted(text))

    # 1. 强规则
    strong_patterns = [
        r"最终答案[:：]\s*([A-E]+)",
        r"答案是[:：]\s*([A-E]+)",
        r"The answer is[:：]\s*([A-E]+)",
        r"最终结论[:：]\s*([A-E]+)"
    ]
    for p in strong_patterns:
        matches = re.findall(p, text, re.IGNORECASE)
        if matches:
            return "".join(sorted(matches[-1].upper()))

    # 2. 中等规则
    medium_patterns = [
        r"选\s*([A-E]+)",
        r"选项是\s*([A-E]+)"
    ]
    for p in medium_patterns:
        matches = re.findall(p, text, re.MULTILINE)
        if matches:
            return "".join(sorted(matches[-1].upper()))

    # 3. 弱规则
    blocks = re.findall(r"([A-E]+)", text)
    if blocks:
        return "".join(sorted(blocks[-1].upper()))
        
    return "X"

def clean_label(label: str) -> str:
    """清洗标签"""
    if not isinstance(label, str):
        return "X"
    found = re.findall(r"[A-E]", label.upper())
    if not found:
        return "X"
    return "".join(sorted(set(found)))

def load_predictions(model_dir_name: str, dataset_name: str) -> List[Dict]:
    """读取指定模型的预测文件"""
    file_path = OUTPUT_ROOT / model_dir_name / dataset_name / "generated_predictions.jsonl"
    data = []
    if not file_path.exists():
        return data
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def evaluate_model(model_dir_name: str, display_name: str, dataset_name: str) -> Dict[str, Any]:
    """评估单个模型在特定数据集上的表现"""
    # 1. 计算自定义准确率 (针对选择题)
    preds = load_predictions(model_dir_name, dataset_name)
    accuracy_info = {"total": 0, "correct": 0, "acc": 0.0}
    
    if preds:
        total = 0
        correct = 0
        for item in preds:
            pred_option = extract_answer(item.get("predict", ""))
            label_option = clean_label(item.get("label", ""))
            if label_option == "X": continue
            total += 1
            if pred_option == label_option:
                correct += 1
        acc = (correct / total * 100) if total > 0 else 0
        accuracy_info = {"total": total, "correct": correct, "acc": acc}

    # 2. 读取 Llama-Factory 指标
    nlp_metrics = {
        "predict_bleu-4": 0.0,
        "predict_rouge-1": 0.0,
        "predict_rouge-l": 0.0,
    }
    all_results_path = OUTPUT_ROOT / model_dir_name / dataset_name / "all_results.json"
    if all_results_path.exists():
        try:
            with all_results_path.open("r", encoding="utf-8") as f:
                full_metrics = json.load(f)
                for k in nlp_metrics:
                    nlp_metrics[k] = full_metrics.get(k, 0.0)
        except Exception:
            pass
    
    return {
        "Model": display_name,
        "Dataset": dataset_name,
        "Accuracy (%)": accuracy_info["acc"],
        "BLEU-4": nlp_metrics["predict_bleu-4"],
        "ROUGE-1": nlp_metrics["predict_rouge-1"],
        "ROUGE-L": nlp_metrics["predict_rouge-l"]
    }

def main():
    all_results = []
    
    for dataset in DATASETS:
        print(f"\n=== 评估数据集: {dataset} ===")
        dataset_results = []
        for model_dir, display_name in MODEL_DIRS.items():
            res = evaluate_model(model_dir, display_name, dataset)
            dataset_results.append(res)
            all_results.append(res)
        
        # 打印当前数据集的简表
        df_ds = pd.DataFrame(dataset_results)
        print(df_ds.drop(columns=["Dataset"]).to_string(index=False))

    # 汇总保存
    df_all = pd.DataFrame(all_results)
    csv_path = OUTPUT_ROOT / "model_comprehensive_metrics.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"\n[Info] 全量统计表已保存至: {csv_path}")
    
    # 绘图
    for dataset in DATASETS:
        df_plot = df_all[df_all["Dataset"] == dataset]
        if df_plot.empty: continue
        
        metrics_to_plot = ["Accuracy (%)", "ROUGE-L", "BLEU-4"]
        df_melted = df_plot.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Value")
        
        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")
        ax = sns.barplot(x="Metric", y="Value", hue="Model", data=df_melted, palette="magma")
        
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.text(p.get_x() + p.get_width() / 2., height + 0.5, f'{height:.1f}', ha="center", fontsize=8)
                
        plt.title(f"Metrics Comparison - {dataset}")
        plt.ylim(0, 100)
        plt.savefig(OUTPUT_ROOT / f"comparison_{dataset}.png")

if __name__ == "__main__":
    main()
