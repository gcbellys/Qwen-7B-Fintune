# 医疗大模型微调与评估项目 (Medical LLM Finetune & Eval)

本项目专注于使用 LLaMA-Factory 框架对 Qwen2.5-7B 模型进行医疗领域知识微调（SFT）与人类偏好对齐（DPO），并提供了一套完整的量化评估方案。

## 1. 目录结构

```text
Finetune/
├── LLaMA-Factory/          # 集成微调框架，包含训练/预测核心逻辑
│   ├── data/               # 训练与验证数据集 (Alpaca 格式)
│   └── src/
│       └── run_model_evals.py  # 核心：自动化运行多模型批量评估脚本
├── Qwen-finetune/          # 自定义微调相关代码与产物
│   ├── src/
│   │   ├── data_pre/       # 数据预处理脚本 (如 CMB 数据转换)
│   │   └── eval/           # 评估与量化分析脚本
│   │       ├── analyze_model_performance.py # 核心：多指标量化评估与可视化
│   │       └── output_data_analysis.py      # 数据格式解析工具
│   └── output/             # 评估产物 (JSONL 预测、CSV 统计、PNG 图表)
└── models/                 # 模型权重存放目录
    ├── qwen/               # 基座模型 (Baseline)
    ├── Qwen2.5-7B-Medical-SFT-Merged/  # SFT 阶段产物
    └── Qwen2.5-7B-Medical-DPO-Final/   # DPO 最终对齐产物
```

## 2. 模型链条说明

评估流程覆盖了模型进化的三个核心阶段：
1. **Baseline**: `Qwen2.5-7B-Instruct` 原始指令微调模型。
2. **SFT**: 在医疗垂直领域数据上进行有监督微调后的模型。
3. **DPO**: 在 SFT 基础上，通过医患对话偏好数据进行直接偏好优化后的最终模型。

## 3. 运行方案

整个评估流程分为 **预测生成** 和 **指标量化** 两个步骤。

### 第一步：环境准备
确保激活了包含 `transformers` 和 `llamafactory` 的 Conda 环境：
```bash
conda activate Qwen
```

### 第二步：批量运行预测 (Inference)
在 `LLaMA-Factory` 目录下运行脚本。该脚本会自动遍历三个模型，在全量验证集上生成预测结果。
```bash
# 执行后，预测结果会保存到 Qwen-finetune/output/ 对应模型目录下
python /home/duojiechen/projects/Finetune/LLaMA-Factory/src/run_model_evals.py
```

### 第三步：量化评估与可视化 (Evaluation)
预测完成后，运行分析脚本计算 **Accuracy**（针对选择题）、**ROUGE** 和 **BLEU** 指标，并生成对比图表。
```bash
# 执行后会打印对比表格，并生成 PNG 图片
python /home/duojiechen/projects/Finetune/Qwen-finetune/src/eval/analyze_model_performance.py
```

## 4. 数据集说明

*   **CMB-Exam (Val)**: 中文医学考试数据集，共 280 条全量数据。用于评估模型的医学专业知识掌握程度。
*   **Medical-Reward (Valid)**: 医患对话验证集，共 100 条数据。用于评估模型回复的临床逻辑与语言风格。

## 5. 核心评估产物

运行完分析脚本后，可在 `Qwen-finetune/output/` 查看以下产物：
*   **`model_comprehensive_metrics.csv`**: 三个模型在各指标下的详细得分汇总。
*   **`comparison_cmb_exam_val_alpaca.png`**: 医学考试正确率与 NLP 指标对比图。
*   **`comparison_medical_reward_valid_gen.png`**: 问答回复质量指标对比图。

