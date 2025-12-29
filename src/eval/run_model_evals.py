import subprocess
from pathlib import Path

"""
运行三条链条（Baseline / SFT / DPO）针对两个数据集做一次预测评估。
运行前请在 shell 里 activate Qwen 之后直接 python 这个脚本即可，脚本会自动造目录
"""

BASE_OUTPUT = Path("/home/duojiechen/projects/Finetune/Qwen-finetune/output")
BASE_OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Baseline": "/home/duojiechen/projects/Finetune/models/Qwen2.5-7B-Instruct",
    "SFT": "/home/duojiechen/projects/Finetune/models/Qwen2.5-7B-Medical-SFT-Merged",
    "DPO": "/home/duojiechen/projects/Finetune/models/Qwen2.5-7B-Medical-DPO-Final",
}

DATASETS = {
    "cmb_val_eval": "cmb_exam_val_alpaca",
    "medical_reward_eval": "medical_reward_valid_alpaca_pref",
}

def run_single(model_path: str, dataset_alias: str):
    dataset_name = DATASETS[dataset_alias]
    model_name = Path(model_path).name
    out_dir = BASE_OUTPUT / model_name / dataset_alias
    out_dir.mkdir(parents=True, exist_ok=True)

    # 确保在 LLaMA-Factory 目录下执行命令，以便能读取到 data/dataset_info.json
    cwd = Path("/home/duojiechen/projects/Finetune/LLaMA-Factory")
    
    cmd = [
        "llamafactory-cli",
        "train",
        "--stage",
        "sft",
        "--do_predict",
        "--model_name_or_path",
        model_path,
        "--eval_dataset",  # 依然需要改为 eval_dataset
        dataset_alias,
        "--template",
        "qwen",
        "--output_dir",
        str(out_dir),
        "--per_device_eval_batch_size",
        "4",
        "--max_samples",
        "100",
        "--predict_with_generate",
    ]

    if dataset_alias == "medical_reward_eval":
        cmd.extend(["--predict_with_generate"])

    print(f"Running {model_name} on {dataset_alias}, output -> {out_dir}")
    # 增加 cwd 参数
    subprocess.run(cmd, check=True, cwd=cwd)


def main():
    for model_path in MODELS.values():
        for dataset_alias in DATASETS:
            run_single(model_path, dataset_alias)


if __name__ == "__main__":
    main()

