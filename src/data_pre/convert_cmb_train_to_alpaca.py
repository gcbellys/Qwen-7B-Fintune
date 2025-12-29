import json
from pathlib import Path

# 配置：(源文件路径, 目标文件名, 是否为测试集)
FILES_TO_PROCESS = [
    (
        "/home/duojiechen/projects/Finetune/data/CMB-Exam/CMB-train/CMB-train-merge.json",
        "cmb_exam_train_alpaca.jsonl",
        False
    ),
    (
        "/home/duojiechen/projects/Finetune/data/CMB-Exam/CMB-val/CMB-val-merge.json",
        "cmb_exam_val_alpaca.jsonl",
        False
    ),
    (
        "/home/duojiechen/projects/Finetune/data/CMB-Exam/CMB-test/CMB-test-choice-question-merge.json",
        "cmb_exam_test_alpaca.jsonl",
        True
    )
]

base_out_dir = Path("/home/duojiechen/projects/Finetune/LLaMA-Factory/data/")
base_out_dir.mkdir(parents=True, exist_ok=True)

INSTRUCTION = (
    "你将看到一题中文医学考试选择题。请只输出正确选项的字母（A/B/C/D/E/...），不要输出解释。"
)

def format_options(option_obj):
    # option 是 dict：{"A": "...", "B": "...", ...}
    items = []
    for k in sorted(option_obj.keys()):
        items.append(f"{k}. {option_obj[k]}")
    return "\n".join(items)

def process_single_file(src_str, dst_filename, is_test=False):
    src_path = Path(src_str)
    if not src_path.exists():
        print(f"Skipping {src_str}, file not found.")
        return

    out_path = base_out_dir / dst_filename
    
    # 读取数据
    try:
        data = json.loads(src_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading {src_str}: {e}")
        return
    
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ex in data:
            q = ex.get("question", "").strip()
            opt = ex.get("option", {})
            ans = ex.get("answer", "").strip()

            # 基础校验
            if not q or not opt:
                continue
            
            # 如果不是测试集，必须有答案
            if not is_test and not ans:
                continue

            inp = f"题目：{q}\n\n选项：\n{format_options(opt)}\n\n请给出答案字母："
            rec = {
                "instruction": INSTRUCTION,
                "input": inp,
                "output": ans, # 测试集这里可能是空字符串
                "system": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
                "meta": {
                    "exam_type": ex.get("exam_type"),
                    "exam_class": ex.get("exam_class"),
                    "exam_subject": ex.get("exam_subject"),
                    "question_type": ex.get("question_type"),
                }
            }
            # 如果有 id 字段也可以保留到 meta 里（测试集有 id）
            if "id" in ex:
                rec["meta"]["id"] = ex["id"]

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    print(f"Saved: {out_path} , lines: {count}")

def main():
    for src, dst, is_test in FILES_TO_PROCESS:
        process_single_file(src, dst, is_test)

if __name__ == "__main__":
    main()
