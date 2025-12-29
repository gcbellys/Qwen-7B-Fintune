import json
import torch
import re
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ================= 配置区域 =================
# 1. 模型路径 (你导出的最终模型)
MODEL_PATH = "/home/duojiechen/projects/Finetune/models/Qwen2.5-7B-Medical-DPO-Final"

# 2. 数据路径 (你刚才提供的 alpaca 格式文件)
DATA_PATH = "/home/duojiechen/projects/Finetune/LLaMA-Factory/data/cmb_exam_val_alpaca.jsonl"

# 3. 输出结果路径
OUTPUT_PATH = "eval_results_report.jsonl"

# 4. 测试数量 (设为 None 则跑全量，建议先设为 20 跑通代码)
TEST_SAMPLE_NUM = None 

# ================= 加载模型 =================
print("正在加载模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True)
model.eval()

# ================= 核心策略函数 =================

def get_response(prompt, temperature=0.1, max_new_tokens=512):
    """基础生成函数"""
    # 使用 LLaMA-Factory 默认的 Qwen system prompt
    # 也可以在 dataset_info.json 中确认，通常是:
    # "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False
        )
    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).split(text)[-1].strip()

def extract_answer(text):
    """从回答中提取选项 A-E"""
    text = text.strip()
    
    # 1. 强规则：优先找末尾的 "最终答案：X" 或 "答案是 X"
    # 使用 re.IGNORECASE 忽略大小写
    strong_patterns = [
        r"最终答案[:：]\s*([A-E])",
        r"答案是[:：]\s*([A-E])",
        r"The answer is[:：]\s*([A-E])",
        r"最终结论[:：]\s*([A-E])"
    ]
    for p in strong_patterns:
        matches = re.findall(p, text, re.IGNORECASE)
        if matches:
            return matches[-1].upper() # 取最后一个匹配到的

    # 2. 中等规则：找单独出现的选项字母 (例如 "A." 或 "A " 或 "选A")
    medium_patterns = [
        r"^([A-E])\.", 
        r"^([A-E])$",
        r"选\s*([A-E])"
    ]
    for p in medium_patterns:
        # re.MULTILINE 让 ^ 能匹配每一行的开头
        matches = re.findall(p, text, re.MULTILINE)
        if matches:
            return matches[-1].upper()

    # 3. 弱规则（兜底）：找最后出现的 A-E
    # 避免匹配到单词中的字母，只匹配被标点符号包围的或者独立的 A-E
    # 例如 " A ", " A.", "(A)"
    weak_pattern = r"(?:^|\s|[（(])([A-E])(?:[）).,!:;]|$|\s)"
    matches = re.findall(weak_pattern, text)
    if matches:
        return matches[-1].upper()
        
    return "X" # 提取失败

# --- 策略 1: Direct (直接问) ---
def eval_direct(question_text):
    prompt = f"{question_text}\n\n请直接给出正确选项的字母，不要解释。"
    response = get_response(prompt, temperature=0.01) # 低温，求稳
    return response

# --- 策略 2: CoT (思维链) ---
def eval_cot(question_text):
    prompt = f"{question_text}\n\n请一步步思考：\n1. 分析患者关键症状；\n2. 排除干扰选项；\n3. 给出最终答案。\n格式要求：在最后一行输出“最终答案：X”"
    response = get_response(prompt, temperature=0.3) # 稍有温度，允许推理
    return response

# --- 策略 3: ToT (简化版思维树 - 拟定/评估/决策) ---
def eval_tot(question_text):
    # 步骤 1: 发散 (Propose)
    prompt_1 = f"{question_text}\n\n请提出 3 个可能的诊断思路，分别列出支持点。暂不下结论。"
    thoughts = get_response(prompt_1, temperature=0.7) # 高温发散
    
    # 步骤 2: 决策 (Conclude)
    # 强制要求输出字母，通过 System Prompt 和 Few-shot 强化
    prompt_2 = f"""问题：{question_text}

之前的分析思路：
{thoughts}

请综合上述分析，排除可能性低的选项，给出最靠谱的最终结论。
重要：这一步只输出最终选项的字母，不要输出任何汉字或解释。

格式示例：
最终答案：A

请严格按照上述格式输出最后一行："""
    final_decision = get_response(prompt_2, temperature=0.1) # 低温收敛
    
    # 拼接一下为了记录
    full_log = f"[Thoughts]\n{thoughts}\n[Decision]\n{final_decision}"
    return full_log

# ================= 主评测循环 =================

# 读取数据
print(f"正在读取数据: {DATA_PATH}")
dataset = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        # 【关键过滤】只评测“单项选择题”，因为CoT对多选效果不明显
        if item.get("meta", {}).get("question_type") == "单项选择题":
            dataset.append(item)

print(f"共筛选出 {len(dataset)} 条单项选择题。")
if TEST_SAMPLE_NUM:
    dataset = dataset[:TEST_SAMPLE_NUM]
    print(f"本次仅测试前 {TEST_SAMPLE_NUM} 条。")

results = []
correct_counts = {"Direct": 0, "CoT": 0, "ToT": 0}

for idx, item in tqdm(enumerate(dataset), total=len(dataset)):
    # 拼装题目：input 字段里包含了题目和选项
    question_content = item["input"] 
    ground_truth = item["output"].strip() # 标准答案
    
    # 1. 跑 Direct
    resp_direct = eval_direct(question_content)
    pred_direct = extract_answer(resp_direct)
    
    # 2. 跑 CoT
    resp_cot = eval_cot(question_content)
    pred_cot = extract_answer(resp_cot)
    
    # 3. 跑 ToT
    resp_tot = eval_tot(question_content)
    pred_tot = extract_answer(resp_tot) # ToT 的答案在最后一步
    
    # 统计
    is_correct_direct = (pred_direct == ground_truth)
    is_correct_cot = (pred_cot == ground_truth)
    is_correct_tot = (pred_tot == ground_truth)
    
    if is_correct_direct: correct_counts["Direct"] += 1
    if is_correct_cot: correct_counts["CoT"] += 1
    if is_correct_tot: correct_counts["ToT"] += 1
    
    # 记录详细日志
    results.append({
        "id": idx,
        "gold": ground_truth,
        "direct": {"pred": pred_direct, "correct": is_correct_direct, "raw": resp_direct},
        "cot":    {"pred": pred_cot,    "correct": is_correct_cot,    "raw": resp_cot},
        "tot":    {"pred": pred_tot,    "correct": is_correct_tot,    "raw": resp_tot}
    })

# ================= 输出报告 =================
print("\n" + "="*30)
print("实验结束！准确率统计 (Accuracy):")
print(f"Baseline (Direct): {correct_counts['Direct']}/{len(dataset)} = {correct_counts['Direct']/len(dataset)*100:.2f}%")
print(f"Prompt 1 (CoT)   : {correct_counts['CoT']}/{len(dataset)}    = {correct_counts['CoT']/len(dataset)*100:.2f}%")
print(f"Prompt 2 (ToT)   : {correct_counts['ToT']}/{len(dataset)}    = {correct_counts['ToT']/len(dataset)*100:.2f}%")
print("="*30)

# 保存文件
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"详细结果已保存至: {OUTPUT_PATH}")