import json
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# ================= 配置区域 =================
file_path = "Qwen-finetune/src/eval_results_report.jsonl"  # 你的文件名

# 1. 定义更强的正则提取函数
def safe_extract(text):
    if "assistant" in text:
        response = text.split("assistant")[-1]
    else:
        response = text
    response = response.strip()
    
    # 优先匹配明确的 "答案是X" 格式
    patterns = [
        r"最终答案[：:]\s*([A-E])",
        r"答案[：:]\s*([A-E])",
        r"选项[：:]\s*([A-E])",
        r"^([A-E])$",
        r"\b([A-E])\b"
    ]
    for p in patterns:
        matches = re.findall(p, response)
        if matches:
            return matches[-1]
    
    # 兜底：找最后一个出现的字母
    matches = re.findall(r"([A-E])", response)
    if matches:
        return matches[-1]
    return "None"

# 2. 读取数据与计算
results = []
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except:
                continue
except FileNotFoundError:
    print(f"错误：找不到文件 {file_path}")
    exit()

strategies = ['Direct', 'CoT', 'ToT']
correct_counts = {s: 0 for s in strategies}
correct_sets = {s: set() for s in strategies}
correct_flags = {s: {} for s in strategies}

mistakes_by_type = {s: Counter() for s in ['CoT', 'ToT']}
tot_points = []
format_stats = {'formatted': 0, 'total': 0}

for item in results:
    gold = item['gold'].strip().upper()
    idx = item['id']
    q_type = item.get('meta', {}).get('question_type', 'Unknown')
    
    for s in strategies:
        key = s.lower()
        if key in item:
            raw = item[key]['raw']
            pred = safe_extract(raw)
            is_correct = pred == gold
            correct_flags[s][idx] = is_correct
            if is_correct:
                correct_counts[s] += 1
                correct_sets[s].add(idx)
            else:
                if s in mistakes_by_type:
                    mistakes_by_type[s][q_type] += 1

            if s == 'ToT':
                tot_text = raw
                thought_matches = re.findall(r'思路\s*\d+', tot_text)
                thought_count = len(thought_matches)
                tot_len = len(tot_text.strip())
                lines = [ln.strip() for ln in tot_text.strip().splitlines() if ln.strip()]
                final_line = lines[-1] if lines else ""
                format_ok = bool(re.search(r"最终答案[：:]\s*[A-E]", final_line))
                format_stats['total'] += 1
                if format_ok:
                    format_stats['formatted'] += 1
                tot_points.append({
                    'idx': idx,
                    'thought_count': thought_count,
                    'length': tot_len,
                    'correct': is_correct
                })

# ================= 图表 1: 准确率柱状图 =================
plt.figure(figsize=(10, 6))
accuracies = [correct_counts[s] / len(results) * 100 for s in strategies]
colors = ['#4e79a7', '#f28e2b', '#e15759']  # 蓝、橙、红

bars = plt.bar(strategies, accuracies, color=colors, alpha=0.9)

# 在柱子上标数值
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2., height + 1,
             f'{height:.2f}%',
             ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.title('Accuracy Comparison: Direct vs CoT vs ToT', fontsize=14)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.ylim(0, 100)
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('accuracy_bar_chart.png', dpi=300)
print("柱状图已保存: accuracy_bar_chart.png")

# ================= 图表 2: 覆盖率饼图 (谁覆盖了谁) =================
# 计算互斥集合
all_three = correct_sets['Direct'] & correct_sets['CoT'] & correct_sets['ToT']
dir_cot_only = (correct_sets['Direct'] & correct_sets['CoT']) - correct_sets['ToT']
cot_tot_only = (correct_sets['CoT'] & correct_sets['ToT']) - correct_sets['Direct']
dir_tot_only = (correct_sets['Direct'] & correct_sets['ToT']) - correct_sets['CoT']
direct_only = correct_sets['Direct'] - correct_sets['CoT'] - correct_sets['ToT']
cot_only = correct_sets['CoT'] - correct_sets['Direct'] - correct_sets['ToT']
tot_only = correct_sets['ToT'] - correct_sets['Direct'] - correct_sets['CoT']
none_correct = len(results) - len(correct_sets['Direct'] | correct_sets['CoT'] | correct_sets['ToT'])

# 准备数据
labels = []
sizes = []
colors_pie = []

# 定义区块颜色和标签
groups = [
    (all_three, 'All Three', '#76b7b2'),       # 青色
    (dir_cot_only, 'Direct & CoT', '#59a14f'), # 绿色
    (cot_tot_only, 'CoT & ToT', '#edc948'),    # 黄色
    (dir_tot_only, 'Direct & ToT', '#b07aa1'), # 紫色
    (direct_only, 'Direct Only', '#4e79a7'),   # 蓝色
    (cot_only, 'CoT Only', '#f28e2b'),         # 橙色
    (tot_only, 'ToT Only', '#e15759'),         # 红色
]

for subset, label, color in groups:
    if len(subset) > 0:
        labels.append(f'{label}\n({len(subset)})')
        sizes.append(len(subset))
        colors_pie.append(color)

if none_correct > 0:
    labels.append(f'None Correct\n({none_correct})')
    sizes.append(none_correct)
    colors_pie.append('#bab0ac')  # 灰色

plt.figure(figsize=(12, 9))
wedges, texts, autotexts = plt.pie(sizes, labels=labels, autopct='%1.1f%%',
                                   startangle=140, pctdistance=0.85, colors=colors_pie,
                                   textprops={'fontsize': 11})

# 优化字体显示
plt.setp(autotexts, size=10, weight="bold", color="white")
plt.title('Distribution of Correct Answers (Coverage Analysis)', fontsize=15)
plt.tight_layout()
plt.savefig('coverage_pie_chart.png', dpi=300)
print("饼图已保存: coverage_pie_chart.png")

# ================= 图表 3: CoT/ToT 误答分布图 =================
combined_types = set(mistakes_by_type['CoT']) | set(mistakes_by_type['ToT'])
type_totals = {t: mistakes_by_type['CoT'][t] + mistakes_by_type['ToT'][t] for t in combined_types}
if type_totals:
    top_types = sorted(type_totals, key=type_totals.get, reverse=True)[:8]
    x = np.arange(len(top_types))
    width = 0.35
    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, [mistakes_by_type['CoT'][t] for t in top_types],
            width, label='CoT', color='#f28e2b')
    plt.bar(x + width / 2, [mistakes_by_type['ToT'][t] for t in top_types],
            width, label='ToT', color='#e15759')
    plt.xticks(x, top_types, rotation=45, ha='right')
    plt.xlabel('Question Type', fontsize=12)
    plt.ylabel('Incorrect Counts', fontsize=12)
    plt.title('CoT vs ToT Mistakes by Question Type', fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig('cot_tot_mistakes.png', dpi=300)
    print("误答分布图已保存: cot_tot_mistakes.png")
else:
    print("没有 CoT/ToT 误答数据，跳过误答分布图。")

# ================= 图表 4: ToT 思维链长度 vs 准确率 =================
if tot_points:
    plt.figure(figsize=(10, 6))
    thought_counts = [pt['thought_count'] for pt in tot_points]
    lengths = [pt['length'] for pt in tot_points]
    correctness = [1 if pt['correct'] else 0 for pt in tot_points]
    colors = ['#59a14f' if pt['correct'] else '#e15759' for pt in tot_points]
    sizes = [max(20, l / 10) for l in lengths]
    plt.scatter(thought_counts, correctness, s=sizes, c=colors, alpha=0.7, edgecolors='w', linewidth=0.5)
    plt.yticks([0, 1], ['Wrong', 'Correct'])
    plt.xlabel('Thought Count (ToT)', fontsize=12)
    plt.title('ToT Thought Count vs Accuracy (marker size ~ text length)', fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig('tot_thoughts_scatter.png', dpi=300)
    print("ToT 思维链散点图已保存: tot_thoughts_scatter.png")
else:
    print("ToT 记录为空，跳过思维链散点图。")

# ================= 图表 5: CoT/ToT 正误切换热力图 =================
heatmap_counts = np.zeros((2, 2), dtype=int)
for item in results:
    idx = item['id']
    if 'cot' in item and 'tot' in item:
        cot_corr = int(correct_flags['CoT'].get(idx, False))
        tot_corr = int(correct_flags['ToT'].get(idx, False))
        heatmap_counts[cot_corr, tot_corr] += 1

if heatmap_counts.sum() > 0:
    plt.figure(figsize=(6, 5))
    im = plt.imshow(heatmap_counts, cmap='Blues', interpolation='nearest')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks([0, 1], ['ToT Wrong', 'ToT Correct'])
    plt.yticks([0, 1], ['CoT Wrong', 'CoT Correct'])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, heatmap_counts[i, j], ha='center', va='center', fontsize=12, color='black')
    plt.title('CoT vs ToT Correctness Heatmap', fontsize=14)
    plt.tight_layout()
    plt.savefig('cot_tot_heatmap.png', dpi=300)
    print("热力图已保存: cot_tot_heatmap.png")
else:
    print("没有 CoT 与 ToT 同时存在的数据，跳过热力图。")

# ================= 图表 6: ToT 格式合规率柱状图 =================
total_format = format_stats['total']
formatted = format_stats['formatted']
if total_format > 0:
    compliance_rate = formatted / total_format * 100
    labels = ['Formatted', 'Not Formatted']
    values = [formatted, total_format - formatted]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=['#59a14f', '#e15759'], alpha=0.8)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                 f'{height:.0f}', ha='center', va='bottom', fontsize=12)
    plt.title(f'ToT Formatting Compliance ({compliance_rate:.1f}% formatted)', fontsize=14)
    plt.ylabel('Number of Examples', fontsize=12)
    plt.tight_layout()
    plt.savefig('tot_format_compliance.png', dpi=300)
    print("格式合规柱状图已保存: tot_format_compliance.png")
else:
    print("没有 ToT 数据，跳过格式合规率图。")