import argparse, json, os, re
from pathlib import Path

def load_json_or_jsonl(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    # jsonl
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows

def normalize(s: str) -> str:
    if s is None:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    # 轻度清洗：去掉连续空行（可按需删掉这两行）
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s

def convert_one(obj):
    q = normalize(obj.get("question", ""))
    chosen = normalize(obj.get("response_chosen", ""))
    rejected = normalize(obj.get("response_rejected", ""))

    # 基本过滤
    if not q or not chosen or not rejected:
        return None
    if chosen == rejected:
        return None

    return {
        "instruction": q,
        "input": "",
        "chosen": chosen,
        "rejected": rejected,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "valid", "test"]:
        src = in_dir / f"{split}.json"
        data = load_json_or_jsonl(src)

        kept = []
        drop = 0
        for obj in data:
            rec = convert_one(obj)
            if rec is None:
                drop += 1
                continue
            kept.append(rec)

        dst = out_dir / f"medical_reward_{split}_alpaca_pref.jsonl"
        with dst.open("w", encoding="utf-8") as f:
            for rec in kept:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{split}] in={len(data)} kept={len(kept)} dropped={drop} -> {dst}")

if __name__ == "__main__":
    main()
