import argparse
import json
import random
from pathlib import Path
# 公文写作的微调数据集制作

def read_indexed_txt(doc_dir: Path, min_len=50):
    """根据文件夹名，读取对应的 N.txt 或 N_a.txt"""
    folder_name = doc_dir.name
    f1 = doc_dir / f"{folder_name}.txt"
    f2 = doc_dir / f"{folder_name}_a.txt"

    for f in [f2, f1]:  # 优先用 _a.txt
        if f.exists():
            try:
                text = f.read_text(encoding="utf-8", errors="ignore").strip()
                if len(text) >= min_len:
                    return text, f
            except Exception:
                continue
    return None, None

def build_write_record(text, title=None):
    """构造公文写作任务"""
    return {
        "instruction": "请根据以下要素撰写一份正式的政府公文。",
        "input": f"主题：{title or '关于XX工作的通知'}；落款：某单位；日期：2024年1月1日",
        "output": text
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="GovDoc-CN 数据集根目录")
    ap.add_argument("--out_file", type=str, default="sft_govdoc_write.jsonl")
    ap.add_argument("--max_samples", type=int, default=10000, help="最多写多少条")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_len", type=int, default=50, help="过滤过短的正文")
    args = ap.parse_args()

    root = Path(args.root)
    random.seed(args.seed)

    subdirs = [p for p in root.iterdir() if p.is_dir()]
    random.shuffle(subdirs)

    out = open(args.out_file, "w", encoding="utf-8")
    count = 0

    for d in subdirs:
        if count >= args.max_samples:
            break
        text, fpath = read_indexed_txt(d, args.min_len)
        if not text:
            continue

        rec = build_write_record(text, title=d.name)
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        count += 1

    out.close()
    print(f"[DONE] 写入 {count} 条公文写作样本 → {args.out_file}")

if __name__ == "__main__":
    main()
#python build_sft_govdoc_write_any.py --root C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN\GovDoc-CN --out_file C:\Users\1\Downloads\sft_govdoc_write.jsonl --max_samples 8000

