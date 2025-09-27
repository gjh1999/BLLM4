import argparse
import json
import random
import re
from pathlib import Path
#提取300条数据  这个是提取文号和时间的任务
# ==============================
# 正则（可按需增强）
# ==============================
# 文号：如 国办发〔2024〕10号、发改价格〔2022〕123号、教体明电〔2023〕5号…
RE_WENHAO = re.compile(
    r'([^\s，。、“”〈〉《》]+?\s*〔\s*\d{4}\s*〕\s*\d+号)'
)

# 日期：2024年9月27日 / 2024-09-27 / 2024.9.27 / 2024/09/27
RE_DATE = re.compile(
    r'((?:20|19)\d{2}[年\-/\.]\s*\d{1,2}[月\-/\.]\s*\d{1,2}\s*日?)'
)

def norm_date(s: str) -> str:
    """尽量标准化为 YYYY-MM-DD；无法稳定转换则原样返回"""
    s = s.replace('年', '-').replace('月', '-').replace('日', '')
    s = re.sub(r'\s+', '', s)
    s = s.replace('／', '/').replace('.', '-').replace('/', '-')
    m = re.fullmatch(r'((?:20|19)\d{2})-(\d{1,2})-(\d{1,2})', s)
    if m:
        y, mm, dd = m.groups()
        return f"{int(y):04d}-{int(mm):02d}-{int(dd):02d}"
    return s

def find_govern_doc_text(doc_dir: Path) -> tuple[str | None, Path | None]:
    """
    在单篇文档目录内寻找可用的 txt 文件并返回文本内容和路径。
    优先级：*_a.txt > 1.txt > *.txt（其他）
    """
    for pattern in ["*_a.txt", "1.txt", "*.txt"]:
        for f in sorted(doc_dir.glob(pattern)):
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
                if text and text.strip():
                    return text, f
            except Exception:
                continue
    return None, None

def make_sft_record(text: str, max_input_chars: int = 6000) -> dict | None:
    """
    从正文中抽取 文号/日期，构造 SFT 指令样本；若缺失则返回 None
    """
    snippet = text[:4000]
    tail = text[-2000:]

    wenhao = None
    date_ = None

    for part in (snippet, tail):
        if not wenhao:
            m = RE_WENHAO.search(part)
            if m:
                wenhao = m.group(1).strip()
        if not date_:
            m = RE_DATE.search(part)
            if m:
                date_ = norm_date(m.group(1).strip())
        if wenhao and date_:
            break

    if not (wenhao and date_):
        return None

    instruction = "从下列公文中提取发文字号和成文日期，以JSON输出。"
    input_text = text.strip()
    if len(input_text) > max_input_chars:
        input_text = input_text[:max_input_chars] + "\n……"

    output_json = {"发文字号": wenhao, "成文日期": date_}
    return {
        "instruction": instruction,
        "input": input_text,
        "output": json.dumps(output_json, ensure_ascii=False)
    }

def count_docs_with_txt(root: Path) -> int:
    """统计含有任意 .txt 的子目录数"""
    cnt = 0
    for p in root.glob("*"):
        if p.is_dir():
            any_txt = any(f.suffix.lower() == ".txt" for f in p.glob("*.txt"))
            if any_txt:
                cnt += 1
    return cnt

def main():
    ap = argparse.ArgumentParser(
        description="从 GovDoc-CN 随机抽取 N 篇文档，导出 DAPT 与 SFT 样本（兼容 *_a.txt / 1.txt / *.txt）"
    )
    ap.add_argument("--root", type=str, required=True,
                    help="GovDoc-CN 数据集根目录（这一层下面是一堆子目录 1,2,3,...）")
    ap.add_argument("--out_dir", type=str, default="sample_out",
                    help="输出目录")
    ap.add_argument("--n", type=int, default=300,
                    help="抽样数量（建议 200–500 做验证）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_chars", type=int, default=200,
                    help="过滤过短正文（字符数阈值）")
    ap.add_argument("--max_input_chars", type=int, default=6000,
                    help="SFT 输入文本最大字符数，过长会截断")
    ap.add_argument("--check", action="store_true",
                    help="仅统计含有 txt 的子目录总数并退出")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not root.exists():
        print(f"根目录不存在：{root}")
        return

    # 仅统计模式
    if args.check:
        total = count_docs_with_txt(root)
        print(f"[CHECK] {root} 中含有 .txt 的子目录总数：{total}")
        return

    # 收集候选文档（含任意 .txt 的子目录）
    doc_dirs = []
    for p in root.glob("*"):
        if p.is_dir() and any(f.suffix.lower() == ".txt" for f in p.glob("*.txt")):
            doc_dirs.append(p)

    if not doc_dirs:
        print("未找到任何包含 .txt 的文档目录，请检查 --root。")
        return

    random.seed(args.seed)
    random.shuffle(doc_dirs)
    sample_dirs = doc_dirs[:args.n]

    # 输出文件
    filelist_path = out_dir / "sample_filelist.txt"
    dapt_path = out_dir / "dapt_corpus.jsonl"
    sft_path = out_dir / "sft_info_extract.jsonl"

    dapt_out = open(dapt_path, "w", encoding="utf-8")
    sft_out = open(sft_path, "w", encoding="utf-8")
    kept_paths = []

    sft_count = 0
    dapt_count = 0
    picked_txt_files = 0

    for d in sample_dirs:
        text, txt_path = find_govern_doc_text(d)
        if not text:
            continue
        if len(text.strip()) < args.min_chars:
            continue

        # DAPT
        dapt_rec = {"text": text.strip()}
        dapt_out.write(json.dumps(dapt_rec, ensure_ascii=False) + "\n")
        dapt_count += 1
        kept_paths.append(str(d.resolve()))
        if txt_path:
            picked_txt_files += 1

        # SFT（能抽到文号+日期才写）
        rec = make_sft_record(text, max_input_chars=args.max_input_chars)
        if rec:
            sft_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sft_count += 1

    dapt_out.close()
    sft_out.close()
    Path(filelist_path).write_text("\n".join(kept_paths), encoding="utf-8")

    print(f"[DONE] 候选目录总数：{len(doc_dirs)}")
    print(f"[SAMP] 实际抽样目录数：{len(sample_dirs)}（从中成功读取 txt 的目录：{picked_txt_files}）")
    print(f"[DAPT] 写入样本：{dapt_count} 行 → {dapt_path}")
    print(f"[SFT ] 写入样本：{sft_count} 行（仅包含能解析到文号+日期的样本） → {sft_path}")
    print(f"[LIST] 抽样清单：{filelist_path}")

if __name__ == "__main__":
    main()
# 统计有多少篇（先检查数据完整性）
#python sample_govdoc_cn.py --root C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN --check

# 抽 300 篇并导出 DAPT + SFT 样本
#python sample_govdoc_cn.py --root C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN\GovDoc-CN --out_dir C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN_300 --n 300
