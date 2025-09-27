from pathlib import Path

root = Path(r"C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN\GovDoc-CN")
cnt = 0
for d in root.iterdir():
    if d.is_dir():
        for fname in ["1_a.txt", "1.txt"]:
            f = d / fname
            if f.exists():
                print("[HIT]", f)
                cnt += 1
                break
print("共找到文档目录：", cnt)