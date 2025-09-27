import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
# 用所有数据集之后的微调之后的模型推理脚本  公文生成的任务
def build_prompt(subject=None, issuer=None, date=None, extra=None, raw_prompt=None):
    """
    训练时我们用的是：
    指令：请根据以下要素撰写一份正式的政府公文。
    输入：主题：…；落款：…；日期：…（可带额外要求）
    输出：
    """
    if raw_prompt:  # 你直接给完整提示
        return raw_prompt

    parts = []
    if subject: parts.append(f"主题：{subject}")
    if issuer:  parts.append(f"落款：{issuer}")
    if date:    parts.append(f"日期：{date}")
    if extra:   parts.append(f"其他要求：{extra}")
    input_line = "；".join(parts) if parts else "（无）"

    prompt = (
        "指令：请根据以下要素撰写一份正式的政府公文。\n"
        f"输入：{input_line}\n"
        "输出："
    )
    return prompt

def load_model_and_tokenizer(base, adapter, quant, dtype_str):
    # 分词器
    tok = AutoTokenizer.from_pretrained(base, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 精度/量化
    device_map = "auto"
    model_kwargs = {"device_map": device_map, "trust_remote_code": True}

    if quant == "4bit":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        model_kwargs["quantization_config"] = bnb
    elif quant == "8bit":
        bnb = BitsAndBytesConfig(load_in_8bit=True)
        model_kwargs["quantization_config"] = bnb
    else:
        # fp16 / bf16 / fp32
        if dtype_str == "fp16":
            model_kwargs["torch_dtype"] = torch.float16
        elif dtype_str == "bf16":
            model_kwargs["torch_dtype"] = torch.bfloat16

    base_model = AutoModelForCausalLM.from_pretrained(base, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, adapter, device_map=device_map)
    return model, tok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct", help="基座模型")
    ap.add_argument("--adapter", required=True, help="LoRA 适配器目录（微调输出目录）")
    ap.add_argument("--subject", help="主题")
    ap.add_argument("--issuer", help="落款单位")
    ap.add_argument("--date", help="成文日期，如 2025年9月1日 或 2025-09-01")
    ap.add_argument("--extra", help="额外要求（字数、语气、包含要点等）")
    ap.add_argument("--prompt", help="自定义完整提示；如果提供，则忽略 subject/issuer/date/extra")
    ap.add_argument("--quant", choices=["4bit","8bit","none"], default="4bit", help="加载精度（默认4bit）")
    ap.add_argument("--dtype", choices=["fp16","bf16","fp32"], default="fp16", help="当 quant=none 时的精度")
    ap.add_argument("--max-new-tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--output-file", help="将结果写入文件")
    args = ap.parse_args()

    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # 1) 组装提示
    prompt = build_prompt(
        subject=args.subject,
        issuer=args.issuer,
        date=args.date,
        extra=args.extra,
        raw_prompt=args.prompt
    )

    # 2) 加载模型
    model, tok = load_model_and_tokenizer(args.base, args.adapter, args.quant, args.dtype)
    model.eval()

    # 3) 生成
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=tok.eos_token_id
        )
    text = tok.decode(output_ids[0], skip_special_tokens=True)

    # 4) 只取“输出：”之后的内容，避免把提示一起打印出来
    if "输出：" in text:
        result = text.split("输出：", 1)[-1].strip()
    else:
        result = text.strip()

    print("\n====== 生成结果 ======\n")
    print(result)

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\n已保存到：{args.output_file}")

if __name__ == "__main__":
    main()

  #  python infer_qwen_write.py --adapter C:\Users\1\PycharmProjects\BLLM4\qwen_write_lora --subject "关于中小学秋季开学安全检查"  --issuer "市教育局"  --date "2025年9月1日" --extra "正文分三部分：总体要求、重点任务、工作要求；语气正式；控制在1200字以内" --max-new-tokens 800 --temperature 0.7


