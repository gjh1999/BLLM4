import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
    DataCollatorForLanguageModeling, BitsAndBytesConfig, Trainer
)
from peft import LoraConfig, get_peft_model
# 这个是提取公文时间和标题的微调脚本
# ========= 路径配置 =========
MODEL_ID  = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_FILE = r"C:\Users\1\Downloads\GovDoc-CN\GovDoc-CN_300\sft_info_extract.jsonl"
OUT_DIR   = r"C:\Users\1\PycharmProjects\BLLM4\qwen0.5b_lora"

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM(MB):", torch.cuda.get_device_properties(0).total_memory // (1024**2))

# ========= 量化/精度 =========
# 3050 建议 8bit；若 bitsandbytes 不可用，可改成 dtype=torch.float16
bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    quantization_config=bnb_cfg,
    trust_remote_code=True
)

# ========= 挂 LoRA =========
peft_cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj"]
)
model = get_peft_model(model, peft_cfg)

# ========= 数据集格式化 =========
ds = load_dataset("json", data_files=DATA_FILE, split="train")

def fmt(ex):
    return {"text": f"指令：{ex['instruction']}\n输入：{ex.get('input','')}\n输出：{ex['output']}"}

ds = ds.map(fmt)

def tok_fn(ex):
    return tok(ex["text"], truncation=True, max_length=1024)

tok_ds = ds.map(tok_fn, batched=True, remove_columns=ds.column_names)
dc = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

# ========= 训练参数 =========
args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=3,
    logging_steps=5,
    save_steps=50,
    save_total_limit=2,
    fp16=True
)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=dc,
    train_dataset=tok_ds
)

trainer.train()
trainer.save_model(OUT_DIR)
print("done:", OUT_DIR)
