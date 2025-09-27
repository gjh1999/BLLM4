import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# ========= 配置 =========
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"   # 5090 到手后可换成 7B/14B
DATA_PATH  = r"C:\Users\1\Downloads\sft_govdoc_write.jsonl"
OUTPUT_DIR = r"C:\Users\1\PycharmProjects\BLLM4\qwen_write_lora"

print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ========= QLoRA（4bit 量化） =========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    # 3050 用 float16 更稳；A100/5090 可用 bfloat16
    bnb_4bit_compute_dtype=torch.float16
)

# ========= LoRA =========
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# ========= 分词器 =========
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
# 没有 pad_token 的模型用 eos 兜底，防止 DataCollator 报错
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ========= 数据集 =========
raw_ds = load_dataset("json", data_files=DATA_PATH, split="train")

# 将一条样本转成训练字符串（必须返回 str，而不是 list）
def formatting_prompts_func(example: dict) -> str:
    inst = example.get("instruction", "")
    inp  = example.get("input", "")
    out  = example.get("output", "")
    if inp:
        return f"指令：{inst}\n输入：{inp}\n输出：{out}"
    else:
        return f"指令：{inst}\n输出：{out}"

# ========= 训练参数（SFTConfig for trl 0.23） =========
# 注意：通过 model_init_kwargs 把 4bit 量化与 device_map 传进去
args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,      # 3050 建议 1；5090 可改 4~8
    gradient_accumulation_steps=8,      # 等效大 batch
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    fp16=torch.cuda.is_available(),     # 3050 用 fp16
    bf16=False,
    packing=False,
    model_init_kwargs={
        "quantization_config": bnb_config,
        "device_map": "auto",
        "trust_remote_code": True,
    },
    # 若你的模型（如 Qwen2.5 某些版本）需要指定聊天模板的 EOS，可在此设置：
    # eos_token="<|im_end|>",
)

# ========= 构建 Trainer（trl 0.23 正确写法） =========
trainer = SFTTrainer(
    model=MODEL_NAME,                   # 让 TRL 按 args.model_init_kwargs 加载
    args=args,
    train_dataset=raw_ds,
    peft_config=peft_config,
    processing_class=tokenizer,         # ✅ 取代 tokenizer=...
    formatting_func=formatting_prompts_func,  # ✅ 必须是 str 返回
)

print(">> Start training...")
trainer.train()

# ========= 保存 LoRA 适配器 =========
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"[DONE] 模型已保存到 {OUTPUT_DIR}")
