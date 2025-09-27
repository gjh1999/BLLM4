from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = r"C:\Users\1\PycharmProjects\BLLM4\qwen0.5b_lora"

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter_path)

# prompt = "指令：从下列公文中提取发文字号和成文日期，以JSON输出。\n输入：国务院办公厅关于2024年数字经济发展的通知，文号：国办发〔2024〕10号，成文日期2024年9月27日。\n输出："
prompt = "指令：写一个国务院办公厅关于2024年数字经济发展的通知，以JSON输出。"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
