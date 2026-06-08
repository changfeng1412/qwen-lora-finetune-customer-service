import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ===================== 配置 =====================
BASE_MODEL_PATH = "./qwen-7b-chat"
LORA_WEIGHT_PATH = "./output_lora/checkpoint-xxx"  # 替换为实际checkpoint目录

# 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

def load_infer_model():
    """加载基础模型 + 外部LoRA权重"""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    # 加载LoRA微调权重
    lora_model = PeftModel.from_pretrained(base_model, LORA_WEIGHT_PATH)
    return lora_model, tokenizer

def chat(model, tokenizer, question):
    prompt = f"用户：{question}\n客服："
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.4
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    print("加载模型中...")
    model, tokenizer = load_infer_model()
    print("模型加载完成，开始对话（输入 q 退出）\n")

    while True:
        q = input("请输入问题：")
        if q.lower() == "q":
            break
        print("客服：", chat(model, tokenizer, q), "\n")