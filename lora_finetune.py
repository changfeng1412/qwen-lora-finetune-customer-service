import torch
import json
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model

# ===================== 全局配置 =====================
# 基础模型路径
BASE_MODEL_PATH = "./qwen-7b-chat"
# 数据集路径
DATA_PATH = "./data/ec_data.json"
# LoRA权重输出目录
OUTPUT_DIR = "./output_lora"

# 4bit量化配置（降低显存占用）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA 超参配置
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# ===================== 1. 加载并处理数据集 =====================
def load_dataset(data_file):
    """加载电商客服对话数据集"""
    with open(data_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    dataset = Dataset.from_list(raw_data)
    return dataset

def preprocess_fn(sample, tokenizer):
    """数据格式化 + 分词"""
    # 拼接对话prompt
    prompt = f"用户：{sample['instruction']}\n客服：{sample['output']}"
    inputs = tokenizer(
        prompt,
        truncation=True,
        max_length=512,
        padding="max_length"
    )
    # 自回归模型 label 与 input_ids 一致
    inputs["labels"] = inputs["input_ids"].copy()
    return inputs

# ===================== 2. 模型加载与LoRA注入 =====================
def load_model_and_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    # 注入LoRA
    model = get_peft_model(model, lora_config)
    # 打印可训练参数占比
    model.print_trainable_parameters()
    return model, tokenizer

# ===================== 3. 模型推理函数 =====================
def predict(model, tokenizer, question):
    """电商客服问答推理"""
    prompt = f"用户：{question}\n客服："
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.4,
        top_p=0.9,
        do_sample=True
    )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return res

# ===================== 主执行流程 =====================
if __name__ == "__main__":
    # 1. 加载数据集
    print("加载数据集...")
    raw_dataset = load_dataset(DATA_PATH)

    # 2. 加载模型&分词器
    print("加载基础模型与LoRA配置...")
    model, tokenizer = load_model_and_tokenizer(BASE_MODEL_PATH)

    # 3. 数据集预处理
    train_dataset = raw_dataset.map(
        lambda x: preprocess_fn(x, tokenizer),
        batched=False
    )

    # 4. 训练参数配置
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        num_train_epochs=3,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        optim="paged_adamw_8bit",
        report_to="none"
    )

    # 5. 启动训练
    print("开始LoRA微调训练...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset
    )
    trainer.train()
    print("训练完成，LoRA权重已保存至", OUTPUT_DIR)

    # 6. 训练后推理测试
    print("\n===== 电商客服推理测试 =====")
    test_questions = [
        "可以开发票吗？",
        "商品有质保吗？",
        "快递不到偏远地区怎么办？"
    ]
    for q in test_questions:
        ans = predict(model, tokenizer, q)
        print(f"问题：{q}")
        print(f"回答：{ans}\n")