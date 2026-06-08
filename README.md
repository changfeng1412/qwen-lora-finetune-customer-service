# 基于 Qwen-7B + LoRA 电商客服领域模型微调

## 项目简介
本项目基于 **Qwen-7B-Chat** 开源大模型，使用 **LoRA 低秩适配** 方案完成电商客服领域轻量化微调，相比全量微调大幅降低硬件资源消耗。完成数据集处理、模型训练、超参调优、模型量化与推理测试，最终得到适配电商对话场景的专属智能客服模型，可直接落地线上实时客服场景。

## 技术栈
- 编程语言：Python 3.9 ~ 3.11
- 核心框架：`Transformers`、`PEFT`（LoRA）、`Bitsandbytes`（模型量化）
- 数据集处理：`Datasets`
- 深度学习：`PyTorch`、`Accelerate`
- 功能：轻量化微调、4/8bit 量化、推理加速、领域适配

## 完整目录结构
```
qwen_lora_ec_finetune/
├── data/                  # 电商客服对话数据集（存放json/txt数据集）
├── qwen-7b-chat/          # 预训练Qwen-7B-Chat模型（同项目一，可共用）
├── output_lora/           # LoRA微调权重输出目录（自动生成）
├── lora_finetune.py       # 训练、微调、量化、推理主代码
├── inference_only.py      # 仅加载LoRA权重做纯推理（上线使用）
└── requirements.txt       # 项目依赖清单
```

### 依赖安装
#### requirements.txt
```txt
torch==2.3.0
transformers==4.41.2
accelerate==0.31.0
peft==0.11.1
bitsandbytes==0.43.1
datasets==2.19.0
numpy==1.26.4
```

## 数据集说明
### 数据格式
采用**指令-输出**对话格式，模拟电商客服问答，示例：
```json
[
  {"instruction": "请问商品可以退换货吗？", "output": "亲，本店支持7天无理由退换货哦~"},
  {"instruction": "下单后多久发货？", "output": "我们一般24小时内安排发货，快递3-5天送达~"},
  {"instruction": "怎么申请退款？", "output": "您可以进入订单详情页，点击申请退款，审核通过后原路返回哦。"}
]
```
将数据集文件（如 `ec_data.json`）放入 `data/` 目录。


## 运行步骤
### 1. 前置准备
1. 把 `qwen-7b-chat` 基础模型放入项目根目录；
2. 在 `data` 文件夹新建 `ec_data.json`，写入电商对话数据集；
3. 执行依赖安装：
   ```bash
   pip install -r requirements.txt
   ```

### 2. 执行模型训练（首次运行必做）
```bash
python lora_finetune.py
```
执行流程：
1. 加载数据集 → 数据预处理
2. 4bit加载Qwen基础模型，注入LoRA
3. 启动训练，每轮epoch自动保存LoRA权重到 `output_lora`
4. 训练结束自动执行批量推理测试

### 3. 纯推理运行（上线/二次测试）
1. 修改 `inference_only.py` 中 `LORA_WEIGHT_PATH` 为训练产出的 `checkpoint` 路径；
2. 运行：
   ```bash
   python inference_only.py
   ```
3. 控制台输入问题，测试电商客服效果。

## 核心流程说明
1. **数据集处理**：读取JSON对话数据，拼接固定对话模板并分词；
2. **4bit量化加载**：将Qwen基础模型以4bit形式加载，大幅降低显存占用；
3. **LoRA轻量化微调**：仅训练少量低秩矩阵参数，不改动原模型权重，训练成本低；
4. **模型保存**：只保存LoRA增量权重；
5. **领域推理**：结合基础模型+LoRA权重，输出符合电商话术的回答。

## 常见问题
1. **显存溢出 OOM**\
   降低 `per_device_train_batch_size`；\
   开启 `load_in_4bit`（代码已默认开启）。

2. **模型加载报错 trust_remote_code**\
   确认 `transformers` 版本 ≥ 4.32.0，代码已开启对应参数。

3. **训练后回答效果差**\
   扩充数据集量级、丰富对话场景；\
   调整 `learning_rate`、`epoch`、LoRA 的 `r` 参数。

4. **找不到LoRA权重**\
   训练完成后进入 `output_lora`，选择最新的 `checkpoint-*` 文件夹填入推理代码。
