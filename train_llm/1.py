# LoRA 微调最小示例：加载模型 -> 套 LoRA -> 跑一步训练 -> 只保存 LoRA 权重

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # 指定 GPU 编号

from peft import TaskType, LoraConfig, get_peft_model      # 参数高效微调库，LoRA 在这里
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 第 1 步：加载分词器（文字 <-> 数字 id）
model_path = 'Qwen/Qwen3-1.7B'
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)   # 只看本地缓存

# 第 2 步：按 bf16 加载模型（省一半显存，3090 原生支持）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,          # 直接按 bf16 读权重
    local_files_only=True,         # 只看本地缓存
)

# 第 3 步：套 LoRA——冻结原权重，只在旁边挂很小的矩阵 A、B 来训练
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,   # 因果语言建模
    target_modules="all-linear",    # 自动挂所有线性层
    r=8,                           # 低秩矩阵的秩
    lora_alpha=16,                 # 缩放系数 = 2×r
    lora_dropout=0.05,             # 防过拟合
)
model = get_peft_model(model, peft_config)   # 自动冻结原权重、注入 LoRA 层
model.print_trainable_parameters()           # 可训练参数占比（不到 1%）

# 第 4 步：准备训练数据（一句话）
model.to("cuda")                            # 模型搬到 GPU
optimizer = torch.optim.AdamW(model.parameters())   # 只更新可训练的 A、B

text = "今天天气不错。"
input = tokenizer(text, return_tensors="pt").to("cuda")   # 输入和模型同设备
input["labels"] = input["input_ids"].clone()              # 预测下一个 token，标签=输入本身

# 第 5 步：跑一步训练
output = model(**input)    # 前向传播
loss = output.loss         # 损失值
loss.backward()            # 反向传播，算梯度
optimizer.step()           # 更新一步 A、B
optimizer.zero_grad()      # 清空梯度

# 第 6 步：只保存 LoRA 权重（几十 MB，用 PeftModel.from_pretrained 挂回基座模型）
model.save_pretrained("output_dir")
