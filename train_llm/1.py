# =============================================================================
# LoRA 微调最小示例（全流程讲解版）
# =============================================================================
#
# 这个脚本做的事情，用一句话概括：
#   "加载一个 8B 的大模型 -> 用 4bit 量化省显存 -> 套上 LoRA（只训练极少参数）
#    -> 跑一步因果语言建模训练 -> 只保存 LoRA 那一小部分权重"
#
# 完整流程拆开看有 6 步：
#   1. 加载分词器（tokenizer）：把文字变成数字 id
#   2. 用 4bit 量化加载大模型：省显存，否则 8B 模型 fp16 也要约 16GB 显存
#   3. 给模型套 LoRA：冻结原权重，只在旁边挂几个很小的低秩矩阵
#   4. 准备训练数据：一句话，构造输入和标签
#   5. 前向 + 反向 + 更新：跑一步训练
#   6. 只保存 LoRA 权重：文件很小，方便分享和切换
#
# 提示：如果你没有 8B 模型的权重文件，可以把第 31 行的 model_path 换成
#       一个 HuggingFace 上更小的模型，或用 LlamaConfig 从零初始化练手，
#       脚本其余部分不变。

import os
# 指定只用编号为 "1" 的 GPU。
# 多卡机器上，如果 0 号卡被别的进程占用，可以用这行切到空闲卡。
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# peft 库：专门做参数高效微调（Parameter-Efficient Fine-Tuning），LoRA 就在里面
from peft import TaskType, LoraConfig, get_peft_model
# transformers 库：加载模型、分词器、量化配置
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# ---------------------------------------------------------------------------
# 第 1 步：加载分词器（Tokenizer）
# ---------------------------------------------------------------------------
# 分词器的作用：把人类文字 <-> 模型能读的数字 id 互相转换。
# 例如 "今天" 可能被切成 [123, 456] 这样的一串整数。
# from_pretrained 会去本地目录或 HuggingFace 下载对应的分词器配置。
model_path = 'llama3/Meta-Llama-3.1-8B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path)

# ---------------------------------------------------------------------------
# 第 2 步：配置 4bit 量化，省显存
# ---------------------------------------------------------------------------
# 一个 8B 参数的模型：
#   - 用 fp32（32bit）存权重约 32GB，普通单卡根本放不下
#   - 用 fp16/bf16（16bit）存约 16GB
#   - 用 4bit 量化存约 4GB，显存需求大幅下降，可以在消费级显卡上跑
#
# 量化的本质：把每个权重从 16bit 压缩到 4bit（相当于用更少的位数近似表示同一个数）。
# 下面这几项的含义：
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # 总开关：用 4bit 加载权重
    bnb_4bit_use_double_quant=True,         # 双重量化：对量化本身再压缩一次，进一步省显存
    bnb_4bit_quant_type="nf4",              # 用 NF4（NormalFloat4）格式，效果通常比普通 4bit 好
    bnb_4bit_compute_dtype=torch.bfloat16   # 实际计算时把 4bit 反量化回 bf16 再算，保证精度
)

# 加载模型。几个参数说明：
model = AutoModelForCausalLM.from_pretrained(
    model_path,                        # 模型路径或 HuggingFace 上的模型名
    low_cpu_mem_usage=True,            # 加载时先放 CPU，减少加载瞬间的内存峰值
    quantization_config=bnb_config     # 把上面定义好的 4bit 量化配置用上
)

# ---------------------------------------------------------------------------
# 第 3 步：套 LoRA（核心！）
# ---------------------------------------------------------------------------
# LoRA 的思想：大模型权重已经很强了，微调时没必要全量更新。
# 做法是——冻结所有原有权重（不更新），只在某些线性层旁边 "挂" 两个很小的矩阵 A 和 B，
# 训练时只更新 A、B。矩阵相乘 A×B 得到一个低秩增量，加到原输出上。
# 因为 A、B 很小（参数占比通常不到 1%），所以显存和时间都大幅下降。
#
# 举例：原线性层是 4096×4096 ≈ 1677 万个参数。
#       LoRA 用 r=8，A 是 4096×8、B 是 8×4096，总共才 6.5 万个参数，差了几百倍。
peft_config = LoraConfig(
        r=8,                 # 低秩矩阵的秩 r：越大表达能力越强，但参数越多、训练越慢
        target_modules=[     # 要挂 LoRA 的目标模块列表：这里选了注意力 + FFN 的全部线性层
                        "q_proj",   # 注意力里的 Q 投影层（Query）
                        "v_proj",   # V 投影层（Value）
                        "k_proj",   # K 投影层（Key）
                        "o_proj",   # 注意力输出投影层（Output）
                        "gate_proj",# FFN 里的门控层
                        "down_proj",# FFN 里的下采样层
                        "up_proj"   # FFN 里的上采样层
                        ],
        task_type=TaskType.CAUSAL_LM,  # 任务类型：因果语言建模（Causal Language Model）
        lora_alpha=16,       # 缩放系数，实际生效的缩放是 alpha / r（这里=2）
        lora_dropout=0.05    # LoRA 层的 dropout，防止过拟合
    )
# get_peft_model：把普通模型包装成 PEFT 模型，自动冻结原权重、注入 LoRA 层
model = get_peft_model(model, peft_config)
# 打印可训练参数占比：可以看到只有不到 1% 的参数在训练，其余全部冻结
model.print_trainable_parameters()

# ---------------------------------------------------------------------------
# 第 4 步：准备训练数据（一句话）
# ---------------------------------------------------------------------------
model.to("cuda")   # 把模型搬到 GPU 上
# AdamW 优化器：负责更新参数。传入 model.parameters()，
# 但因为 LoRA 只把 A、B 设为可训练，所以优化器实际只会更新这些参数。
optimizer = torch.optim.AdamW(model.parameters())

text = "今天天气不错。"
# 分词：把文字转成数字。return_tensors="pt" 返回 PyTorch 张量（不是 list）
input = tokenizer(text, return_tensors="pt")
# 把输入张量从 CPU 搬到 GPU（模型在 GPU 上，输入也要在同一设备）
input = {k: v.to("cuda") for k, v in input.items()}

# 因果语言建模（Causal LM）的做法：让模型"根据前面的 token 预测下一个 token"。
# 所以标签 labels 直接等于输入 input_ids 本身——每个位置都要预测它自己后面的那个词。
input["labels"] = input["input_ids"].clone()

# ---------------------------------------------------------------------------
# 第 5 步：跑一步训练
# ---------------------------------------------------------------------------
output = model(**input)  # 前向传播：把输入喂给模型，得到输出（含 loss）

loss = output.loss      # 取出损失值。loss 越大说明预测越不准
loss.backward()         # 反向传播：根据 loss 算出每个可训练参数的梯度
optimizer.step()        # 用梯度更新一步参数（这里是 LoRA 的 A、B 矩阵）
optimizer.zero_grad()   # 清空梯度，避免累积到下一步

# ---------------------------------------------------------------------------
# 第 6 步：只保存 LoRA 权重
# ---------------------------------------------------------------------------
# LoRA 权重很小（几十 MB 级别），而整个 8B 模型要大几十 GB。
# 所以只需保存 LoRA 部分。以后使用时：
#   先加载原基座模型，再用 PeftModel.from_pretrained 把这份 LoRA 权重挂回去即可。
model.save_pretrained("output_dir")
