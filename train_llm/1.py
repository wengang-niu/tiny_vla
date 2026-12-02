import torch                                           # PyTorch 主库
from transformers import AutoModelForCausalLM, AutoTokenizer  # 自动加载模型 / 分词器

model_path = "meta-llm/Meta-Llama-3.1-8B-Instruct"    # 模型名（gated，需先 hf login 授权）
tokenizer = AutoTokenizer.from_pretrained(model_path)  # 加载分词器：文字 ↔ token id
model = AutoModelForCausalLM.from_pretrained(         # 加载因果语言模型
    model_path,                                       # 要下载/加载的模型
    torch_dtype=torch.bfloat16,                       # bf16 半精度：省显存、更快
)
model.to("cuda")                                      # 把模型搬到 GPU

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)  # Adam 优化器，lr=学习率

texts = ["今天天气不错", "深度学习很有趣", "大语言模型从零实现"]  # 训练文本（真实训练应是海量数据）
model.train()                                         # 切到训练模式（启用 dropout 等）

for step, text in enumerate(texts):                   # 逐条文本迭代
    inputs = tokenizer(text, return_tensors="pt")     # 文字转张量字典（含 input_ids）
    inputs = {k: v.to("cuda") for k, v in inputs.items()}  # 把每个张量搬到 GPU

    output = model(**inputs, labels=inputs["input_ids"])  # 前向；传 labels 才会算 loss
    loss = output.loss                                # 取出交叉熵损失

    optimizer.zero_grad()                             # ① 清空上一次的梯度
    loss.backward()                                   # ② 反向传播：算每个参数的梯度
    optimizer.step()                                  # ③ 用梯度更新参数

    print(f"step {step}: loss = {loss.item():.4f}")   # 打印当前步损失

model.save_pretrained("output_dir")                   # 保存模型权重
tokenizer.save_pretrained("output_dir")               # 保存分词器（和模型放一起）
