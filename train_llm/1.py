import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "Qwen/Qwen3-1.7B"                         # 非 gated，无需登录
tokenizer = AutoTokenizer.from_pretrained(model_path)  # 分词器
model = AutoModelForCausalLM.from_pretrained(         # 因果语言模型
    model_path,
    torch_dtype=torch.bfloat16,                       # bf16 半精度省显存
)
model.to("cuda")                                      # 搬到 GPU

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)  # Adam 优化器

texts = ["今天天气不错", "深度学习很有趣", "大语言模型从零实现"]
model.train()                                         # 训练模式

for step, text in enumerate(texts):
    inputs = tokenizer(text, return_tensors="pt")     # 文字转张量
    inputs = {k: v.to("cuda") for k, v in inputs.items()}  # 搬到 GPU

    output = model(**inputs, labels=inputs["input_ids"])  # 传 labels 才会算 loss
    loss = output.loss

    optimizer.zero_grad()                             # ① 清梯度
    loss.backward()                                   # ② 反向传播
    optimizer.step()                                  # ③ 更新参数

    print(f"step {step}: loss = {loss.item():.4f}")

model.save_pretrained("output_dir")                   # 存权重
tokenizer.save_pretrained("output_dir")               # 存分词器
