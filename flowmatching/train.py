"""Flow Matching 训练入口（支持定期保存 checkpoint 与自动续训）。

用法示例：
    python train.py --save-every-steps 1000 --keep-last-n 5   # 每 1000 步保存，只留最近 5 个
    python train.py --data-root ./my_images                    # 用本地图片目录，跳过下载

启动时会自动查找 ./flowmatch_checkpoints 下最新的 checkpoint 并继续训练；
想从头训练时，删掉该目录里的 checkpoint 文件即可。
"""

import argparse
import glob
import os
import re
import shutil

import kagglehub
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data import CelebADataset
from model import EnhancedUNet
from sampling import sample_flow, save_samples


def parse_args():
    """解析命令行参数：只暴露与「保存 / 续训」直接相关的开关，其余超参在 main() 里配置。"""
    parser = argparse.ArgumentParser(description="Flow Matching 训练（支持定期保存与自动续训）")
    parser.add_argument("--save-every-steps", type=int, default=1000,
                        help="每多少个 global step 保存一次 checkpoint（默认 1000）")
    parser.add_argument("--keep-last-n", type=int, default=5,
                        help="只保留最近 N 个 checkpoint，旧的自动删除；<=0 表示不清理（默认 5）")
    parser.add_argument("--data-root", type=str, default=None,
                        help="本地图片目录；不指定则用 kagglehub 下载 CelebA")
    return parser.parse_args()


def find_latest_checkpoint(save_dir):
    """在 save_dir 里找最新的 checkpoint 文件路径，找不到返回 None。

    新格式 flowmatch_ckpt_step_{step:07d}.pt 按 step 取最大；
    若没有则回退到旧格式 flowmatch_ckpt_epoch_{epoch:03d}.pt 取 epoch 最大。
    （按文件名里的数字排序，而不是修改时间：结果确定、速度快，不受文件拷贝影响。）
    """
    step_ckpts, epoch_ckpts = [], []
    for name in os.listdir(save_dir):
        m = re.match(r"flowmatch_ckpt_step_(\d+)\.pt$", name)
        if m:
            step_ckpts.append((int(m.group(1)), name))
            continue
        m = re.match(r"flowmatch_ckpt_epoch_(\d+)\.pt$", name)
        if m:
            epoch_ckpts.append((int(m.group(1)), name))
    if step_ckpts:
        return os.path.join(save_dir, max(step_ckpts)[1])
    if epoch_ckpts:
        return os.path.join(save_dir, max(epoch_ckpts)[1])
    return None


def cleanup_checkpoints(save_dir, keep_last_n):
    """滚动清理：只保留最近 keep_last_n 个 checkpoint，删掉更旧的。

    只匹配 flowmatch_ckpt*.pt（本训练产出的权重），
    同目录下的 sample_epoch_*.png 采样图不会被误删。
    旧格式 epoch 命名的文件视为「最旧」，会被优先清掉。
    """
    # 先清掉中断时可能残留的临时文件（保存用「写临时文件 + 原子替换」，见 save_checkpoint）
    for name in os.listdir(save_dir):
        if name.startswith("flowmatch_ckpt_") and name.endswith(".pt.tmp"):
            os.remove(os.path.join(save_dir, name))

    if keep_last_n <= 0:
        return  # <=0 表示不清理
    items = []  # (排序键, 文件名)，排序键让旧格式排在所有新格式之前
    for name in os.listdir(save_dir):
        m = re.match(r"flowmatch_ckpt_step_(\d+)\.pt$", name)
        if m:
            items.append(((1, int(m.group(1))), name))
            continue
        m = re.match(r"flowmatch_ckpt_epoch_(\d+)\.pt$", name)
        if m:
            items.append(((0, int(m.group(1))), name))
    items.sort()  # 旧 → 新
    for _, name in items[:-keep_last_n]:
        path = os.path.join(save_dir, name)
        os.remove(path)
        print(f"[removed old checkpoint] {path}")


def save_checkpoint(model, optimizer, global_step, epoch, save_dir, keep_last_n):
    """保存训练状态到 save_dir，并滚动清理只保留最近 keep_last_n 个。

    epoch 记录「保存时正在训练的 epoch」：续训时会把这一 epoch 的数据从头再过一遍
    （不跳号、不丢整轮数据）。刻意不保存随机数状态，续训后的数据打乱顺序
    与不中断跑完略有不同，对训练效果影响可忽略，教学代码从简。
    """
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
    }
    ckpt_path = os.path.join(save_dir, f"flowmatch_ckpt_step_{global_step:07d}.pt")
    # 先写临时文件再原子替换：避免训练中断时留下「写了一半」的损坏 checkpoint，
    # 否则续训会选中这个坏文件导致 torch.load 失败。
    tmp_path = ckpt_path + ".tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, ckpt_path)
    print(f"[saved checkpoint] {ckpt_path}")
    cleanup_checkpoints(save_dir, keep_last_n)


def load_checkpoint(ckpt_path, model, optimizer, device):
    """从 checkpoint 恢复模型与优化器状态，返回 (global_step, epoch)。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # 文件由本脚本保存，可信；显式 weights_only=False 兼容 torch>=2.6
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["global_step"], ckpt["epoch"]


def main():
    args = parse_args()

    # ---------------- 用户配置 ----------------
    # 数据集：指定 --data-root 用本地目录；否则用默认目录 ./data/celeba，
    # 里面已有图片就直接复用，没有才走 kagglehub 下载（避免重复下载、也避免因目录非空报错）。
    if args.data_root:
        data_root = args.data_root
    else:
        data_root = "./data/celeba"
        if not glob.glob(os.path.join(data_root, "**", "*.jpg"), recursive=True):
            if os.path.isdir(data_root):
                shutil.rmtree(data_root)  # 清掉残留（如只有 csv），否则 kagglehub 会报「目录非空」
            data_root = kagglehub.dataset_download("jessicali9530/celeba-dataset", output_dir=data_root)
    print("Path to dataset files:", data_root)

    save_dir = "./flowmatch_checkpoints"                 # 模型权重 / 采样图的保存目录
    os.makedirs(save_dir, exist_ok=True)
    batch_size = 16         # 每批样本数
    lr = 1e-4                # 学习率
    num_epochs = 100         # 训练轮数
    image_size = 104         # 图像缩放到 104x104
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 有 GPU 用 GPU
    num_workers = 4          # 数据加载的并行进程数
    pin_memory = True        # 锁页内存，加速数据搬运到 GPU
    sample_every = 1         # 每隔多少个 epoch 采样一次生成图像
    num_sample_images = 9    # 每次采样生成的图像数量
    base_ch = 128            # UNet 基础通道数
    flow_steps = 200         # 采样时的积分步数（步数越多越精确，越慢）

    # ---------------- 数据 ----------------
    transform = transforms.Compose([
        transforms.Resize(image_size),      # 缩放到指定尺寸
        transforms.CenterCrop(image_size),  # 中心裁剪成正方形
        transforms.ToTensor(),              # 转为 Tensor，值域 [0,1]
    ])

    dataset = CelebADataset(root=data_root, transform=transform) #数据集
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=pin_memory) #数据加载

    # ---------------- 准备模型、优化器 ----------------
    model = EnhancedUNet(in_ch=3, base_ch=base_ch, time_emb_dim=512, num_res_blocks=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    mse = nn.MSELoss()  # 损失函数：预测速度场与真实速度场的 MSE

    # ---------------- 续训：自动恢复最新的 checkpoint ----------------
    # 恢复模型、优化器、global_step、epoch，从上次中断的位置继续训练。
    # 想从头训练时，删掉 save_dir 里的 checkpoint 文件即可。
    global_step = 0    # 全局步数（跨 epoch）
    start_epoch = 0
    ckpt_path = find_latest_checkpoint(save_dir)
    if ckpt_path is not None:
        global_step, start_epoch = load_checkpoint(ckpt_path, model, optimizer, device)
        print(f"[resume] 从 {ckpt_path} 恢复训练（epoch={start_epoch}, global_step={global_step}）")
    else:
        print("[resume] 未找到 checkpoint，从头开始训练")

    # ---------------- 训练循环 ----------------
    print("Starting training... device:", device)
    total_loss = 0.0   # 累计损失，用于统计平均
    step_count = 0     # 累计步数，用于统计平均
    for epoch in range(start_epoch, num_epochs):
        for z in loader:
            z = z.to(device)  # 真实图像 x_1：(B,3,H,W)，值域 [-1,1]
            B = z.shape[0]  # 批次大小 B（取第 0 维）

            # 采样初始噪声 x_0 ~ N(0,1)
            x_0 = torch.randn_like(z)  # 初始噪声：(B,3,H,W)，每个标量独立 ~ N(0,1)

            # 采样时间 t ~ Uniform(0,1)
            t = torch.rand(B, device=device, dtype=torch.float32)  # 时间：(B,)，每张图一个 t ~ U(0,1)

            # 构造插值点 x_t = t*z + (1-t)*x_0（Flow Matching 的直线路径）
            t_broadcast = t.view(B, 1, 1, 1)  # (B,) → (B,1,1,1)，为广播做准备
            x_t = t_broadcast * z + (1.0 - t_broadcast) * x_0  # 插值点：(B,3,H,W)

            # 真实速度场 u_target = d(x_t)/dt = z - x_0（对直线路径求导）
            u_target = (z - x_0).detach()  # 真实速度场：(B,3,H,W)

            optimizer.zero_grad()

            pred = model(x_t, t)  # 预测速度场：(B,3,H,W)，t 输入形状 (B,)
            loss = mse(pred, u_target)  # pred 与 u_target 形状一致 (B,3,H,W)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪，防止梯度爆炸
            optimizer.step()
            total_loss += loss.item()
            step_count += 1
            global_step += 1

            if global_step % 500 == 0:
                avg_loss = total_loss / step_count
                print(f"Epoch {epoch:03d} Step {global_step:06d} Average Loss: {avg_loss:.6f}")
                total_loss = 0.0
                step_count = 0

            # 每 save_every_steps 步保存一次 checkpoint（替代原「每个 epoch 保存」）
            if global_step % args.save_every_steps == 0:
                save_checkpoint(model, optimizer, global_step, epoch, save_dir, args.keep_last_n)

        # 每个采样周期生成一批图像并保存
        # （续训重跑被中断的 epoch 时，同名采样图会被覆盖，属预期行为）
        if epoch % sample_every == 0:
            samples = sample_flow(model, n_samples=num_sample_images, steps=flow_steps,
                                  image_size=image_size, device=device)
            save_samples(samples, epoch, save_dir)

    # 训练正常结束时再保存一次，避免最后不足 save_every_steps 的零头步数丢失
    save_checkpoint(model, optimizer, global_step, num_epochs - 1, save_dir, args.keep_last_n)
    print("Training finished.")


if __name__ == "__main__":
    main()
