import os
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.measure import euler_number

from models.vae import KLVAE3D

# ================= 配置 =================
RAW_DIR = r"D:\多尺度岩心数据集\LDM_Data\Raw_NPY\w192_s64"
LATENT_DIR = r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64"
CONFIG_PATH = r"config/train_config copy.yaml"  # 替换为实际的配置文件路径
CHECKPOINT_PATH = r"E:\chendou\paper_code\stage02_KLvae_single_code_v2\experiments\exp04_cube_structure_v1\ckpt_epoch_11.pt" # 替换为实际的权重路径
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 挑选一部分样本用于寻找最佳阈值
SAMPLE_NAMES = np.random.choice(os.listdir(RAW_DIR), size=20, replace=False) # 这里为了演示仅测试两个，建议在测试集中随机选 20-50 个
# 建议填入 10 个左右样本，为了速度这里写少点

# ================= 工具函数 =================
def load_model():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f: cfg = yaml.safe_load(f)
    model = KLVAE3D(cfg).to(DEVICE)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in ckpt['vae_state_dict'].items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model

@torch.no_grad()
def get_recon_prob(model, latent_np):
    """只返回概率图，不进行二值化"""
    latent_tensor = torch.from_numpy(latent_np).unsqueeze(0).to(DEVICE).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        recon_logits = model.decode(latent_tensor)
    return torch.sigmoid(recon_logits[0, 0]).float().cpu().numpy()

def calc_r2(true, pred):
    return 1 - np.sum((true - pred)**2) / (np.sum((true - np.mean(true))**2) + 1e-8)

# ================= 核心：阈值搜索 =================
def find_best_threshold(model, samples):
    print("正在搜索最佳二值化阈值 (Optimize based on Euler Number)...")
    
    thresholds = np.arange(0.1, 0.6, 0.05) # 搜索 0.1 到 0.55
    euler_errors = []
    
    # 预加载数据，避免重复推理
    data_cache = []
    for name in samples:
        if not name.endswith('.npy'): name += '.npy'
        raw = np.load(os.path.join(RAW_DIR, name))
        if raw.ndim == 4: raw = raw[0]
        prob = get_recon_prob(model, np.load(os.path.join(LATENT_DIR, name)))
        true_euler = euler_number(raw == 0, connectivity=3)
        data_cache.append((raw, prob, true_euler))

    # 遍历阈值
    best_th = 0.5
    best_score = -float('inf') # R2 越高越好
    
    history_r2 = []

    for th in tqdm(thresholds):
        preds = []
        trues = []
        for _, prob, true_e in data_cache:
            # 使用当前阈值二值化
            bin_recon = (prob > th) # 注意：这里 True(1) 是岩石，False(0) 是孔隙
            # 计算 Euler (针对孔隙 0)
            pred_e = euler_number(bin_recon == 0, connectivity=3)
            preds.append(pred_e)
            trues.append(true_e)
        
        preds = np.array(preds)
        trues = np.array(trues)
        
        current_r2 = calc_r2(trues, preds)
        history_r2.append(current_r2)
        
        print(f"Threshold={th:.2f} -> Euler R2={current_r2:.4f}")
        
        if current_r2 > best_score:
            best_score = current_r2
            best_th = th
            
    print(f"\n✅ 找到最佳阈值: {best_th:.2f} (Euler R2: {best_score:.4f})")
    
    # 绘制阈值变化曲线
    plt.figure(figsize=(4, 3))
    plt.plot(thresholds, history_r2, marker='o')
    plt.title("Threshold vs Euler R²")
    plt.xlabel("Binarization Threshold")
    plt.ylabel("Euler R² Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("threshold_optimization.png")
    print("保存搜索曲线图: threshold_optimization.png")
    
    return best_th

# ================= 主程序 =================
if __name__ == "__main__":
    model = load_model()
    
    # 1. 寻找最佳阈值
    optimized_th = find_best_threshold(model, SAMPLE_NAMES)
    
    # 2. 这里你可以把你原来的 `run_quantitative_analysis` 代码稍微改一下
    #    让它接受 `threshold` 参数，而不是写死 0.5
    #    run_quantitative_analysis(model, SAMPLE_NAMES, threshold=optimized_th)