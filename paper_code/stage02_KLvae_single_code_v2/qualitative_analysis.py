import os
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt

from models.vae import KLVAE3D

# ================= 论文统一绘图配置 =================
plt.rcParams['figure.figsize'] = (3.5, 2.625)
plt.rcParams['figure.dpi'] = 300               
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'      
plt.rcParams['font.size'] = 10.5               
plt.rcParams['axes.labelsize'] = 10.5          
plt.rcParams['xtick.labelsize'] = 9            
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['axes.titlesize'] = 11            

plt.rcParams['axes.linewidth'] = 1.0           
plt.rcParams['lines.linewidth'] = 1.5          
plt.rcParams['grid.alpha'] = 0.3               
plt.rcParams['axes.grid'] = True               
plt.rcParams['xtick.direction'] = 'in'         
plt.rcParams['ytick.direction'] = 'in'

thesis_colors = ["#0072B2", "#D55E00", "#E69F00", "#009E73", "#56B4E9", "#F0E442", "#CC79A7", "#333333"]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=thesis_colors)
# ================= 配置结束 =================

# ================= 路径配置 =================
RAW_DIR = r"D:\多尺度岩心数据集\LDM_Data\Raw_NPY\w192_s64"
LATENT_DIR = r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64"
CONFIG_PATH = r"config/train_config copy.yaml"  # 替换为实际的配置文件路径
CHECKPOINT_PATH = r"E:\chendou\paper_code\stage02_KLvae_single_code_v2\experiments\exp04_cube_structure_v1\ckpt_epoch_11.pt" # 替换为实际的权重路径
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BEST_THRESHOLD = 0.15  # 这里直接使用之前优化好的阈值，避免每次运行都要搜索一次

# 指定要展示的 NPY 文件名
QUALITATIVE_SAMPLES = [
    "6-6-22_Global_Consistency_z3008_y128_x384.npy",  # 请替换为你实际存在的文件名
    # "6-6-24_Global_Consistency_z832_y192_x448.npy",
    "6-6-24_Global_Consistency_z768_y256_x512.npy",
    # "6-6-24_Global_Consistency_z832_y192_x448.npy"
]
# ============================================

def load_model():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    model = KLVAE3D(cfg).to(DEVICE)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    state_dict = ckpt['vae_state_dict']
    new_state = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state)
    model.eval()
    return model

@torch.no_grad()
def decode_latent(model, latent_np):
    latent_tensor = torch.from_numpy(latent_np).unsqueeze(0).to(DEVICE).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        recon_logits = model.decode(latent_tensor)
    # 注意这里使用了 .float() 以支持 numpy 转换
    recon_prob = torch.sigmoid(recon_logits[0, 0]).float().cpu().numpy()
    binary_recon = (recon_prob > BEST_THRESHOLD).astype(np.uint8) * 255
    return binary_recon

def plot_qualitative(model, sample_names):
    print("正在生成定性分析 4x4 对比图...")
    fig, axes = plt.subplots(4, 4, figsize=(7, 7), dpi=300) 
    plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.05, right=0.95, bottom=0.05, top=0.95)
    
    slices_idx = [('z', 48), ('z', 96), ('y', 48), ('y', 96)]
    
    for i, sample_name in enumerate(sample_names[:2]): 
        if not sample_name.endswith('.npy'): sample_name += '.npy'
        
        raw_vol = np.load(os.path.join(RAW_DIR, sample_name))
        if raw_vol.ndim == 4: raw_vol = raw_vol[0]
            
        recon_vol = decode_latent(model, np.load(os.path.join(LATENT_DIR, sample_name)))
        
        row_raw, row_gen = i * 2, i * 2 + 1
        
        for col, (axis, idx) in enumerate(slices_idx):
            slice_raw = raw_vol[idx, :, :] if axis == 'z' else raw_vol[:, idx, :]
            slice_gen = recon_vol[idx, :, :] if axis == 'z' else recon_vol[:, idx, :]
                
            ax_raw = axes[row_raw, col]
            ax_raw.imshow(slice_raw, cmap='gray', vmin=0, vmax=255)
            ax_raw.axis('off')
            if col == 0:
                ax_raw.text(-0.1, 0.5, f"Original:\n{sample_name.split('_')[0]}", 
                            transform=ax_raw.transAxes, ha='right', va='center', fontsize=10)
            
            ax_gen = axes[row_gen, col]
            ax_gen.imshow(slice_gen, cmap='gray', vmin=0, vmax=255)
            ax_gen.axis('off')
            if col == 0:
                ax_gen.text(-0.1, 0.5, f"Generated:\n{sample_name.split('_')[0]}", 
                            transform=ax_gen.transAxes, ha='right', va='center', fontsize=10)

            if row_raw == 0:
                ax_raw.set_title(f"Slice {axis.upper()}={idx}", fontsize=10, pad=5)

    plt.savefig("qualitative_results_4x4.png", bbox_inches='tight')
    plt.close()
    print(" -> 定性对比图已保存为 qualitative_results_4x4.png")

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    vae_model = load_model()
    plot_qualitative(vae_model, QUALITATIVE_SAMPLES)