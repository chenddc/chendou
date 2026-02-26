import os
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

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

thesis_colors = [
    "#0072B2", "#D55E00", "#E69F00", "#009E73", 
    "#56B4E9", "#F0E442", "#CC79A7", "#333333", 
]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=thesis_colors)
# ================= 配置结束 =================

# ================= 路径与参数配置 =================
RAW_DIR = r"D:\多尺度岩心数据集\LDM_Data\Raw_NPY\w192_s64"
LATENT_DIR = r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64"
CONFIG_PATH = r"config/train_config copy.yaml"  # 替换为实际的配置文件路径
CHECKPOINT_PATH = r"E:\chendou\paper_code\stage02_KLvae_single_code_v2\experiments\exp04_cube_structure_v1\ckpt_epoch_11.pt" # 替换为实际的权重路径
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 定性分析指定展示的文件列表（无后缀或带 .npy 均可）
QUALITATIVE_SAMPLES = [
    "6-6-22_Global_Consistency_z3008_y128_x384.npy",  # 请替换为你实际存在的文件名
    "6-6-24_Global_Consistency_z1088_y256_x256.npy",
    # "6-6-24_Global_Consistency_z896_y192_x192.npy",
    # "6-6-24_Global_Consistency_z832_y192_x448.npy"
]

# 定量分析指定的文件列表（如果想测试全部，可以使用 os.listdir）
QUANTITATIVE_SAMPLES = np.random.choice(os.listdir(RAW_DIR), size=100, replace=False) # 这里为了演示仅测试两个，建议在测试集中随机选 20-50 个
# =================================================


def load_model():
    """加载并初始化 KLVAE 模型"""
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    model = KLVAE3D(cfg).to(DEVICE)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    
    # 处理 DDP 或 compile 带来的 _orig_mod. 前缀
    state_dict = ckpt['vae_state_dict']
    new_state = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    
    model.load_state_dict(new_state)
    model.eval()
    return model

@torch.no_grad()
def decode_latent(model, latent_np):
    """将潜变量解码为三维重建矩阵 (二值化)"""
    # latent_np shape: (4, 24, 24, 24) -> tensor: (1, 4, 24, 24, 24)
    latent_tensor = torch.from_numpy(latent_np).unsqueeze(0).to(DEVICE).float()
    
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        recon_logits = model.decode(latent_tensor)
    
    # 按照 train.py 中的逻辑，0 为孔隙，1 为岩石
    # 显式调用 .float() 将 bfloat16 转为 float32，再转为 numpy
    recon_prob = torch.sigmoid(recon_logits[0, 0]).float().cpu().numpy()
    binary_recon = (recon_prob > 0.5).astype(np.uint8) * 255 # 还原回 0 和 255
    return binary_recon

def plot_qualitative(model, sample_names):
    """生成 4x4 切片对比图 (定性分析)"""
    print("正在生成定性分析 4x4 对比图...")
    fig, axes = plt.subplots(4, 4, figsize=(7, 7), dpi=300) # 这里的 figsize 使用正方形以贴合图像比例
    plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.05, right=0.95, bottom=0.05, top=0.95)
    
    # 我们为每个样本取 4 个切片（例如 Z=48, Z=96, Y=48 以及 Y=96）
    slices_idx = [('z', 48), ('z', 96), ('y', 48), ('y', 96)]
    
    for i, sample_name in enumerate(sample_names[:2]): # 限制最多两组样本
        if not sample_name.endswith('.npy'):
            sample_name += '.npy'
            
        raw_path = os.path.join(RAW_DIR, sample_name)
        latent_path = os.path.join(LATENT_DIR, sample_name)
        
        raw_vol = np.load(raw_path) # Shape: (1, 192, 192, 192) 或者 (192, 192, 192)
        if raw_vol.ndim == 4:
            raw_vol = raw_vol[0]
            
        latent_vol = np.load(latent_path)
        recon_vol = decode_latent(model, latent_vol)
        
        row_raw = i * 2
        row_gen = i * 2 + 1
        
        for col, (axis, idx) in enumerate(slices_idx):
            # 提取切片
            if axis == 'z':
                slice_raw = raw_vol[idx, :, :]
                slice_gen = recon_vol[idx, :, :]
            elif axis == 'y':
                slice_raw = raw_vol[:, idx, :]
                slice_gen = recon_vol[:, idx, :]
                
            # 绘制 Original
            ax_raw = axes[row_raw, col]
            ax_raw.imshow(slice_raw, cmap='gray', vmin=0, vmax=255)
            ax_raw.axis('off')
            if col == 0:
                ax_raw.text(-0.1, 0.5, f"Original:\n{sample_name.split('.')[0]}", 
                            transform=ax_raw.transAxes, ha='right', va='center', fontsize=10)
            
            # 绘制 Generated
            ax_gen = axes[row_gen, col]
            ax_gen.imshow(slice_gen, cmap='gray', vmin=0, vmax=255)
            ax_gen.axis('off')
            if col == 0:
                ax_gen.text(-0.1, 0.5, f"Generated:\n{sample_name.split('.')[0]}", 
                            transform=ax_gen.transAxes, ha='right', va='center', fontsize=10)

            # 在顶层添加列标题 (可选)
            if row_raw == 0:
                ax_raw.set_title(f"Slice {axis.upper()}={idx}", fontsize=10, pad=5)

    plt.savefig("qualitative_results_4x4.png", bbox_inches='tight')
    plt.close()
    print(" -> 定性对比图已保存为 qualitative_results_4x4.png")

# ----------------- 岩石物理参数计算 -----------------
def calc_porosity(vol):
    """计算孔隙率 (原始数据中 0 代表孔隙)"""
    return np.mean(vol == 0)

def calc_s2_1d(vol, max_r, axis):
    """单向计算两点相关性函数"""
    s2 = np.zeros(max_r)
    pore_mask = (vol == 0).astype(np.float32)
    for r in range(max_r):
        if r == 0:
            s2[r] = np.mean(pore_mask)
        else:
            if axis == 0:   v1, v2 = pore_mask[:-r, :, :], pore_mask[r:, :, :]
            elif axis == 1: v1, v2 = pore_mask[:, :-r, :], pore_mask[:, r:, :]
            elif axis == 2: v1, v2 = pore_mask[:, :, :-r], pore_mask[:, :, r:]
            s2[r] = np.mean(v1 * v2)
    return s2

def calc_two_point_correlation(vol, max_r=50):
    """计算各向同性的两点相关性函数 (X, Y, Z 取平均)"""
    s2_x = calc_s2_1d(vol, max_r, axis=0)
    s2_y = calc_s2_1d(vol, max_r, axis=1)
    s2_z = calc_s2_1d(vol, max_r, axis=2)
    return (s2_x + s2_y + s2_z) / 3.0

def plot_quantitative(model, sample_names):
    """计算并绘制定量分析图表，并输出数值分析结果"""
    print(f"正在对 {len(sample_names)} 个样本进行定量分析计算...")
    
    porosity_raw, porosity_gen = [], []
    max_r = 60
    s2_raw_all = np.zeros((len(sample_names), max_r))
    s2_gen_all = np.zeros((len(sample_names), max_r))
    
    for i, sample_name in enumerate(tqdm(sample_names, desc="Processing Samples")):
        if not sample_name.endswith('.npy'):
            sample_name += '.npy'
            
        raw_path = os.path.join(RAW_DIR, sample_name)
        latent_path = os.path.join(LATENT_DIR, sample_name)
        
        # 加载并校验维度
        raw_vol = np.load(raw_path)
        if raw_vol.ndim == 4: raw_vol = raw_vol[0]
        
        latent_vol = np.load(latent_path)
        recon_vol = decode_latent(model, latent_vol) # 这里已经是 uint8 0/255
        
        # 归一化到 0/1 进行计算 (0是孔隙)
        # 注意：calc_porosity 逻辑是 mean(vol==0)，所以无需反转，直接传原始值即可
        
        # 1. 孔隙率
        p_raw = calc_porosity(raw_vol)
        p_gen = calc_porosity(recon_vol)
        porosity_raw.append(p_raw)
        porosity_gen.append(p_gen)
        
        # 2. 两点相关性
        s2_raw_all[i] = calc_two_point_correlation(raw_vol, max_r)
        s2_gen_all[i] = calc_two_point_correlation(recon_vol, max_r)

    # ================= 数值结果分析 (新增) =================
    porosity_raw = np.array(porosity_raw)
    porosity_gen = np.array(porosity_gen)
    
    # 1. 平均绝对误差 (MAE)
    mae = np.mean(np.abs(porosity_raw - porosity_gen))
    # 2. 平均相对误差 (MAPE) - 避免除以0
    mape = np.mean(np.abs((porosity_raw - porosity_gen) / (porosity_raw + 1e-8))) * 100
    # 3. R2 Score (决定系数)
    ss_res = np.sum((porosity_raw - porosity_gen) ** 2)
    ss_tot = np.sum((porosity_raw - np.mean(porosity_raw)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print("\n" + "="*30)
    print("【定量分析数值结果】")
    print(f"样本数量: {len(sample_names)}")
    print(f"孔隙率 MAE  (平均绝对误差): {mae:.4f}")
    print(f"孔隙率 MAPE (平均相对误差): {mape:.2f}%")
    print(f"孔隙率 R² Score          : {r2:.4f}")
    print("="*30 + "\n")

    # ================= 绘图: 孔隙率散点图 (修正样式) =================
    fig, ax = plt.subplots()
    # 修改点的大小(s) 和透明度(alpha)
    ax.scatter(porosity_raw, porosity_gen, color=thesis_colors[0], 
               alpha=0.6, edgecolor='k', linewidth=0.5, s=15, zorder=3, label='Samples')
    
    min_val = 0
    max_val = max(max(porosity_raw), max(porosity_gen)) * 1.1
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, zorder=2, label="Ideal (y=x)")
    
    ax.set_xlabel("Original Porosity ($\\phi$)")
    ax.set_ylabel("Reconstructed Porosity ($\\phi$)")
    ax.set_title(f"Porosity Comparison ($R^2={r2:.2f}$)") # 标题带上 R2
    ax.legend()
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    plt.tight_layout()
    plt.savefig("quantitative_porosity.png")
    plt.close()
    
    # ================= 绘图: 两点相关性函数 (保持不变) =================
    fig, ax = plt.subplots()
    r_values = np.arange(max_r)
    
    s2_raw_mean = np.mean(s2_raw_all, axis=0)
    s2_gen_mean = np.mean(s2_gen_all, axis=0)
    
    ax.plot(r_values, s2_raw_mean, label="Original Data", color=thesis_colors[0], linestyle='-', linewidth=2, zorder=3)
    ax.plot(r_values, s2_gen_mean, label="Reconstructed", color=thesis_colors[1], linestyle='--', linewidth=2, zorder=4)
    
    ax.set_xlabel("Distance $r$ (voxels)")
    ax.set_ylabel("Two-point correlation function $S_2(r)$")
    ax.set_title("Two-point Correlation Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig("quantitative_s2.png")
    plt.close()
    
    print(" -> 图表已更新保存")

if __name__ == "__main__":
    # 确保保存配置在 GPU 上
    torch.backends.cudnn.benchmark = True
    
    print("加载 KLVAE 模型...")
    vae_model = load_model()
    
    plot_qualitative(vae_model, QUALITATIVE_SAMPLES)
    plot_quantitative(vae_model, QUANTITATIVE_SAMPLES)
    
    print("所有评估完成！")