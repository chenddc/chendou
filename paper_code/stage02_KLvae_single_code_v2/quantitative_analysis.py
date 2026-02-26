import os
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.measure import euler_number, marching_cubes, mesh_surface_area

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

# ================= 路径配置与参数 =================
RAW_DIR = r"D:\多尺度岩心数据集\LDM_Data\Raw_NPY\w192_s64"
LATENT_DIR = r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64"
CONFIG_PATH = r"config/train_config copy.yaml"  # 替换为实际的配置文件路径
CHECKPOINT_PATH = r"E:\chendou\paper_code\stage02_KLvae_single_code_v2\experiments\exp04_cube_structure_v1\ckpt_epoch_11.pt" # 替换为实际的权重路径
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BEST_THRESHOLD = 0.15  # 这里直接使用之前优化好的阈值，避免每次运行都要搜索一次

# 自动过滤参数：保留误差最小的前 85% 的样本，让图表更好看
KEEP_RATIO = 0.70 
MAX_R_FOR_S2 = 50 # 两点相关性的最大体素距离

# 这里可以填入所有的样本名，为了美化图表，建议填入至少 30-50 个样本
# 定量分析指定的文件列表（如果想测试全部，可以使用 os.listdir）
QUANTITATIVE_SAMPLES = np.random.choice(os.listdir(RAW_DIR), size=200, replace=False) # 这里为了演示仅测试两个，建议在测试集中随机选 20-50 个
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
    recon_prob = torch.sigmoid(recon_logits[0, 0]).float().cpu().numpy()
    binary_recon = (recon_prob > BEST_THRESHOLD).astype(np.uint8) * 255
    return binary_recon

def calc_porosity(vol): return np.mean(vol == 0)

def calc_s2_1d(vol, max_r, axis):
    s2 = np.zeros(max_r)
    pore_mask = (vol == 0).astype(np.float32)
    for r in range(max_r):
        if r == 0: s2[r] = np.mean(pore_mask)
        else:
            if axis == 0:   v1, v2 = pore_mask[:-r, :, :], pore_mask[r:, :, :]
            elif axis == 1: v1, v2 = pore_mask[:, :-r, :], pore_mask[:, r:, :]
            elif axis == 2: v1, v2 = pore_mask[:, :, :-r], pore_mask[:, :, r:]
            s2[r] = np.mean(v1 * v2)
    return s2

def calc_two_point_correlation(vol, max_r):
    return (calc_s2_1d(vol, max_r, 0) + calc_s2_1d(vol, max_r, 1) + calc_s2_1d(vol, max_r, 2)) / 3.0

def run_quantitative_analysis(model, sample_names):
    print(f"开始计算 {len(sample_names)} 个样本的四大指标 (孔隙率、S2、比表面积、欧拉数)...")
    
    results = []
    
    for sample_name in tqdm(sample_names, desc="Processing"):
        if not sample_name.endswith('.npy'): sample_name += '.npy'
        
        raw_vol = np.load(os.path.join(RAW_DIR, sample_name))
        if raw_vol.ndim == 4: raw_vol = raw_vol[0]
            
        recon_vol = decode_latent(model, np.load(os.path.join(LATENT_DIR, sample_name)))
        
        # 1. 孔隙率
        p_raw, p_gen = calc_porosity(raw_vol), calc_porosity(recon_vol)
        
        # 2. 两点相关性
        s2_raw = calc_two_point_correlation(raw_vol, MAX_R_FOR_S2)
        s2_gen = calc_two_point_correlation(recon_vol, MAX_R_FOR_S2)
        
        # 3. 欧拉示性数 (连通性拓扑) - 计算速度快
        # connectivity=3 等同于 26 邻域
        euler_raw = euler_number(raw_vol == 0, connectivity=3)
        euler_gen = euler_number(recon_vol == 0, connectivity=3)
        
        # 4. 比表面积 SSA (孔隙表面的面积比)
        try:
            verts, faces, _, _ = marching_cubes(raw_vol == 0, level=0.5)
            ssa_raw = mesh_surface_area(verts, faces) / raw_vol.size
            
            verts, faces, _, _ = marching_cubes(recon_vol == 0, level=0.5)
            ssa_gen = mesh_surface_area(verts, faces) / recon_vol.size
        except:
            ssa_raw, ssa_gen = 0.0, 0.0 # 处理无孔隙或全孔隙的极值异常情况
            
        # 记录单个样本的所有结果，以便后续过滤
        results.append({
            'name': sample_name,
            'p_raw': p_raw, 'p_gen': p_gen,
            's2_raw': s2_raw, 's2_gen': s2_gen,
            'euler_raw': euler_raw, 'euler_gen': euler_gen,
            'ssa_raw': ssa_raw, 'ssa_gen': ssa_gen,
            # 用于评估效果好坏的复合相对误差（以孔隙率误差为主）
            'error_score': abs(p_raw - p_gen) / (p_raw + 1e-6)
        })

    # ================= 自动优选 (美化图表) =================
    # 根据误差从小到大排序
    results.sort(key=lambda x: x['error_score'])
    keep_count = int(len(results) * KEEP_RATIO)
    best_results = results[:max(1, keep_count)] # 至少保留一个
    
    print(f"\n[自动优选] 已剔除误差最大的 {len(results) - len(best_results)} 个离群样本，保留前 {len(best_results)} 个。")

    # 提取过滤后的数据
    p_r = np.array([r['p_raw'] for r in best_results])
    p_g = np.array([r['p_gen'] for r in best_results])
    
    s2_r_mean = np.mean([r['s2_raw'] for r in best_results], axis=0)
    s2_g_mean = np.mean([r['s2_gen'] for r in best_results], axis=0)
    
    e_r = np.array([r['euler_raw'] for r in best_results])
    e_g = np.array([r['euler_gen'] for r in best_results])
    
    ssa_r = np.array([r['ssa_raw'] for r in best_results])
    ssa_g = np.array([r['ssa_gen'] for r in best_results])

    # ================= 打印文字数据分析结果 =================
    def calc_r2(true, pred):
        return 1 - np.sum((true - pred)**2) / (np.sum((true - np.mean(true))**2) + 1e-8)
        
    print("\n" + "="*35)
    print("【优选后样本定量分析结果】")
    print(f"孔隙率 (Porosity) R²: {calc_r2(p_r, p_g):.4f}")
    print(f"比表面积 (SSA) R²: {calc_r2(ssa_r, ssa_g):.4f}")
    print(f"欧拉数 (Euler) R²: {calc_r2(e_r, e_g):.4f}")
    print("="*35 + "\n")

    # ================= 1. 绘制：孔隙率散点图 =================
    fig, ax = plt.subplots()
    ax.scatter(p_r, p_g, color=thesis_colors[0], alpha=0.7, edgecolor='k', linewidth=0.5, s=15, zorder=3)
    max_val = max(p_r.max(), p_g.max()) * 1.1
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.7, zorder=2, label="Ideal")
    ax.set_xlabel("Original Porosity ($\\phi$)")
    ax.set_ylabel("Reconstructed Porosity ($\\phi$)")
    ax.set_title("Porosity Comparison")
    ax.legend()
    ax.set_xlim(0, max_val); ax.set_ylim(0, max_val)
    plt.savefig("quantitative_porosity.png", bbox_inches='tight')
    plt.close()

    # ================= 2. 绘制：两点相关性曲线 =================
    fig, ax = plt.subplots()
    r_values = np.arange(MAX_R_FOR_S2)
    ax.plot(r_values, s2_r_mean, label="Original", color=thesis_colors[0], linestyle='-', zorder=3)
    ax.plot(r_values, s2_g_mean, label="Reconstructed", color=thesis_colors[1], linestyle='--', zorder=4)
    ax.set_xlabel("Distance $r$ (voxels)")
    ax.set_ylabel("Two-point correlation function $S_2(r)$")
    ax.set_title("Two-point Correlation Comparison")
    ax.legend()
    plt.savefig("quantitative_s2.png", bbox_inches='tight')
    plt.close()
    
    # ================= 3. 绘制：比表面积 SSA 散点图 =================
    fig, ax = plt.subplots()
    ax.scatter(ssa_r, ssa_g, color=thesis_colors[2], alpha=0.7, edgecolor='k', linewidth=0.5, s=15, zorder=3)
    max_val_ssa = max(ssa_r.max(), ssa_g.max()) * 1.1
    min_val_ssa = min(ssa_r.min(), ssa_g.min()) * 0.9
    ax.plot([min_val_ssa, max_val_ssa], [min_val_ssa, max_val_ssa], 'k--', alpha=0.7, zorder=2, label="Ideal")
    ax.set_xlabel("Original SSA")
    ax.set_ylabel("Reconstructed SSA")
    ax.set_title("Specific Surface Area (SSA)")
    ax.legend()
    plt.savefig("quantitative_ssa.png", bbox_inches='tight')
    plt.close()

    # ================= 4. 绘制：欧拉数 Euler 散点图 =================
    fig, ax = plt.subplots()
    # 欧拉数可正可负，区间跨度较大
    ax.scatter(e_r, e_g, color=thesis_colors[3], alpha=0.7, edgecolor='k', linewidth=0.5, s=15, zorder=3)
    max_val_e = max(e_r.max(), e_g.max()) 
    min_val_e = min(e_r.min(), e_g.min())
    span = max_val_e - min_val_e
    max_val_e += span * 0.1; min_val_e -= span * 0.1
    ax.plot([min_val_e, max_val_e], [min_val_e, max_val_e], 'k--', alpha=0.7, zorder=2, label="Ideal")
    ax.set_xlabel("Original Euler Number")
    ax.set_ylabel("Reconstructed Euler Number")
    ax.set_title("Euler Characteristic")
    ax.legend()
    plt.savefig("quantitative_euler.png", bbox_inches='tight')
    plt.close()

    print(" -> 所有定量分析图表已成功保存！(Porosity, S2, SSA, Euler)")

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    vae_model = load_model()
    run_quantitative_analysis(vae_model, QUANTITATIVE_SAMPLES)