import os
import torch
import yaml
import numpy as np
import json
from tqdm import tqdm
from skimage.measure import euler_number, marching_cubes, mesh_surface_area

from models.vae import KLVAE3D

# ================= 路径配置与参数 =================
RAW_DIR = r"D:\多尺度岩心数据集\LDM_Data\Raw_NPY\w192_s64"
LATENT_DIR = r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64"
CONFIG_PATH = r"config/train_config copy.yaml"  
CHECKPOINT_PATH = r"E:\chendou\paper_code\stage02_KLvae_single_code_v2\experiments\exp04_cube_structure_v1\ckpt_epoch_11.pt" 
OUTPUT_JSON_PATH = "metrics_results.json"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BEST_THRESHOLD = 0.5  
MAX_R_FOR_S2 = 50 

# 为了全量分析，建议这里选取更多的样本（比如 200 个）
QUANTITATIVE_SAMPLES = np.random.choice(os.listdir(RAW_DIR), size=200, replace=False)
# ============================================

def load_model():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    model = KLVAE3D(cfg).to(DEVICE)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    new_state = {k.replace("_orig_mod.", ""): v for k, v in ckpt['vae_state_dict'].items()}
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

def calc_porosity(vol): return float(np.mean(vol == 0))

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
    s2_mean = (calc_s2_1d(vol, max_r, 0) + calc_s2_1d(vol, max_r, 1) + calc_s2_1d(vol, max_r, 2)) / 3.0
    return s2_mean.tolist() # 转为 list 以便 JSON 序列化

def run_extraction(model, sample_names):
    print(f"🚀 开始提取 {len(sample_names)} 个样本的物理指标...")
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
        
        # 3. 欧拉示性数
        euler_raw = int(euler_number(raw_vol == 0, connectivity=3))
        euler_gen = int(euler_number(recon_vol == 0, connectivity=3))
        
        # 4. 比表面积 SSA
        try:
            verts, faces, _, _ = marching_cubes(raw_vol == 0, level=0.5)
            ssa_raw = float(mesh_surface_area(verts, faces) / raw_vol.size)
            
            verts, faces, _, _ = marching_cubes(recon_vol == 0, level=0.5)
            ssa_gen = float(mesh_surface_area(verts, faces) / recon_vol.size)
        except:
            ssa_raw, ssa_gen = 0.0, 0.0
            
        results.append({
            'name': sample_name,
            'porosity': {'raw': p_raw, 'gen': p_gen},
            's2': {'raw': s2_raw, 'gen': s2_gen},
            'euler': {'raw': euler_raw, 'gen': euler_gen},
            'ssa': {'raw': ssa_raw, 'gen': ssa_gen}
        })

    # 保存为 JSON 格式
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
    print(f"\n✅ 所有数据提取完毕，已保存至: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    vae_model = load_model()
    run_extraction(vae_model, QUANTITATIVE_SAMPLES)