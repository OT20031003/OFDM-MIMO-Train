import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# 既存のモジュールからインポート
from common_utils import SionnaChannelGeneratorGPU, ConditionalUNet, device, UNKNOWN_SNR_VALUE
# inference.py の関数を再利用（または以下に同等のものを定義）
from inference import sample_ddpm, compute_nmse

def evaluate_snr_vs_nmse():
    # --- 設定 ---
    # 評価するSNRの範囲 (例: -5dB から 30dB まで 5dB 刻み)
    SNR_LIST = np.arange(-5, 35, 5) 
    BATCH_SIZE = 16 # メモリに応じて調整してください
    MODEL_PATH = "checkpoints/ckpt_step_200000.pth" # 学習済みモデルのパス
    
    print(f"Loading model from {MODEL_PATH}...")
    
    # --- モデルの準備 ---
    model = ConditionalUNet(in_channels=32, cond_channels=32).to(device)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: {MODEL_PATH} not found. Please check the path.")
        return

    # --- データジェネレータ ---
    generator = SionnaChannelGeneratorGPU(batch_size=BATCH_SIZE)
    
    # 結果格納用リスト
    nmse_linear_history = []
    nmse_diff_history = []
    
    print(f"Starting Evaluation over SNRs: {SNR_LIST} dB")
    
    # --- SNRループ ---
    for snr_db in SNR_LIST:
        print(f"\nEvaluating at True SNR = {snr_db} dB...")
        
        # 1. そのSNRでのデータ生成
        x_gt, x_cond = generator.get_batch(snr_db=float(snr_db))
        
        # 2. 推論 (Blind Mode: モデルにはSNRを教えない)
        # SNRが不明なものとして UNKNOWN_SNR_VALUE (-100.0) を入力
        blind_snr_tensor = torch.full((BATCH_SIZE,), UNKNOWN_SNR_VALUE, device=device)
        
        # 拡散モデルによるサンプリング
        x_estimated = sample_ddpm(model, x_cond, x_gt.shape, device, blind_snr_tensor)
        
        # 3. NMSE計算
        nmse_linear = compute_nmse(x_gt, x_cond)
        nmse_diff = compute_nmse(x_gt, x_estimated)
        
        nmse_linear_history.append(nmse_linear)
        nmse_diff_history.append(nmse_diff)
        
        print(f"  -> Linear NMSE: {nmse_linear:.4f} dB")
        print(f"  -> DiffModel NMSE: {nmse_diff:.4f} dB")

    # --- 4. プロット作成 ---
    plt.figure(figsize=(10, 6))
    
    # 線形補間のプロット
    plt.plot(SNR_LIST, nmse_linear_history, marker='o', linestyle='--', label='Linear Interpolation', color='tab:orange')
    
    # 拡散モデルのプロット
    plt.plot(SNR_LIST, nmse_diff_history, marker='s', linestyle='-', label='Diffusion Model (Blind)', color='tab:blue')
    
    plt.title("NMSE vs SNR Performance")
    plt.xlabel("SNR [dB]")
    plt.ylabel("NMSE [dB]")
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    
    # 軸の調整（必要に応じて）
    plt.xticks(SNR_LIST)
    
    # 保存
    save_filename = "snr_vs_nmse_curve.png"
    plt.savefig(save_filename)
    print(f"\nEvaluation finished. Plot saved to {save_filename}")
    plt.show()

if __name__ == "__main__":
    evaluate_snr_vs_nmse()