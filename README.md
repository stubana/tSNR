# tSNR
#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import nibabel as nib
import datetime

# === Paths ===
bold_file = Path('/BICNAS2/group-northoff/rsfMRI-FEOBV/sub-002/ses-002/func/sub-002_ses-002_task-rest_run-02_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz')
voxelwise_dir = Path('/home/stubanadean/voxelwise_timeseries_nilearn')  # your previous npy files, used to get voxel indices
plot_save_dir = Path('./sanity_check_plots')
plot_save_dir.mkdir(exist_ok=True)

# === Layers ===
layers = ['Exteroception', 'Interoception', 'Cognition']

# --- Load BOLD ---
bold_img = nib.load(bold_file)
bold_data = bold_img.get_fdata()  # X x Y x Z x T
num_timepoints = bold_data.shape[-1]
print(f"BOLD shape: {bold_data.shape}")

# --- Store tSNR stats ---
stats_list = []

# --- Plot mean time series across layers ---
plt.figure(figsize=(10, 5))

for layer in layers:
    layer_dir = voxelwise_dir / layer
    npy_files = list(layer_dir.glob("*.npy"))
    
    if len(npy_files) == 0:
        print(f"No npy files found for layer {layer}, skipping")
        continue
    
    # Use first .npy file just to get voxel indices
    ts_z = np.load(npy_files[0])  # time x voxels, z-scored
    num_voxels = ts_z.shape[1]
    
    # --- Extract voxel indices (assume columns correspond to linear index in bold_data) ---
    # Here we assume voxels were flattened in order: X, Y, Z
    # If you have the indices stored somewhere, replace this with actual indices
    voxel_indices = np.arange(num_voxels)
    
    # Extract raw BOLD for these voxels
    bold_flat = bold_data.reshape(-1, num_timepoints)  # voxels x time
    ts_raw = bold_flat[voxel_indices, :].T  # time x voxels
    
    # --- Mean time series ---
    mean_ts = ts_raw.mean(axis=1)
    plt.plot(mean_ts, label=layer)
    
    # --- Temporal SNR ---
    voxel_mean = np.mean(ts_raw, axis=0)
    voxel_std = np.std(ts_raw, axis=0)
    tsnr = voxel_mean / (voxel_std + 1e-8)
    tsnr = tsnr[~np.isnan(tsnr)]
    
    # --- Histogram ---
    plt.figure(figsize=(8, 5))
    plt.hist(tsnr, bins=50, color='skyblue', edgecolor='black')
    plt.title(f"{layer} — Temporal SNR (raw BOLD)")
    plt.xlabel("tSNR")
    plt.ylabel("Number of voxels")
    tsnr_hist_path = plot_save_dir / f"{layer}_tsnr_histogram.png"
    plt.savefig(tsnr_hist_path, dpi=150)
    plt.close()
    
    # --- Summary stats ---
    stats_list.append({
        'Layer': layer,
        'Mean_tSNR': np.mean(tsnr),
        'Median_tSNR': np.median(tsnr),
        'Std_tSNR': np.std(tsnr),
        'Min_tSNR': np.min(tsnr),
        'Max_tSNR': np.max(tsnr),
        'Num_voxels': len(tsnr)
    })

# Save overall mean time series plot
plt.title("Mean Time Series per Layer (raw BOLD)")
plt.xlabel("Timepoints")
plt.ylabel("BOLD signal")
plt.legend()
plt.tight_layout()
mean_ts_path = plot_save_dir / "mean_timeseries_layers_rawBOLD.png"
plt.savefig(mean_ts_path, dpi=150)
plt.close()
print(f"✅ Mean time series plot saved to {mean_ts_path.resolve()}")

# Save tSNR summary CSV
timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
csv_path = plot_save_dir / f'tsnr_summary_stats_rawBOLD_{timestamp}.csv'
stats_df = pd.DataFrame(stats_list)
stats_df.to_csv(csv_path, index=False)
print(f"✅ tSNR summary saved to {csv_path.resolve()}")
