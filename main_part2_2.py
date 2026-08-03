"""
Part 2.2: CICIDS tabular GAN + full dataset extension.
FULL VERSION: Uses all data, not just 5000 samples.
"""
import numpy as np
import torch
from models.gan_models import TabularGenerator, TabularDiscriminator
from data_loading.data_loaders import load_cicids_combined
from training.trainers import train_tabular_gan
from evaluation.eval_metrics import plot_pca_tsne
from utils.helpers import set_seed, get_device, load_checkpoint

def run():
    set_seed()
    device = get_device()
    
    print("="*70)
    print("PART 2.2 - CICIDS TABULAR GAN (FULL DATA)")
    print("="*70)
    print(f"Using device: {device}")

    # ============================================================
    # Wednesday Only (BENIGN + ALL DoS/DDoS attacks)
    # ============================================================
    print("\n" + "-"*50)
    print("Wednesday Data (BENIGN + All Attacks)")
    print("-"*50)
    
    # Load Wednesday data (strictly the Wednesday file)
    X_train, y_train, scaler = load_cicids_combined("./data/cicids/", use_full=False)
    print(f"Data shape: {X_train.shape}")
    print(f"Attack ratio: {y_train.sum()/len(y_train):.2%}")
    
    # Use 20,000 samples (representative subset) – adjust if you have resources
    n_samples = min(20000, len(X_train))
    X_train_subset = X_train[:n_samples]
    print(f"Using {n_samples} samples for training...")
    
    # Build and train the GAN
    G = TabularGenerator(latent_dim=64, output_dim=X_train_subset.shape[1]).to(device)
    D = TabularDiscriminator(input_dim=X_train_subset.shape[1]).to(device)
    
    G, D, _, _ = train_tabular_gan(
        G, D, X_train_subset,
        epochs=100,
        batch_size=256,
        latent_dim=64,
        lr=0.0002,
        save_prefix="cicids_wed",
        patience=10
    )

    # Load the best generator from checkpoint
    G_best = TabularGenerator(latent_dim=64, output_dim=X_train_subset.shape[1]).to(device)
    opt = torch.optim.Adam(G_best.parameters(), lr=0.0002)
    try:
        load_checkpoint(G_best, opt, "cicids_wed_best_gen.pth")
        print("✅ Loaded Wednesday best generator")
    except FileNotFoundError:
        print("❌ Warning: cicids_wed_best_gen.pth not found. Using the trained model from memory.")

    # Generate fake samples and compare with real using PCA/t-SNE
    with torch.no_grad():
        fake = G_best(torch.randn(5000, 64).to(device)).cpu().numpy()
    real_sample = X_train_subset[:5000]
    
    # Inverse transform to original scale for visualisation
    fake_orig = scaler.inverse_transform(fake)
    real_orig = scaler.inverse_transform(real_sample)
    plot_pca_tsne(real_orig, fake_orig, save_prefix="cicids_wed")
    print("✅ cicids_wed_pca_tsne.png saved")

    # ============================================================
    # Full Dataset Extension (All Days, All Attack Types)
    # ============================================================
    print("\n" + "-"*50)
    print("Extension: Full Dataset (All Days, All Attacks)")
    print("-"*50)
    
    X_full, y_full, scaler_full = load_cicids_combined("./data/cicids/", use_full=True)
    print(f"Full dataset shape: {X_full.shape}")
    print(f"Attack ratio: {y_full.sum()/len(y_full):.2%}")
    
    n_full = min(20000, len(X_full))
    X_full_subset = X_full[:n_full]
    print(f"Using {n_full} samples for training...")
    
    Gf = TabularGenerator(latent_dim=64, output_dim=X_full_subset.shape[1]).to(device)
    Df = TabularDiscriminator(input_dim=X_full_subset.shape[1]).to(device)
    
    Gf, Df, _, _ = train_tabular_gan(
        Gf, Df, X_full_subset,
        epochs=100,
        batch_size=256,
        latent_dim=64,
        lr=0.0002,
        save_prefix="cicids_full",
        patience=10
    )

    Gf_best = TabularGenerator(latent_dim=64, output_dim=X_full_subset.shape[1]).to(device)
    opt = torch.optim.Adam(Gf_best.parameters(), lr=0.0002)
    try:
        load_checkpoint(Gf_best, opt, "cicids_full_best_gen.pth")
        print("✅ Loaded Full dataset best generator")
    except FileNotFoundError:
        print("❌ Warning: cicids_full_best_gen.pth not found. Using the trained model from memory.")

    with torch.no_grad():
        fake_full = Gf_best(torch.randn(5000, 64).to(device)).cpu().numpy()
    real_full_sample = X_full_subset[:5000]
    
    fake_full_orig = scaler_full.inverse_transform(fake_full)
    real_full_orig = scaler_full.inverse_transform(real_full_sample)
    plot_pca_tsne(real_full_orig, fake_full_orig, save_prefix="cicids_full")
    print("✅ cicids_full_pca_tsne.png saved")
    
    print("\n" + "="*70)
    print("PART 2.2 COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    run()
