"""
Part 1: Sine-wave, Mixture of Gaussians, Modified GAN with MMD comparison.
"""
import torch, numpy as np, matplotlib.pyplot as plt
from models.gan_models import MLPGenerator, MLPDiscriminator
from data_loading.data_loaders import generate_sine_wave, generate_mixture_gaussians
from training.trainers import train_mlp_gan
from utils.helpers import set_seed, get_device, load_checkpoint
from evaluation.eval_metrics import calculate_mmd

def run():
    set_seed()
    device = get_device()

    # 1. Sine wave (original)
    real_sine = generate_sine_wave(1000).to(device)
    G_sine = MLPGenerator(use_bn=False).to(device)
    D_sine = MLPDiscriminator().to(device)
    G_sine, _, _, _, mmd_sine = train_mlp_gan(G_sine, D_sine, real_sine, epochs=200, save_prefix="sine")

    # 2. Mixture (original)
    real_mix = generate_mixture_gaussians(1000).to(device)
    G_mix = MLPGenerator(use_bn=False).to(device)
    D_mix = MLPDiscriminator().to(device)
    G_mix, _, _, _, mmd_mix = train_mlp_gan(G_mix, D_mix, real_mix, epochs=300, save_prefix="mixture")

    # 3. Mixture (modified: BatchNorm in generator only)
    G_mod = MLPGenerator(use_bn=True).to(device)
    D_mod = MLPDiscriminator().to(device)
    G_mod, _, _, _, mmd_mod = train_mlp_gan(G_mod, D_mod, real_mix, epochs=300, save_prefix="mixture_mod")

    # Load best generators
    def load_best(prefix, use_bn):
        G = MLPGenerator(use_bn=use_bn).to(device)
        opt = torch.optim.Adam(G.parameters(), lr=0.001)
        _, _ = load_checkpoint(G, opt, f"{prefix}_best_gen.pth")
        return G

    G_mix_best = load_best("mixture", False)
    G_mod_best = load_best("mixture_mod", True)

    # Generate samples for final comparison
    with torch.no_grad():
        z = torch.randn(2000, 2).to(device)
        fake_orig = G_mix_best(z).cpu().numpy()
        fake_mod = G_mod_best(z).cpu().numpy()
    real_np = real_mix[:2000].cpu().numpy()

    # Recalculate MMD on these exact samples
    mmd_orig_final = calculate_mmd(real_np, fake_orig)
    mmd_mod_final = calculate_mmd(real_np, fake_mod)

    fig, axes = plt.subplots(1,3,figsize=(15,5))
    axes[0].scatter(real_np[:,0], real_np[:,1], c='blue', alpha=0.5, label='Real')
    axes[0].scatter(fake_orig[:,0], fake_orig[:,1], c='red', alpha=0.5, label='Fake')
    axes[0].set_title(f'Original (MMD={mmd_orig_final:.4f})')
    axes[0].legend()

    axes[1].scatter(real_np[:,0], real_np[:,1], c='blue', alpha=0.5, label='Real')
    axes[1].scatter(fake_mod[:,0], fake_mod[:,1], c='green', alpha=0.5, label='Fake')
    axes[1].set_title(f'Modified (MMD={mmd_mod_final:.4f})')
    axes[1].legend()

    axes[2].plot(mmd_sine, label='Sine (eval history)')
    axes[2].plot(mmd_mix, label='Mixture (eval history)')
    axes[2].plot(mmd_mod, label='Modified (eval history)')
    axes[2].axhline(y=mmd_orig_final, color='r', linestyle='--', label=f'Final Orig')
    axes[2].axhline(y=mmd_mod_final, color='g', linestyle='--', label=f'Final Mod')
    axes[2].set_title('MMD over evaluations')
    axes[2].legend()
    plt.tight_layout()
    plt.savefig('part1_comparison.png', dpi=150)
    plt.close()
    print("Part 1 done. Comparison plot saved as part1_comparison.png")

if __name__ == "__main__": run()
