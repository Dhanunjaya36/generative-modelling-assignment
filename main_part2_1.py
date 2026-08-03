"""
Part 2.1: OCTMNIST DCGAN + Conditional GAN extension.
FULL VERSION: 100 epochs for proper training.
"""
import torch
from torch.utils.data import DataLoader, Subset  # <-- ADD THIS LINE

from models.gan_models import (
    DCGANGenerator, DCGANDiscriminator,
    ConditionalDCGANGenerator, ConditionalDCGANDiscriminator
)
from data_loading.data_loaders import explore_octmnist, get_octmnist_loaders
from training.trainers import train_dcgan
from evaluation.eval_metrics import calculate_fid, get_real_images
from utils.helpers import set_seed, get_device, load_checkpoint, save_image_grid, plot_real_vs_fake

def run():
    set_seed()
    device = get_device()
    
    print("="*70)
    print("PART 2.1 - OCTMNIST DCGAN (FULL TRAINING)")
    print("="*70)
    print(f"Using device: {device}")
    
    # Step 1: Explore dataset
    print("\n" + "-"*50)
    print("STEP 1: Explore OCTMNIST Dataset")
    print("-"*50)
    explore_octmnist()
    
    # Step 2: Load data
    print("\n" + "-"*50)
    print("STEP 2: Load Data")
    print("-"*50)
    train_loader, _, test_loader = get_octmnist_loaders(batch_size=128)
    
    # Use 10,000 samples for faster training (still representative)
    print("\nUsing 10,000 samples for training...")
    subset_indices = list(range(min(10000, len(train_loader.dataset))))
    train_subset = Subset(train_loader.dataset, subset_indices)
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=0)

    # Step 3: Train Unconditional DCGAN (100 epochs)
    print("\n" + "-"*50)
    print("STEP 3: Train Unconditional DCGAN (100 epochs)")
    print("-"*50)
    
    G = DCGANGenerator().to(device)
    D = DCGANDiscriminator().to(device)
    G, D, g_losses, d_losses, fid_scores = train_dcgan(
        G, D, train_loader,
        epochs=100,  # Full training
        save_prefix="oct_dcgan",
        conditional=False,
        patience=10
    )

    # Step 4: Evaluate Unconditional GAN
    print("\n" + "-"*50)
    print("STEP 4: Evaluate Unconditional GAN")
    print("-"*50)
    
    G_best = DCGANGenerator().to(device)
    opt = torch.optim.Adam(G_best.parameters(), lr=0.0002)
    load_checkpoint(G_best, opt, "oct_dcgan_best_gen.pth")
    G_best.eval()

    with torch.no_grad():
        fake = G_best(torch.randn(1000, 100).to(device)).cpu()
    real = get_real_images(test_loader, n=1000)

    fid = calculate_fid(real.numpy(), fake.numpy())
    print(f"\nUnconditional FID: {fid:.2f}")
    
    plot_real_vs_fake(real, fake, 'oct_dcgan_real_vs_fake.png')
    save_image_grid(fake[:64], 'oct_dcgan_fake_grid.png')
    print("Saved: oct_dcgan_real_vs_fake.png, oct_dcgan_fake_grid.png")

    # Step 5: Conditional DCGAN (100 epochs)
    print("\n" + "-"*50)
    print("STEP 5: Extension - Conditional DCGAN (100 epochs)")
    print("-"*50)
    
    num_classes = 4
    Gc = ConditionalDCGANGenerator(num_classes=num_classes).to(device)
    Dc = ConditionalDCGANDiscriminator(num_classes=num_classes).to(device)
    Gc, Dc, _, _, _ = train_dcgan(
        Gc, Dc, train_loader,
        epochs=100,
        save_prefix="oct_cgan",
        conditional=True,
        num_classes=num_classes,
        patience=10
    )

    Gc_best = ConditionalDCGANGenerator(num_classes=num_classes).to(device)
    opt = torch.optim.Adam(Gc_best.parameters(), lr=0.0002)
    load_checkpoint(Gc_best, opt, "oct_cgan_best_gen.pth")
    Gc_best.eval()

    class_names = ["Normal", "CNV", "DME", "Drusen"]
    print("\nGenerating class-specific images...")
    with torch.no_grad():
        noise = torch.randn(64, 100).to(device)
        for c in range(num_classes):
            labels = torch.full((64,), c, dtype=torch.long).to(device)
            fake_class = Gc_best(noise, labels)
            save_image_grid(fake_class.cpu(), f"oct_cgan_class_{c}.png")
            print(f"  Class {c} ({class_names[c]}): saved")

    print("\n" + "="*70)
    print("PART 2.1 COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nFinal Unconditional FID: {fid:.2f}")

if __name__ == "__main__": run()
