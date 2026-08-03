"""
Show results from existing checkpoints without retraining.
"""
import torch
from models.gan_models import DCGANGenerator
from utils.helpers import load_checkpoint, save_image_grid, get_device
from evaluation.eval_metrics import get_real_images, calculate_fid
from data_loading.data_loaders import get_octmnist_loaders

device = get_device()

# Part 2.1 - OCTMNIST
print("="*60)
print("OCTMNIST Results (from checkpoints)")
print("="*60)

_, _, test_loader = get_octmnist_loaders(batch_size=128)

G = DCGANGenerator().to(device)
opt = torch.optim.Adam(G.parameters(), lr=0.0002)
load_checkpoint(G, opt, "oct_dcgan_best_gen.pth")

with torch.no_grad():
    fake = G(torch.randn(1000, 100).to(device)).cpu()

real = get_real_images(test_loader, n=1000)
fid = calculate_fid(real.numpy(), fake.numpy())

print(f"FID Score: {fid:.2f}")
print("Generated images saved: oct_dcgan_fake_grid.png")
save_image_grid(fake[:64], "oct_dcgan_fake_grid.png")

print("\n✅ Done! All figures regenerated from checkpoints.")
