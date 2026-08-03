"""
Shared utilities for reproducibility, plotting, and checkpointing.
"""
import os, random, numpy as np, torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, path):
    ckpt = torch.load(path, map_location=get_device())
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    return ckpt['epoch'], ckpt['loss']

def plot_losses(g_losses, d_losses, title, save_path):
    plt.figure(figsize=(10,5))
    plt.plot(g_losses, label='Generator', alpha=0.7)
    plt.plot(d_losses, label='Discriminator', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def save_image_grid(images, path, nrow=8):
    if isinstance(images, np.ndarray):
        images = torch.from_numpy(images)
    if images.ndim == 3:
        images = images.unsqueeze(1)
    grid = make_grid(images, nrow=nrow, normalize=True, pad_value=1)
    plt.figure(figsize=(10,10))
    plt.imshow(grid.permute(1,2,0).cpu().numpy(), cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_real_vs_fake(real_imgs, fake_imgs, save_path, n=8):
    real_imgs = real_imgs[:n]
    fake_imgs = fake_imgs[:n]
    fig, axes = plt.subplots(2, n, figsize=(2*n, 4))
    for i in range(n):
        axes[0,i].imshow(real_imgs[i].squeeze(), cmap='gray')
        axes[0,i].axis('off')
        axes[1,i].imshow(fake_imgs[i].squeeze(), cmap='gray')
        axes[1,i].axis('off')
    axes[0, n//2].set_title('Real', fontsize=14)
    axes[1, n//2].set_title('Fake', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
