"""
Evaluation metrics: FID, MMD, PCA/t-SNE, and helper to collect real images.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image.fid import FrechetInceptionDistance
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def prepare_fid_input(images):
    """
    Converts GAN output (range [-1, 1] or [0,1]) to FID input (uint8, 3x299x299).
    Handles [-1, 1] correctly.
    """
    if isinstance(images, np.ndarray):
        images = torch.tensor(images, dtype=torch.float32)

    # If images are in [-1,1] (standard GAN output), scale to [0,1]
    if images.min() < 0:
        images = (images + 1) / 2
    images = images.clamp(0, 1)

    # Resize to 299x299 (bilinear)
    images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)

    # Convert grayscale to RGB (repeat channels)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)

    # Scale to [0, 255] and convert to uint8
    images = (images * 255).to(torch.uint8)
    return images

def calculate_fid(real_images, fake_images):
    real = prepare_fid_input(real_images)
    fake = prepare_fid_input(fake_images)
    fid = FrechetInceptionDistance(feature=2048)
    fid.update(real, real=True)
    fid.update(fake, real=False)
    return float(fid.compute())

def get_real_images(dataloader, n=1000):
    """Collect exactly n real images from a dataloader."""
    images = []
    for batch, _ in dataloader:
        images.append(batch)
        if sum(x.size(0) for x in images) >= n:
            break
    return torch.cat(images, dim=0)[:n]

def calculate_mmd(real, fake, sigma=1.0):
    """RBF MMD for 2D data."""
    real = torch.tensor(real, dtype=torch.float32)
    fake = torch.tensor(fake, dtype=torch.float32)
    def kernel(X,Y):
        dist = torch.cdist(X, Y, p=2)**2
        return torch.exp(-dist / (2*sigma**2))
    K_xx = kernel(real, real)
    K_yy = kernel(fake, fake)
    K_xy = kernel(real, fake)
    return (K_xx.mean() + K_yy.mean() - 2*K_xy.mean()).item()

def plot_pca_tsne(real_data, fake_data, save_prefix="pca_tsne"):
    n = min(5000, len(real_data))
    real_sample = real_data[:n]
    fake_sample = fake_data[:n]
    combined = np.vstack([real_sample, fake_sample])
    labels = ['Real']*n + ['Fake']*n

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(combined)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_result = tsne.fit_transform(combined)

    fig, axes = plt.subplots(1,2,figsize=(14,6))
    axes[0].scatter(pca_result[:n,0], pca_result[:n,1], c='blue', alpha=0.4, label='Real', s=5)
    axes[0].scatter(pca_result[n:,0], pca_result[n:,1], c='red', alpha=0.4, label='Fake', s=5)
    axes[0].set_title('PCA')
    axes[0].legend()
    axes[1].scatter(tsne_result[:n,0], tsne_result[:n,1], c='blue', alpha=0.4, label='Real', s=5)
    axes[1].scatter(tsne_result[n:,0], tsne_result[n:,1], c='red', alpha=0.4, label='Fake', s=5)
    axes[1].set_title('t-SNE')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_pca_tsne.png", dpi=150)
    plt.close()
