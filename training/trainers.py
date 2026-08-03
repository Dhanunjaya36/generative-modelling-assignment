"""
Training functions for all GAN types with early stopping and checkpointing.
"""
import torch, torch.nn as nn, torch.optim as optim, numpy as np
from tqdm import tqdm
from utils.helpers import save_checkpoint, plot_losses, get_device
from evaluation.eval_metrics import calculate_mmd, calculate_fid, get_real_images

device = get_device()

def train_mlp_gan(G, D, real_data, epochs=200, batch_size=64, lr=0.001,
                  latent_dim=2, save_prefix="mlp", patience=5):
    g_opt = optim.Adam(G.parameters(), lr=lr)
    d_opt = optim.Adam(D.parameters(), lr=lr)
    crit = nn.BCELoss()
    g_losses, d_losses, mmd_scores = [], [], []
    best_mmd = float('inf')
    wait = 0
    n_batches = len(real_data)//batch_size
    for epoch in range(epochs):
        perm = torch.randperm(len(real_data))
        epoch_g, epoch_d = 0,0
        for i in range(n_batches):
            batch = real_data[perm[i*batch_size:(i+1)*batch_size]].to(device)
            bs = len(batch)
            real_l = torch.ones(bs,1).to(device)
            fake_l = torch.zeros(bs,1).to(device)
            # Discriminator
            d_opt.zero_grad()
            d_loss_real = crit(D(batch), real_l)
            z = torch.randn(bs, latent_dim).to(device)
            fake = G(z)
            d_loss_fake = crit(D(fake.detach()), fake_l)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward(); d_opt.step()
            # Generator
            g_opt.zero_grad()
            z = torch.randn(bs, latent_dim).to(device)
            fake = G(z)
            g_loss = crit(D(fake), real_l)
            g_loss.backward(); g_opt.step()
            epoch_g += g_loss.item(); epoch_d += d_loss.item()
        avg_g = epoch_g/n_batches; avg_d = epoch_d/n_batches
        g_losses.append(avg_g); d_losses.append(avg_d)
        if (epoch+1) % 10 == 0:
            with torch.no_grad():
                z = torch.randn(2000, latent_dim).to(device)
                fake_samples = G(z).cpu().numpy()
                real_samples = real_data[:2000].cpu().numpy()
            mmd = calculate_mmd(real_samples, fake_samples)
            mmd_scores.append(mmd)
            print(f"Epoch {epoch+1:3d} | G:{avg_g:.4f} D:{avg_d:.4f} MMD:{mmd:.4f}")
            if mmd < best_mmd:
                best_mmd = mmd
                save_checkpoint(G, g_opt, epoch, avg_g, f"{save_prefix}_best_gen.pth")
                save_checkpoint(D, d_opt, epoch, avg_d, f"{save_prefix}_best_disc.pth")
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stop at epoch {epoch+1}")
                    break
    plot_losses(g_losses, d_losses, "MLP GAN Losses", f"{save_prefix}_losses.png")
    return G, D, g_losses, d_losses, mmd_scores

def train_dcgan(G, D, dataloader, epochs=100, latent_dim=100, lr=0.0002,
                save_prefix="dcgan", conditional=False, num_classes=None, patience=3):
    from utils.helpers import load_checkpoint
    g_opt = optim.Adam(G.parameters(), lr=lr, betas=(0.5,0.999))
    d_opt = optim.Adam(D.parameters(), lr=lr, betas=(0.5,0.999))
    crit = nn.BCELoss()
    g_losses, d_losses, fid_scores = [], [], []
    best_fid = float('inf')
    wait = 0
    # Collect 1000 real images for FID
    real_batch = get_real_images(dataloader, n=1000).to(device)
    fixed_noise = torch.randn(64, latent_dim).to(device)
    fixed_labels = None
    if conditional and num_classes:
        fixed_labels = torch.randint(0, num_classes, (64,)).to(device)

    for epoch in range(epochs):
        epoch_g, epoch_d = 0,0
        n_batches = len(dataloader)
        for real_imgs, labels in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            bs = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            labels = labels.to(device).squeeze()
            real_l = torch.ones(bs,1).to(device)
            fake_l = torch.zeros(bs,1).to(device)
            # Discriminator
            d_opt.zero_grad()
            if conditional:
                d_loss_real = crit(D(real_imgs, labels), real_l)
            else:
                d_loss_real = crit(D(real_imgs), real_l)
            z = torch.randn(bs, latent_dim).to(device)
            if conditional:
                fake_imgs = G(z, labels)
                d_loss_fake = crit(D(fake_imgs.detach(), labels), fake_l)
            else:
                fake_imgs = G(z)
                d_loss_fake = crit(D(fake_imgs.detach()), fake_l)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward(); d_opt.step()
            # Generator
            g_opt.zero_grad()
            z = torch.randn(bs, latent_dim).to(device)
            if conditional:
                fake_imgs = G(z, labels)
                g_loss = crit(D(fake_imgs, labels), real_l)
            else:
                fake_imgs = G(z)
                g_loss = crit(D(fake_imgs), real_l)
            g_loss.backward(); g_opt.step()
            epoch_g += g_loss.item(); epoch_d += d_loss.item()
        avg_g = epoch_g/n_batches; avg_d = epoch_d/n_batches
        g_losses.append(avg_g); d_losses.append(avg_d)
        if (epoch+1) % 10 == 0:
            with torch.no_grad():
                if conditional:
                    fake_grid = G(fixed_noise, fixed_labels)
                else:
                    fake_grid = G(fixed_noise)
            from utils.helpers import save_image_grid
            save_image_grid(fake_grid.cpu(), f"{save_prefix}_epoch_{epoch+1:03d}.png")
            # FID
            with torch.no_grad():
                if conditional:
                    fake_fid = G(torch.randn(1000, latent_dim).to(device),
                                  torch.randint(0, num_classes, (1000,)).to(device)).cpu()
                else:
                    fake_fid = G(torch.randn(1000, latent_dim).to(device)).cpu()
            fid = calculate_fid(real_batch.cpu().numpy(), fake_fid.numpy())
            fid_scores.append(fid)
            print(f"Epoch {epoch+1} FID: {fid:.2f}")
            if fid < best_fid:
                best_fid = fid
                save_checkpoint(G, g_opt, epoch, avg_g, f"{save_prefix}_best_gen.pth")
                save_checkpoint(D, d_opt, epoch, avg_d, f"{save_prefix}_best_disc.pth")
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stop at epoch {epoch+1}")
                    break
    plot_losses(g_losses, d_losses, f"{'Conditional ' if conditional else ''}DCGAN Losses",
                f"{save_prefix}_losses.png")
    return G, D, g_losses, d_losses, fid_scores

def train_tabular_gan(G, D, real_data, epochs=200, batch_size=256, latent_dim=64,
                      lr=0.0002, save_prefix="tabular", patience=5):
    real_data = torch.tensor(real_data, dtype=torch.float32).to(device)
    g_opt = optim.Adam(G.parameters(), lr=lr, betas=(0.5,0.999))
    d_opt = optim.Adam(D.parameters(), lr=lr, betas=(0.5,0.999))
    crit = nn.BCELoss()
    g_losses, d_losses = [], []
    best_g_loss = float('inf')
    wait = 0
    n_batches = len(real_data)//batch_size
    for epoch in range(epochs):
        perm = torch.randperm(len(real_data))
        epoch_g, epoch_d = 0,0
        for i in range(n_batches):
            batch = real_data[perm[i*batch_size:(i+1)*batch_size]]
            bs = len(batch)
            real_l = torch.ones(bs,1).to(device)
            fake_l = torch.zeros(bs,1).to(device)
            d_opt.zero_grad()
            d_loss_real = crit(D(batch), real_l)
            z = torch.randn(bs, latent_dim).to(device)
            fake = G(z)
            d_loss_fake = crit(D(fake.detach()), fake_l)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward(); d_opt.step()
            g_opt.zero_grad()
            z = torch.randn(bs, latent_dim).to(device)
            fake = G(z)
            g_loss = crit(D(fake), real_l)
            g_loss.backward(); g_opt.step()
            epoch_g += g_loss.item(); epoch_d += d_loss.item()
        avg_g = epoch_g/n_batches; avg_d = epoch_d/n_batches
        g_losses.append(avg_g); d_losses.append(avg_d)
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1} | G:{avg_g:.4f} D:{avg_d:.4f}")
            if avg_g < best_g_loss:
                best_g_loss = avg_g
                save_checkpoint(G, g_opt, epoch, avg_g, f"{save_prefix}_best_gen.pth")
                save_checkpoint(D, d_opt, epoch, avg_d, f"{save_prefix}_best_disc.pth")
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stop at epoch {epoch+1}")
                    break
    plot_losses(g_losses, d_losses, "Tabular GAN Losses", f"{save_prefix}_losses.png")
    return G, D, g_losses, d_losses
