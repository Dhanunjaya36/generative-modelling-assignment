"""
All GAN architectures: MLP, DCGAN, Conditional DCGAN, Tabular.
"""
import torch
import torch.nn as nn

# ===== Part 1 =====
class MLPGenerator(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32, output_dim=2, use_bn=False):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_bn: layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_bn: layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)
    def forward(self, z): return self.model(z)

class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.model(x)

# ===== Part 2.1 & 2.3 (DCGAN for 32x32 images) =====
class DCGANGenerator(nn.Module):
    def __init__(self, latent_dim=100, feature_dim=64, img_channels=1):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, feature_dim*4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_dim*4), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim*4, feature_dim*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*2), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim*2, feature_dim, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z):
        z = z.view(z.size(0), -1, 1, 1)
        return self.model(z)

class DCGANDiscriminator(nn.Module):
    def __init__(self, img_channels=1, feature_dim=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(img_channels, feature_dim, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_dim, feature_dim*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_dim*2, feature_dim*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_dim*4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        # Flatten the output to [batch, 1]
        return self.model(x).view(x.size(0), -1)

# Conditional DCGAN (both G and D conditioned)
class ConditionalDCGANGenerator(nn.Module):
    def __init__(self, latent_dim=100, num_classes=4, feature_dim=64, img_channels=1):
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, latent_dim)
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim*2, feature_dim*4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_dim*4), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim*4, feature_dim*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*2), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim*2, feature_dim, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim), nn.ReLU(True),
            nn.ConvTranspose2d(feature_dim, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z, labels):
        label_emb = self.label_embed(labels)
        z_combined = torch.cat([z, label_emb], dim=1)
        z_combined = z_combined.view(z_combined.size(0), -1, 1, 1)
        return self.model(z_combined)

class ConditionalDCGANDiscriminator(nn.Module):
    def __init__(self, num_classes=4, img_channels=1, feature_dim=64):
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, feature_dim*4)
        self.conv1 = nn.Sequential(
            nn.Conv2d(img_channels, feature_dim, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(feature_dim + feature_dim*4, feature_dim*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*2), nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(feature_dim*2, feature_dim*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_dim*4), nn.LeakyReLU(0.2, inplace=True)
        )
        self.final = nn.Sequential(
            nn.Conv2d(feature_dim*4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x, labels):
        h = self.conv1(x)
        label_emb = self.label_embed(labels)
        label_emb = label_emb.view(label_emb.size(0), -1, 1, 1)
        label_emb = label_emb.repeat(1, 1, h.size(2), h.size(3))
        h = torch.cat([h, label_emb], dim=1)
        h = self.conv2(h)
        h = self.conv3(h)
        # Flatten the output to [batch, 1]
        return self.final(h).view(x.size(0), -1)

# ===== Part 2.2 (Tabular) =====
class TabularGenerator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, output_dim), nn.Tanh()
        )
    def forward(self, z): return self.model(z)

class TabularDiscriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(128, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.model(x)
