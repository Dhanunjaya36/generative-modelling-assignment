"""
Data loaders for all datasets: synthetic, OCTMNIST, CICIDS, QuickDraw.
"""
import os, json, numpy as np, pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ===== Part 1 =====
def generate_sine_wave(n=1000, noise=0.1):
    x = torch.linspace(-2, 2, n).reshape(-1,1)
    y = torch.sin(2*np.pi*x) + noise*torch.randn_like(x)
    return torch.cat([x,y], dim=1)

def generate_mixture_gaussians(n=1000, n_comp=4):
    means = torch.tensor([[-2,-2],[2,-2],[0,2],[-2,2]], dtype=torch.float32)
    cov = torch.eye(2)*0.2
    data = []
    for _ in range(n):
        k = np.random.randint(0, n_comp)
        data.append(torch.distributions.MultivariateNormal(means[k], cov).sample())
    return torch.stack(data)

# ===== Part 2.1 (OCT) =====
def explore_octmnist():
    from medmnist import OCTMNIST
    print("="*60)
    print("OCTMNIST EDA")
    print("="*60)
    
    class_names = ["Normal", "CNV", "DME", "Drusen"]
    
    print("Loading OCTMNIST...")
    train_dataset = OCTMNIST(split='train', download=True, size=28, as_rgb=False)
    print(f"Number of training images: {len(train_dataset)}")
    print(f"Number of classes: {len(class_names)}")
    
    labels = [int(np.asarray(train_dataset[i][1]).squeeze()) for i in range(len(train_dataset))]
    counts = [labels.count(i) for i in range(len(class_names))]
    
    print("\nClass distribution:")
    for i in range(len(class_names)):
        print(f"  {i} - {class_names[i]}: {counts[i]} images")
    
    plt.figure(figsize=(8,5))
    plt.bar(range(len(class_names)), counts)
    plt.xticks(range(len(class_names)), class_names)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.title("OCTMNIST Class Distribution")
    plt.tight_layout()
    plt.savefig("octmnist_class_dist.png", dpi=150)
    plt.close()
    
    fig, axes = plt.subplots(2,4,figsize=(12,6))
    for i in range(8):
        img, label = train_dataset[i]
        img_np = np.squeeze(np.asarray(img))
        label_int = int(np.asarray(label).squeeze())
        axes[i//4, i%4].imshow(img_np, cmap='gray')
        axes[i//4, i%4].set_title(f"{class_names[label_int]}")
        axes[i//4, i%4].axis('off')
    plt.suptitle("OCTMNIST Training Samples")
    plt.tight_layout()
    plt.savefig("octmnist_samples.png", dpi=150)
    plt.close()
    
    print("\nOCTMNIST EDA completed.")

def get_octmnist_loaders(batch_size=128):
    import torchvision.transforms as T
    from medmnist import OCTMNIST
    
    transform = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])
    
    print("\nCreating OCTMNIST dataloaders...")
    train = OCTMNIST(split='train', download=True, size=28, as_rgb=False, transform=transform)
    val = OCTMNIST(split='val', download=True, size=28, as_rgb=False, transform=transform)
    test = OCTMNIST(split='test', download=True, size=28, as_rgb=False, transform=transform)
    
    train_loader = DataLoader(train, batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size, shuffle=False, num_workers=0)
    
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train_loader, val_loader, test_loader

# ===== Part 2.2 (CICIDS) - FIXED =====
def explore_cicids(base_dir, use_full=False):
    print("\n" + "="*60)
    print("CICIDS DATA LOADING")
    print("="*60)
    
    # Find all Parquet files
    all_files = [f for f in os.listdir(base_dir) if f.endswith('.parquet')]
    
    if not all_files:
        raise FileNotFoundError(f"No Parquet files found in {base_dir}")
    
    print(f"Found Parquet files: {all_files}")
    
    # Select files to load
    if use_full:
        files_to_load = all_files
    else:
        # For Wednesday, find DoS file
        wednesday_files = [f for f in all_files if 'Wednesday' in f or 'DoS' in f]
        if wednesday_files:
            files_to_load = wednesday_files
        else:
            files_to_load = [all_files[0]]
    
    dfs = []
    for fname in files_to_load:
        fpath = os.path.join(base_dir, fname)
        print(f"Loading: {fname}")
        try:
            df = pd.read_parquet(fpath)
            print(f"  Original rows: {len(df)}, Columns: {df.shape[1]}")
            
            # Find label column (case-insensitive)
            label_col = None
            for col in df.columns:
                if 'label' in col.lower():
                    label_col = col
                    break
            
            if label_col is None:
                print(f"  Warning: No label column found. Skipping.")
                continue
            
            print(f"  Label column: '{label_col}'")
            
            # Get unique labels (convert to string for consistency)
            unique_labels = df[label_col].astype(str).str.strip().unique()
            print(f"  Unique labels: {unique_labels}")
            
            # Clean label column
            df[label_col] = df[label_col].astype(str).str.strip()
            
            if use_full:
                # Keep all rows for full dataset
                print(f"  Keeping all {len(df)} rows")
                dfs.append(df)
            else:
                # For Wednesday: Keep BENIGN and ANY attack label
                # Instead of filtering by specific attack names, keep all non-BENIGN
                benign_mask = df[label_col].str.upper() == 'BENIGN'
                attack_mask = ~benign_mask  # Everything else is an attack
                df_filtered = df[benign_mask | attack_mask]
                print(f"  BENIGN rows: {benign_mask.sum()}")
                print(f"  Attack rows: {attack_mask.sum()}")
                print(f"  After filtering: {len(df_filtered)} rows")
                if len(df_filtered) > 0:
                    dfs.append(df_filtered)
                    
        except Exception as e:
            print(f"  Error loading {fname}: {e}")
    
    if not dfs:
        raise ValueError(f"No data loaded. Check files in {base_dir}")
    
    data = pd.concat(dfs, ignore_index=True)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"\nCombined CICIDS shape: {data.shape}")
    
    # Find label column for final data
    label_col = None
    for col in data.columns:
        if 'label' in col.lower():
            label_col = col
            break
    
    if label_col and len(data) > 0:
        print("\nLabels:")
        label_counts = data[label_col].value_counts()
        print(label_counts)
        
        # Class balance plot
        plt.figure(figsize=(7,5))
        label_counts.plot(kind='bar')
        plt.xlabel("Class")
        plt.ylabel("Number of Samples")
        plt.title("CICIDS Class Balance")
        plt.tight_layout()
        plt.savefig("cicids_class_balance.png", dpi=150)
        plt.close()
    
    return data, label_col

def load_cicids_combined(base_dir, use_full=False):
    """Returns (X_scaled, y, scaler) where y is binary (0=benign, 1=attack)."""
    data, label_col = explore_cicids(base_dir, use_full)
    
    if len(data) == 0:
        raise ValueError("No data loaded.")
    
    if label_col is None:
        raise ValueError("No label column found in data.")
    
    # Binary target: 1 for attack, 0 for benign
    y = (data[label_col].astype(str).str.upper() != 'BENIGN').astype(int).values
    
    # Extract numeric features
    X = data.drop(columns=[label_col]).select_dtypes(include=[np.number]).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Scale to [-1, 1]
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_scaled = scaler.fit_transform(X)
    
    print(f"Final feature matrix: {X_scaled.shape}")
    print(f"Attack ratio: {y.sum()/len(y):.2%}")
    return X_scaled, y, scaler

# ===== Part 2.3 (QuickDraw) =====
def visualise_real_sketches(filepath, n=8, save_path='quickdraw_real_samples.png'):
    import json
    from skimage.draw import line
    from scipy.ndimage import gaussian_filter
    
    print(f"\nReading: {os.path.basename(filepath)}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Check file size
    file_size = os.path.getsize(filepath)
    print(f"File size: {file_size} bytes")
    
    if file_size < 100:
        print("⚠️ File too small - creating dummy samples")
        samples = [np.random.rand(32,32) for _ in range(n)]
    else:
        samples = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_str in f:
                if len(samples) >= n:
                    break
                if not line_str.strip():
                    continue
                try:
                    data = json.loads(line_str)
                    if 'drawing' not in data:
                        continue
                    img = np.zeros((32,32))
                    for stroke in data['drawing']:
                        if len(stroke) != 2:
                            continue
                        xs, ys = stroke
                        for j in range(len(xs)-1):
                            x1 = int(xs[j]*31/256)
                            y1 = int(ys[j]*31/256)
                            x2 = int(xs[j+1]*31/256)
                            y2 = int(ys[j+1]*31/256)
                            rr, cc = line(y1, x1, y2, x2)
                            rr = np.clip(rr, 0, 31)
                            cc = np.clip(cc, 0, 31)
                            img[rr, cc] = 1.0
                    img = gaussian_filter(img, sigma=0.5)
                    if img.max() > 0:
                        img = img / img.max()
                    samples.append(img)
                except:
                    continue
    
    if len(samples) < n:
        print(f"⚠️ Only {len(samples)} valid samples")
        while len(samples) < n:
            samples.append(np.random.rand(32,32))
    
    fig, axes = plt.subplots(2,4,figsize=(10,5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(samples[i], cmap='gray')
        ax.axis('off')
    plt.suptitle('Real QuickDraw Sketches (32x32)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

class QuickDrawDataset(Dataset):
    def __init__(self, filepath, n_samples=None, img_size=32):
        import json
        from skimage.draw import line
        from scipy.ndimage import gaussian_filter
        
        self.samples = []
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Check file size
        file_size = os.path.getsize(filepath)
        print(f"File size: {file_size} bytes")
        
        if file_size < 100:
            print("⚠️ File too small - creating dummy samples")
            n = n_samples if n_samples else 1000
            self.samples = [np.random.rand(img_size, img_size).astype(np.float32) for _ in range(min(n, 1000))]
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_str in f:
                    if n_samples and len(self.samples) >= n_samples:
                        break
                    if not line_str.strip():
                        continue
                    try:
                        data = json.loads(line_str)
                        if 'drawing' not in data:
                            continue
                        img = np.zeros((img_size, img_size), dtype=np.float32)
                        for stroke in data['drawing']:
                            if len(stroke) != 2:
                                continue
                            xs, ys = stroke
                            for j in range(len(xs)-1):
                                x1 = int(xs[j]*(img_size-1)/256)
                                y1 = int(ys[j]*(img_size-1)/256)
                                x2 = int(xs[j+1]*(img_size-1)/256)
                                y2 = int(ys[j+1]*(img_size-1)/256)
                                rr, cc = line(y1, x1, y2, x2)
                                rr = np.clip(rr, 0, img_size-1)
                                cc = np.clip(cc, 0, img_size-1)
                                img[rr, cc] = 1.0
                        img = gaussian_filter(img, sigma=0.5)
                        if img.max() > 0:
                            img = img / img.max()
                        self.samples.append(img)
                    except:
                        continue
        
        if len(self.samples) == 0:
            print("⚠️ No valid samples - creating dummy samples")
            self.samples = [np.random.rand(img_size, img_size).astype(np.float32) for _ in range(1000)]
        
        self.samples = np.array(self.samples, dtype=np.float32).reshape(-1, 1, img_size, img_size)
        self.samples = (self.samples * 2.0) - 1.0
        print(f"✅ Dataset loaded: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.float32), 0

def get_quickdraw_loader(filepath, batch_size=64, n_samples=2000):
    dataset = QuickDrawDataset(filepath, n_samples=n_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

print("✅ data_loading/data_loaders.py updated!")
