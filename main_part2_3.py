"""
Part 2.3: QuickDraw DCGAN (birthday cake mandatory) + extra categories.
FULL VERSION: 100 epochs for proper training.
"""
import torch, os, requests
from models.gan_models import DCGANGenerator, DCGANDiscriminator
from data_loading.data_loaders import get_quickdraw_loader, visualise_real_sketches
from training.trainers import train_dcgan
from evaluation.eval_metrics import calculate_fid, get_real_images
from utils.helpers import set_seed, get_device, load_checkpoint, save_image_grid, plot_real_vs_fake

def download_if_missing(url, local_path):
    if not os.path.exists(local_path):
        print(f"Downloading {os.path.basename(local_path)}...")
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        response = requests.get(url)
        with open(local_path, 'wb') as f:
            f.write(response.content)
        print("Download complete.")

def run():
    set_seed()
    device = get_device()
    base = "./data/quickdraw/"
    
    print("="*70)
    print("PART 2.3 - QUICKDRAW DCGAN (FULL TRAINING)")
    print("="*70)
    print(f"Using device: {device}")

    # Download birthday cake if missing
    cake_url = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories/birthday%20cake.ndjson"
    cake_path = os.path.join(base, "birthday_cake.ndjson")
    download_if_missing(cake_url, cake_path)

    categories = ["birthday_cake", "cat", "house"]
    for cat in categories:
        fpath = os.path.join(base, cat + ".ndjson")
        if not os.path.exists(fpath):
            if cat == "birthday_cake":
                # Try alternate filename
                alt_path = os.path.join(base, "birthday%20cake.ndjson")
                if os.path.exists(alt_path):
                    import shutil
                    shutil.copy(alt_path, fpath)
                    print(f"Copied {alt_path} to {fpath}")
                else:
                    raise FileNotFoundError(f"Mandatory file {fpath} missing.")
            else:
                print(f"Optional category {cat} not found. Skipping.")
                continue

        print(f"\n{'='*50}")
        print(f"Category: {cat}")
        print('='*50)
        
        visualise_real_sketches(fpath, n=8, save_path=f"quickdraw_{cat}_real_samples.png")
        
        # Use 5,000 samples (good balance)
        loader = get_quickdraw_loader(fpath, batch_size=64, n_samples=5000)

        G = DCGANGenerator().to(device)
        D = DCGANDiscriminator().to(device)
        G, D, _, _, _ = train_dcgan(
            G, D, loader,
            epochs=100,  # Full training
            save_prefix=f"quickdraw_{cat}",
            conditional=False,
            patience=10
        )

        G_best = DCGANGenerator().to(device)
        opt = torch.optim.Adam(G_best.parameters(), lr=0.0002)
        load_checkpoint(G_best, opt, f"quickdraw_{cat}_best_gen.pth")

        with torch.no_grad():
            fake = G_best(torch.randn(1000, 100).to(device)).cpu()
        real = get_real_images(loader, n=1000)

        fid = calculate_fid(real.numpy(), fake.numpy())
        print(f"\nFID for {cat}: {fid:.2f}")
        save_image_grid(fake[:64], f"quickdraw_{cat}_fake_grid.png")
        plot_real_vs_fake(real, fake, f"quickdraw_{cat}_real_vs_fake.png")

    print("\n" + "="*70)
    print("PART 2.3 COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__": run()
