# 🧠 Generative Modelling Case Study

## Generative Adversarial Networks for Synthetic Data Generation

### Applications in Medical Imaging, Cybersecurity, and Creative AI

---

**Author:** Dhanunjaya Rao Thandra  
**Student Registration Number (SRN):** 23096219  
**Module:** 7PAM2016-0509-2025 - Advanced Research Topics in Data Science  
**Department:** Physics, Astronomy and Mathematics  
**Institution:** University of Hertfordshire  
**Submission Date:** August 2026  

---

## 📋 Table of Contents

1. [Overview](#-overview)
2. [Assignment Objectives](#-assignment-objectives)
3. [Project Structure](#-project-structure)
4. [Key Results](#-key-results)
5. [Installation Guide](#-installation-guide)
6. [Datasets](#-datasets)
7. [Running the Code](#-running-the-code)
8. [Output Files](#-output-files)
9. [Methodology Deep Dive](#-methodology-deep-dive)
10. [Report](#-report)
11. [References](#-references)
12. [Author Information](#-author-information)

---

## 📋 Overview

This repository contains the complete implementation for the Generative Modelling Case Study assignment. The project implements **Generative Adversarial Networks (GANs)** across four distinct domains, exploring their versatility and limitations in generating synthetic data.

### Why GANs?

Generative Adversarial Networks, introduced by Goodfellow et al. (2014), represent one of the most elegant frameworks in machine learning. Two neural networks—a Generator and a Discriminator—engage in a competitive game where:

- **Generator (G):** Attempts to produce realistic samples from random noise
- **Discriminator (D):** Tries to distinguish real samples from generated ones

Through this adversarial process, both networks improve, and the Generator ultimately learns to produce convincing synthetic data.

### Applications Covered

| Part | Domain | Dataset | Architecture | Purpose |
|------|--------|---------|--------------|---------|
| **Part 1** | Synthetic Data | 2D Distributions | MLP GAN | Understanding GAN mechanics |
| **Part 2.1** | Medical Imaging | OCTMNIST | DCGAN | Generate synthetic retinal scans |
| **Part 2.2** | Cybersecurity | CICIDS 2017 | Tabular GAN | Generate synthetic network traffic |
| **Part 2.3** | Creative AI | QuickDraw | DCGAN | Generate synthetic sketches |

---

## 🎯 Assignment Objectives

### Part 1: Building and Understanding GANs from Scratch

**Objective:** Reinforce learning from tutorials by implementing GANs from scratch using PyTorch.

**Tasks:**
1. ✅ Reproduce the sine-wave GAN from the tutorial
2. ✅ Create a new 2D distribution (Mixture of Gaussians)
3. ✅ Modify the GAN architecture (added Batch Normalisation)
4. ✅ Visually compare original and modified architectures
5. ✅ Evaluate using MMD (Maximum Mean Discrepancy)

### Part 2.1: OCTMNIST Medical Imaging

**Objective:** Train a DCGAN to generate synthetic retinal images.

**Tasks:**
1. ✅ Load and explore OCTMNIST dataset (class distribution, sample images)
2. ✅ Build DCGAN architecture using PyTorch
3. ✅ Train GAN on the dataset (100 epochs)
4. ✅ Generate fake retinal images
5. ✅ Compare real vs fake using FID (Fréchet Inception Distance)
6. ✅ Reflect on synthetic data quality

**Extension (Extra Credit):**
7. ✅ Implement conditional GAN (cGAN) conditioned on class
8. ✅ Generate class-specific images on demand

### Part 2.2: Cybersecurity – CICIDS 2017

**Objective:** Use a GAN to generate synthetic network traffic samples.

**Tasks:**
1. ✅ Load and explore CICIDS 2017 dataset (combine multiple days)
2. ✅ Understand features and class balance
3. ✅ Build Tabular GAN for feature vector generation
4. ✅ Train on benign and DoS attacks (Wednesday file only)
5. ✅ Monitor training loss curves
6. ✅ Use PCA/t-SNE to visualise real vs generated features
7. ✅ Evaluate synthetic data alignment with real distribution

**Extension (Extra Credit):**
8. ✅ Expand analysis to full CICIDS dataset (all days)
9. ✅ Discuss generalisation to different attack types

### Part 2.3: QuickDraw Creative AI

**Objective:** Train a DCGAN to generate realistic birthday cake sketches.

**Tasks:**
1. ✅ Download and explore QuickDraw birthday cake category
2. ✅ Visualise sample sketches
3. ✅ Build and train DCGAN for sketch generation
4. ✅ Track training metrics and visual outputs
5. ✅ Generate fake birthday cake sketches
6. ✅ Compare real vs fake using FID

**Extension (Extra Credit):**
7. ✅ Explore and generate samples from other categories (cat, house)
8. ✅ Discuss model performance across different classes and sketch complexity

---

## 📁 Project Structure
generative_modelling_assignment/
│
├── 📂 data/ # Dataset directory
│ ├── 📂 cicids/ # CICIDS 2017 Parquet files
│ │ ├── Benign-Monday-no-metadata.parquet # 458,831 rows (BENIGN only)
│ │ ├── Bruteforce-Tuesday-no-metadata.parquet # 389,714 rows
│ │ ├── DoS-Wednesday-no-metadata.parquet # 584,991 rows (Main task)
│ │ ├── Infiltration-Thursday-no-metadata.parquet # 207,630 rows
│ │ ├── WebAttacks-Thursday-no-metadata.parquet # 155,820 rows
│ │ ├── DDoS-Friday-no-metadata.parquet # 221,264 rows
│ │ ├── Botnet-Friday-no-metadata.parquet # 176,038 rows
│ │ └── Portscan-Friday-no-metadata.parquet # 119,522 rows
│ └── 📂 quickdraw/ # QuickDraw NDJSON files
│ ├── birthday_cake.ndjson # 71.6 MB (Mandatory)
│ ├── cat.ndjson # 76.7 MB (Extension)
│ └── house.ndjson # 48.2 MB (Extension)
│
├── 📂 models/ # All GAN architectures
│ └── gan_models.py # Contains 8 model classes
│ ├── MLPGenerator # Part 1: 2D data generator
│ ├── MLPDiscriminator # Part 1: 2D data discriminator
│ ├── DCGANGenerator # Part 2.1 & 2.3: Image generator
│ ├── DCGANDiscriminator # Part 2.1 & 2.3: Image discriminator
│ ├── ConditionalDCGANGenerator # Extension: Class-conditioned generator
│ ├── ConditionalDCGANDiscriminator # Extension: Class-conditioned discriminator
│ ├── TabularGenerator # Part 2.2: Feature vector generator
│ └── TabularDiscriminator # Part 2.2: Feature vector discriminator
│
├── 📂 data_loading/ # Dataset loaders
│ └── data_loaders.py # Contains 15+ functions
│ ├── generate_sine_wave() # Sine wave dataset
│ ├── generate_mixture_gaussians() # Mixture of Gaussians dataset
│ ├── explore_octmnist() # OCTMNIST EDA
│ ├── get_octmnist_loaders() # OCTMNIST DataLoaders
│ ├── explore_cicids() # CICIDS EDA
│ ├── load_cicids_combined() # CICIDS feature loading
│ ├── visualise_real_sketches() # QuickDraw visualisation
│ └── get_quickdraw_loader() # QuickDraw DataLoader
│
├── 📂 evaluation/ # Evaluation metrics
│ └── eval_metrics.py # Contains 5 functions
│ ├── calculate_fid() # Fréchet Inception Distance
│ ├── calculate_mmd() # Maximum Mean Discrepancy
│ ├── plot_pca_tsne() # PCA/t-SNE visualisation
│ ├── get_real_images() # Extract real images from dataloader
│ └── prepare_fid_input() # Preprocess for FID calculation
│
├── 📂 training/ # Training loops
│ └── trainers.py # Contains 3 training functions
│ ├── train_mlp_gan() # Part 1 training loop
│ ├── train_dcgan() # Part 2.1 & 2.3 training loop
│ └── train_tabular_gan() # Part 2.2 training loop
│
├── 📂 utils/ # Utility functions
│ └── helpers.py # Contains 10+ helper functions
│ ├── set_seed() # Reproducibility
│ ├── get_device() # CPU/GPU detection
│ ├── save_checkpoint() # Save model weights
│ ├── load_checkpoint() # Load model weights
│ ├── plot_losses() # Plot G/D loss curves
│ ├── save_image_grid() # Save image grid
│ └── plot_real_vs_fake() # Side-by-side comparison
│
├── 📂 outputs/ # All generated outputs
│ ├── 📂 figures/ # All PNG figures
│ │ ├── part1_comparison.png
│ │ ├── octmnist_class_dist.png
│ │ ├── octmnist_samples.png
│ │ ├── oct_dcgan_fake_grid.png
│ │ ├── oct_dcgan_real_vs_fake.png
│ │ ├── oct_dcgan_losses.png
│ │ ├── oct_cgan_class_.png
│ │ ├── cicids_class_balance.png
│ │ ├── cicids_wed_losses.png
│ │ ├── cicids_wed_pca_tsne.png
│ │ ├── cicids_full_losses.png
│ │ ├── cicids_full_pca_tsne.png
│ │ ├── quickdraw_real_samples.png
│ │ ├── quickdrawfake_grid.png
│ │ └── quickdraw_real_vs_fake.png
│ └── 📂 checkpoints/ # All model checkpoints
│ ├── sine_best_gen.pth
│ ├── mixture_best_gen.pth
│ ├── mixture_mod_best_gen.pth
│ ├── oct_dcgan_best_gen.pth
│ ├── oct_cgan_best_gen.pth
│ ├── cicids_wed_best_gen.pth
│ ├── cicids_full_best_gen.pth
│ ├── quickdraw_birthday_cake_best_gen.pth
│ ├── quickdraw_cat_best_gen.pth
│ └── quickdraw_house_best_gen.pth
│
├── main_part1.py # Part 1: MLP GAN (5 min runtime)
├── main_part2_1.py # Part 2.1: OCTMNIST DCGAN (30-60 min)
├── main_part2_2.py # Part 2.2: CICIDS Tabular GAN (30-60 min)
├── main_part2_3.py # Part 2.3: QuickDraw DCGAN (30-60 min)
│
├── generate_results.py # Generate figures from checkpoints (5 min)
├── run_all.bat # Run all parts sequentially (Windows)
├── run_all.sh # Run all parts sequentially (Linux/Mac)
│
├── requirements.txt # Python dependencies
├── README.md # This file
├── .gitignore # Git ignore file
├── LICENSE # MIT License
│
└── 📂 docs/ # Documentation
├── Generative_Modelling_Case_Study_Report.pdf # Main report
├── Generative_Modelling_Case_Study_Report.docx # Main report (Word)
└── Figures/ # High-resolution figures for report

text

---

## 🏆 Key Results

### Part 1: Synthetic Data

| Dataset | Architecture | Best MMD | Epochs | Improvement |
|---------|-------------|----------|--------|-------------|
| Sine Wave | Original | 0.0805 | 200 | - |
| Mixture of Gaussians | Original | 0.2299 | 130 | - |
| Mixture of Gaussians | **Modified (BatchNorm)** | **0.0065** | 300 | **97% improvement** |

### Part 2.1: OCTMNIST

| Model | FID Score | Epochs | Quality |
|-------|-----------|--------|---------|
| Unconditional DCGAN | **75.63** | 100 | Good |
| Conditional DCGAN | 289.08 | 100 | Poor (class imbalance) |

**FID Progression:**
- Epoch 10: 183.69 → Epoch 50: 99.49 → Epoch 100: **73.98**

### Part 2.2: CICIDS

| Dataset | Samples | Attack Ratio | Generator Loss | Discriminator Loss |
|---------|---------|--------------|----------------|-------------------|
| Wednesday | 584,991 | 33.1% | 0.7715 | 1.3301 |
| Full Dataset | 2,313,810 | 14.54% | 0.7862 | 1.3138 |

### Part 2.3: QuickDraw

| Category | Complexity | Final FID | Quality |
|----------|------------|-----------|---------|
| House | Medium | **70.96** | Best |
| Birthday Cake | Medium | 75.61 | Good |
| Cat | High | 98.89 | Moderate |

---

## 🛠️ Installation Guide

### Prerequisites

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.8 | 3.10+ |
| RAM | 8GB | 16GB+ |
| Disk Space | 5GB | 10GB+ |
| GPU (Optional) | - | NVIDIA GPU with 4GB+ VRAM |

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/generative-modelling-assignment.git
cd generative-modelling-assignment
Step 2: Create Virtual Environment
Windows:

bash
python -m venv venv
venv\Scripts\activate
Linux/Mac:

bash
python3 -m venv venv
source venv/bin/activate
Step 3: Install Dependencies
bash
pip install --upgrade pip
pip install -r requirements.txt
Step 4: Install PyTorch (CUDA Optional)
GPU Installation (if you have NVIDIA GPU):

bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
CPU Installation (default):

bash
pip install torch torchvision torchaudio
Step 5: Download Datasets
CICIDS 2017 (1.5 GB)
Download from Kaggle

Place all .parquet files in data/cicids/

QuickDraw (200 MB)
Download from QuickDraw Dataset

Place .ndjson files in data/quickdraw/

OCTMNIST
Automatically downloaded by medmnist when running Part 2.1

📊 Datasets
1. CICIDS 2017
Source: Canadian Institute for Cybersecurity (Sharafaldin et al., 2018)

Description: Network intrusion detection dataset with 15 attack types and benign traffic.

Files:

Day	File	Rows	Attack Types
Monday	Benign-Monday-no-metadata.parquet	458,831	BENIGN only
Tuesday	Bruteforce-Tuesday-no-metadata.parquet	389,714	FTP-Patator, SSH-Patator
Wednesday	DoS-Wednesday-no-metadata.parquet	584,991	Main task: DoS attacks
Thursday	Infiltration-Thursday-no-metadata.parquet	207,630	Infiltration
Thursday	WebAttacks-Thursday-no-metadata.parquet	155,820	Web Attacks
Friday	DDoS-Friday-no-metadata.parquet	221,264	DDoS
Friday	Botnet-Friday-no-metadata.parquet	176,038	Botnet
Friday	Portscan-Friday-no-metadata.parquet	119,522	PortScan
Feature Space: 77 numerical features after preprocessing

Class Balance (Full Dataset):

text
BENIGN           1,977,318 (85.5%)
DoS Hulk           172,846 (7.5%)
DDoS               128,014 (5.5%)
DoS GoldenEye       10,286 (0.4%)
FTP-Patator         5,931 (0.3%)
DoS slowloris       5,385 (0.2%)
DoS Slowhttptest    5,228 (0.2%)
SSH-Patator         3,219 (0.1%)
PortScan            1,956 (0.1%)
Web Attack - Brute Force  1,470 (0.1%)
Bot                 1,437 (0.1%)
Web Attack - XSS      652 (<0.1%)
Infiltration          36 (<0.01%)
SQL Injection         21 (<0.01%)
Heartbleed            11 (<0.01%)
Wednesday Data (Main Task):

text
BENIGN             391,235 (66.9%)
DoS Hulk           172,846 (29.5%)
DoS GoldenEye       10,286 (1.8%)
DoS slowloris        5,385 (0.9%)
DoS Slowhttptest     5,228 (0.9%)
Heartbleed              11 (<0.01%)
2. OCTMNIST
Source: MedMNIST (Yang et al., 2021)

Description: 109,309 optical coherence tomography (OCT) images for retinal disease classification.

Class	Label	Count	Percentage
0	Normal	33,484	30.7%
1	CNV (Choroidal Neovascularisation)	10,213	9.4%
2	DME (Diabetic Macular Edema)	7,754	7.1%
3	Drusen	46,026	42.2%
Image Size: 28x28 (resized to 32x32 for DCGAN)

Class Imbalance: 6:1 ratio between Drusen (largest) and DME (smallest)

3. QuickDraw
Source: Google Creative Lab (Jongejan et al., 2016)

Description: Vector drawings from the "Quick, Draw!" game.

Category	File Size	Training Samples	Complexity
Birthday Cake	71.6 MB	5,000	Medium
Cat	76.7 MB	5,000	High
House	48.2 MB	5,000	Medium-High
Preprocessing:

Parse NDJSON to extract stroke coordinates

Convert strokes to 32x32 binary images

Apply Gaussian smoothing (σ=0.5)

Normalise to [-1, 1] range

🚀 Running the Code
Individual Parts
Command	Part	Time	Outputs
python main_part1.py	Part 1	~5 min	MMD scores, comparison plot
python main_part2_1.py	Part 2.1	~30-60 min	FID scores, generated images
python main_part2_2.py	Part 2.2	~30-60 min	Loss curves, PCA/t-SNE
python main_part2_3.py	Part 2.3	~30-60 min	FID scores, generated sketches
Run All Parts
Windows (Batch):

bash
run_all.bat
Linux/Mac (Shell):

bash
chmod +x run_all.sh
./run_all.sh
Quick Generation from Checkpoints
If you have already trained models and want to regenerate figures:

bash
python generate_results.py
Resume Training
Training automatically saves checkpoints every 10 epochs. To resume from a checkpoint:

bash
python main_part2_1.py  # Will resume from best checkpoint if exists
📊 Output Files
Generated Figures
Category	Files	Description
Part 1	part1_comparison.png	Original vs Modified GAN comparison
sine_losses.png, mixture_losses.png, mixture_mod_losses.png	Loss curves
Part 2.1	octmnist_class_dist.png	Class distribution
octmnist_samples.png	Real OCTMNIST samples
oct_dcgan_fake_grid.png	Generated OCT images
oct_dcgan_real_vs_fake.png	Real vs Fake OCT
oct_dcgan_losses.png	G/D loss curves
oct_cgan_class_*.png	Conditional GAN class-specific images
Part 2.2	cicids_class_balance.png	Class distribution
cicids_wed_losses.png	Wednesday loss curves
cicids_wed_pca_tsne.png	Wednesday PCA/t-SNE
cicids_full_losses.png	Full dataset loss curves
cicids_full_pca_tsne.png	Full dataset PCA/t-SNE
Part 2.3	quickdraw_*_real_samples.png	Real QuickDraw samples
quickdraw_*_fake_grid.png	Generated QuickDraw samples
quickdraw_*_real_vs_fake.png	Real vs Fake comparison
quickdraw_*_losses.png	G/D loss curves
Model Checkpoints
Checkpoint	Size	Description
*_best_gen.pth	~22KB - 12MB	Best generator weights
*_best_disc.pth	~22KB - 8MB	Best discriminator weights
🔬 Methodology Deep Dive
Part 1: MLP GAN
Original Generator Architecture:

text
z (2D) → Linear(2→32) → ReLU
        → Linear(32→32) → ReLU
        → Linear(32→2) → Output
Modified Generator Architecture (with BatchNorm):

text
z (2D) → Linear(2→32) → BatchNorm → ReLU
        → Linear(32→32) → BatchNorm → ReLU
        → Linear(32→2) → Output
Why BatchNorm Works:

Reduces internal covariate shift

Enables higher learning rates

Improves gradient flow

Results in 97% MMD improvement

Evaluation: MMD (Maximum Mean Discrepancy)

text
MMD = E[K(x,x')] + E[K(y,y')] - 2E[K(x,y)]
where K(x,y) = exp(-||x-y||² / (2σ²))
Lower MMD = Better matching between real and generated distributions

Part 2.1: DCGAN
Generator Architecture:

text
Latent z (100D) → Reshape (100, 1, 1)
→ ConvTranspose2d(100→256, 4, 1, 0) → BatchNorm → ReLU
→ ConvTranspose2d(256→128, 4, 2, 1) → BatchNorm → ReLU
→ ConvTranspose2d(128→64, 4, 2, 1) → BatchNorm → ReLU
→ ConvTranspose2d(64→1, 4, 2, 1) → Tanh
→ Output: (1, 32, 32)
Discriminator Architecture:

text
Input (1, 32, 32)
→ Conv2d(1→64, 4, 2, 1) → LeakyReLU(0.2)
→ Conv2d(64→128, 4, 2, 1) → BatchNorm → LeakyReLU(0.2)
→ Conv2d(128→256, 4, 2, 1) → BatchNorm → LeakyReLU(0.2)
→ Conv2d(256→1, 4, 1, 0) → Sigmoid
→ Output: (1, 1, 1)
Why DCGAN Works for Images:

Convolutions capture spatial structure

BatchNorm improves training stability

Strided convolutions learn hierarchical features

Tanh output ensures [-1, 1] pixel range

Evaluation: FID (Fréchet Inception Distance)

text
FID = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2(Σ_rΣ_g)^(1/2))
Lower FID = Better quality and diversity

Conditional GAN Extension:

Class embedding concatenated with noise

Enables class-specific generation

Challenges: Class imbalance affects quality

Part 2.2: Tabular GAN
Generator Architecture:

text
Latent z (64D)
→ Linear(64→128) → ReLU → BatchNorm1d(128)
→ Linear(128→256) → ReLU → BatchNorm1d(256)
→ Linear(256→77) → Tanh
→ Output: 77 features normalised to [-1, 1]
Discriminator Architecture:

text
Input (77 features)
→ Linear(77→256) → LeakyReLU(0.2) → Dropout(0.3)
→ Linear(256→128) → LeakyReLU(0.2) → Dropout(0.3)
→ Linear(128→1) → Sigmoid
Why Tabular GAN Works for CICIDS:

No spatial structure (not images)

Fully-connected layers capture feature correlations

Dropout prevents overfitting

BatchNorm ensures stable training

Preprocessing:

Remove non-numeric columns

Handle infinity values

MinMax scaling to [-1, 1]

Binary target: 0 = BENIGN, 1 = Attack

Evaluation: PCA/t-SNE Visualisation

PCA: Global structure, fast computation

t-SNE: Local neighbourhoods, reveals clusters

Visual overlap indicates good generation quality

Part 2.3: QuickDraw DCGAN
Preprocessing Pipeline:

Parse NDJSON → Extract stroke coordinates

Convert strokes to 32x32 binary image

Gaussian smoothing (σ=0.5)

Normalise to [-1, 1]

Why QuickDraw is Challenging:

High variability in human drawings

Vector representation vs pixel representation

Stroke complexity varies by category

Evaluation: FID

Same as Part 2.1

Lower FID = Better sketch quality

📝 Report
The complete report is available in two formats:

PDF: docs/Generative_Modelling_Case_Study_Report.pdf

Word: docs/Generative_Modelling_Case_Study_Report.docx

Report Structure
Section	Pages	Content
Abstract	0.5	Summary of all work
Introduction	0.5	GAN background and objectives
Part 1	1.5	MLP GAN on synthetic data
Part 2.1	1.5	OCTMNIST DCGAN
Part 2.2	1.5	CICIDS Tabular GAN
Part 2.3	1.5	QuickDraw DCGAN
Conclusions	0.5	Key findings and future work
References	0.5	5 academic references
Total	8	Core report
Appendix	3	Extensions (not counted towards page limit)
Figures Included
#	Figure	Description
1	part1_comparison.png	Original vs Modified GAN
2	sine_losses.png, mixture_losses.png, mixture_mod_losses.png	Loss curves
3	octmnist_class_dist.png	OCTMNIST class distribution
4	octmnist_samples.png	Real OCTMNIST samples
5	oct_dcgan_fake_grid.png	Generated OCT images
6	oct_dcgan_real_vs_fake.png	Real vs Fake OCT
7	oct_dcgan_losses.png	G/D loss curves
8a-d	oct_cgan_class_*.png	Conditional GAN class-specific images
9	cicids_class_balance.png	CICIDS class distribution
10	cicids_wed_losses.png	Wednesday loss curves
11	cicids_wed_pca_tsne.png	Wednesday PCA/t-SNE
12	cicids_full_losses.png	Full dataset loss curves
13	cicids_full_pca_tsne.png	Full dataset PCA/t-SNE
14	quickdraw_birthday_cake_real_samples.png	Real cake sketches
15	quickdraw_cat_real_samples.png	Real cat sketches
16	quickdraw_house_real_samples.png	Real house sketches
17	quickdraw_birthday_cake_fake_grid.png	Generated cakes
18	quickdraw_birthday_cake_real_vs_fake.png	Real vs Fake cakes

 License
This project is submitted as part of the coursework for the Advanced Research Topics in Data Science module. All rights reserved.
