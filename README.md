# 🛰️ Partial Cross-Entropy Loss for Remote Sensing Segmentation

> Point-Supervised Semantic Segmentation using UNet + Partial Cross-Entropy Loss  
> Built with Python, PyTorch, and CUDA

---

## 📌 Overview

Semantic segmentation assigns a class label to every pixel in an image. Standard approaches require expensive dense pixel-level annotations. This project addresses a more practical setting: training a segmentation model using only **sparse point annotations**.

Instead of full masks, only a small fraction of pixels per image are labeled. The key contribution is a **Partial Cross-Entropy Loss (pfCE)** that correctly ignores unlabeled pixels during training.

---

## 🧠 Method

### Partial Cross-Entropy Loss (pfCE)
```
pfCE = [ SUM( Loss(pred, GT) × MASK_labeled ) ] / [ SUM( MASK_labeled ) ]
```
- Only supervises labeled pixels
- Unlabeled pixels assigned sentinel value `-1` → contribute zero gradient
- Focal variant down-weights easy examples using `(1 - p_t)^gamma`

### Network Architecture — UNet
- 3-level encoder-decoder with skip connections
- Input: 256×256 RGB images
- Output: Per-pixel class map (6 land-use classes)
- Total parameters: **1,927,174**

### Dataset
- Synthetic ISPRS Potsdam-style aerial imagery
- 6 classes: Impervious Surface, Building, Low Vegetation, Tree, Car, Background
- Training: Point annotations | Evaluation: Full masks (mIoU)

---

## 🔬 Experiments

| Experiment | Variable | Purpose |
|---|---|---|
| A | Point Label Density (0.1% – 5.0%) | Effect of supervision density |
| B | Focal Loss gamma (0, 0.5, 1.0, 2.0) | Effect of focal weighting |
| C | Combined best settings | Optimal configuration |

---

## 🛠️ Tech Stack

| Component | Choice |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Architecture | UNet |
| Loss Function | Partial Cross-Entropy (pfCE) |
| Optimizer | Adam + CosineAnnealing |
| Hardware | CUDA GPU |
| Metric | Mean IoU (mIoU) |

---

## 📁 Project Structure

```
ce-segmentation/
├── notebooks/
│   └── partial_ce_segmentation__.ipynb   ← Main experiment notebook
├── docs/
│   └── Technical_Report_Final.docx       ← Full technical report
├── results/                              ← Output graphs and metrics
├── requirements.txt                      ← Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repo
```bash
git clone https://github.com/masoodanwar12/ce-segmentation.git
cd ce-segmentation
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
```bash
jupyter notebook notebooks/partial_ce_segmentation__.ipynb
```

---

## 📦 Requirements

```
torch
torchvision
numpy
matplotlib
scikit-learn
jupyter
```

---

## 📊 Results

See `docs/Technical_Report_Final.docx` for full experiment results and analysis.

---

## 👤 Author

**Muhammad Masood Anwar**  
BS Artificial Intelligence — COMSATS University Islamabad  
📧 masoodanwar2018@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/masood-anwar-4933103a8) | [GitHub](https://github.com/masoodanwar12)

---

## 📄 License

MIT — free to use and modify.
