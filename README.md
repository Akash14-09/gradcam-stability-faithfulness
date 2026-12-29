# Grad-CAM Reproduction & Explanation Testing (ResNet50)

This project implements **Grad-CAM** from scratch in TensorFlow/Keras on a pretrained **ResNet50** model, tests how its heatmaps behave when images are altered (noise, brightness, blur), and compares **Grad-CAM**, **Grad-CAM++**, and **Score-CAM** on both stability and accuracy of their explanations.

![Stability Curves](results/gradcam_200img_stability_curves.png)
![Stability vs Faithfulness](results/stability_vs_faithfulness_comparison.png)

---

## What This Project Does

When an image model predicts a class (like a dog or a parachute), it does not tell you *which part* of the image it looked at. Heatmap methods highlight those important regions.

In this project, I did three things step by step:

1. **Built Grad-CAM from scratch** following the original 2017 paper using ResNet50's last convolutional layer (`conv5_block3_out`) and raw pre-softmax scores (logits).
2. **Tested heatmap stability on 200 images** from the Imagenette dataset under 3 types of image changes (Gaussian noise, brightness shift, Gaussian blur) at mild, moderate, and strong levels (1,800 runs total).
3. **Compared 3 methods (Grad-CAM, Grad-CAM++, and Score-CAM)** on 50 balanced images to see which method stays most consistent when images change, and whether more consistent heatmaps actually point to the pixels the model truly relies on.

---

## Folder Structure

```text
gradcam-stability-faithfulness/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── GradCAM_Research_Reproduction.ipynb   # Step-by-step Grad-CAM build & basic checks
│   └── GradCAM_Stability_Benchmark.ipynb     # 200-image stability test & 3-method comparison
└── results/
    ├── gradcam_stability_200img_results.csv  # All 1,800 Grad-CAM test runs
    ├── phase3_3method_stability_50img.csv    # 3-method stability scores (50 images)
    ├── phase3_faithfulness_50img.csv         # Deletion & Insertion scores (50 images)
    ├── gradcam_class_comparison.png
    ├── gradcam_grace_hopper.png
    ├── gradcam_200img_stability_curves.png
    └── stability_vs_faithfulness_comparison.png
```

---

## Part 1: Grad-CAM Build & Sanity Checks

* **Pre-softmax scores vs. Softmax probabilities:** Many online tutorials use final softmax probabilities instead of raw pre-softmax scores (logits). On a high-confidence image (`military_uniform`, 98.77%), using softmax shrank the average gradient by **80.56×** and changed normalized heatmap pixels by up to **0.3114**. Using raw logits fixes this and matches the original paper.
* **Different classes highlight different parts:** On the same dog photo, asking Grad-CAM for `Ibizan_hound` (16.04%) highlighted the legs and snout, while asking for `Labrador_retriever` (9.42%) highlighted only the face.
* **Watch out for 0% confidence classes:** Even when asking for `Tabby_cat` (0.00% confidence) on the dog photo, Grad-CAM still showed a bright red patch. This happens because scaling every heatmap to `[0, 1]` stretches tiny noise up to `1.0`. A heatmap should always be checked alongside the model's confidence score.

---

## Part 2: Stability Test on 200 Images

* **Dataset:** 200 validation images from `imagenette2-320` (20 images per class × 10 classes, fixed seed `42`).
* **Clean ResNet50 Baseline:** `84.50%` accuracy (169/200), average confidence `83.67%`.
* **How stability was measured:** Each changed image's heatmap was compared to the original image's heatmap using **Pearson correlation (`r`)** and **Cosine similarity** (`1.0` = identical).

| Image Change | Level | Pearson `r` (Mean ± Std) | Cosine Sim (Mean ± Std) | Same Prediction % | Avg Confidence Drop |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Gaussian Noise** | Mild (σ=10) | `0.974 ± 0.040` | `0.987 ± 0.013` | `86.0%` | `-5.92%` |
| **Gaussian Noise** | Moderate (σ=25) | `0.922 ± 0.109` | `0.961 ± 0.041` | `70.0%` | `-21.20%` |
| **Gaussian Noise** | Strong (σ=50) | `0.817 ± 0.196` | `0.899 ± 0.103` | `31.5%` | `-55.62%` |
| **Brightness** | Mild (+20) | `0.997 ± 0.003` | `0.999 ± 0.002` | `95.5%` | `-0.92%` |
| **Brightness** | Moderate (+40) | `0.989 ± 0.013` | `0.994 ± 0.007` | `91.5%` | `-2.76%` |
| **Brightness** | Strong (+60) | `0.975 ± 0.030` | `0.987 ± 0.015` | `87.0%` | `-6.55%` |
| **Gaussian Blur** | Mild (σ=1.0) | `0.950 ± 0.054` | `0.974 ± 0.027` | `74.5%` | `-19.69%` |
| **Gaussian Blur** | Moderate (σ=2.0) | `0.868 ± 0.142` | `0.928 ± 0.078` | `57.5%` | `-38.10%` |
| **Gaussian Blur** | Strong (σ=3.0) | `0.774 ± 0.221` | `0.872 ± 0.129` | `33.0%` | `-57.84%` |

### Main Findings (200 Images)
* **Blur hurts the most, brightness barely matters:** Strong blur dropped heatmap similarity to `0.774` and flipped 67% of predictions. Strong brightness (`+60`) barely changed the heatmaps (`0.975`).
* **High confidence keeps predictions steady, not heatmaps:** Predictions with `>95%` confidence stayed the same `83.1%` of the time (vs. `30.4%` for `<50%` confidence). However, confidence had almost no link to heatmap stability (`r = 0.0919`).
* **Some classes are much more fragile:** Under strong noise and blur, `tench` had the least stable heatmaps (`r = 0.618`) despite high confidence (`88.2%`), while `parachute` was the most stable (`r = 0.844`).

---

## Part 3: Grad-CAM vs. Grad-CAM++ vs. Score-CAM (50 Images)

Tested on 50 balanced images (5 per class). Because full Score-CAM runs 2,048 forward passes per image (~14–16 seconds/image on T4 GPU), I used the **Top-128 highest-activation channels**, which ran **14× faster** (`1.07s/image`) while keeping `0.984–0.993` correlation with full Score-CAM.

To check if heatmaps actually point to the pixels the model uses (faithfulness), I ran two occlusion tests using a blurred background:
* **Deletion AUC (Lower is better):** Hide the most highlighted pixels first; a good heatmap makes confidence drop fast.
* **Insertion AUC (Higher is better):** Start blurred and reveal the most highlighted pixels first; a good heatmap makes confidence rise fast.

| Method | Blur (σ=2.0) | Brightness (+60) | Noise (σ=25) | Overall Stability (`r`) | Deletion AUC (↓) | Insertion AUC (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grad-CAM** | `0.8708` | `0.9773` | `0.9253` | `0.9244 ± 0.0961` | `0.1144` | **`0.6447`** |
| **Grad-CAM++** | **`0.9157`** | **`0.9815`** | **`0.9429`** | **`0.9467 ± 0.0572`** | **`0.1129`** | `0.6346` |
| **Score-CAM (Top-128)** | `0.7883` | `0.9268` | `0.8254` | `0.8468 ± 0.1766` | `0.1193` | `0.6362` |

### Main Findings (3-Method Comparison)
* **Grad-CAM++ was the most stable** across all three image changes (`0.9467` average, lowest spread).
* **Score-CAM was the least stable** (`0.8468` average) and the slowest.
* **More stable did NOT mean more accurate:** Even though Grad-CAM++ beat Score-CAM by `0.10` in stability, all three methods performed almost identically on Deletion (`0.1129–0.1193`) and Insertion (`0.6346–0.6447`).

---

## How to Run

1. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Open either notebook in **Google Colab (T4 GPU recommended)** or Jupyter:
   * `notebooks/GradCAM_Research_Reproduction.ipynb`
   * `notebooks/GradCAM_Stability_Benchmark.ipynb` (downloads `imagenette2-320` automatically)

---

## Limits of This Project

* Tested on one model (**ResNet50**) and one dataset (**Imagenette**).
* ResNet50's last convolutional layer is `7×7`, so all heatmaps are coarse when resized to `224×224`.
* This is a reproduction and testing project, not a new algorithm.

---

## Papers Used

1. Selvaraju et al. (2017) — *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization* (ICCV 2017)
2. Chattopadhay et al. (2018) — *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks* (WACV 2018)
3. Wang et al. (2020) — *Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks* (CVPRW 2020)
