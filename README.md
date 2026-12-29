# Grad-CAM Reproduction & Explainability Benchmark: Stability vs. Faithfulness

> **A reproducible empirical study of Grad-CAM, Grad-CAM++, and Score-CAM on ResNet50 (Imagenette).**

![Grad-CAM 200-Image Stability Curves](results/gradcam_200img_stability_curves.png)

![Stability vs. Faithfulness Comparison](results/stability_vs_faithfulness_comparison.png)

---

## 1. Project Overview

Deep Convolutional Neural Networks (CNNs) achieve high image-classification accuracy, yet their decision-making remains opaque. Visual explanation methods—such as **Grad-CAM**—generate heatmaps highlighting which image regions most strongly supported a model's prediction.

This repository is organized into two structured notebooks:

1. **`notebooks/GradCAM_Research_Reproduction.ipynb` — Core Reproduction & Diagnostics:**
   * From-scratch TensorFlow/Keras implementation of **Grad-CAM (Selvaraju et al., ICCV 2017)** using raw pre-softmax logits.
   * Verification of class-discriminative localization, min-max normalization artifacts, and pre-softmax logit vs. softmax probability gradient saturation.
   * Preliminary 3-image perturbation stability probe.
2. **`notebooks/GradCAM_Stability_Benchmark.ipynb` — Scaled Benchmark & 3-Method Study:**
   * **Phases 1 & 2:** Scaled stability evaluation across **200 balanced Imagenette images** ($1{,}800$ Grad-CAM evaluations) spanning 3 perturbation families $\times$ 3 severity levels, plus per-class and confidence-vs-stability analyses.
   * **Phase 3:** Implementation of **Grad-CAM++** and **Score-CAM**, comparing all three methods on **perturbation stability** and **occlusion-based faithfulness (Deletion & Insertion AUC)** to investigate:
     > *How do gradient-based and activation-based explainability methods respond to controlled input perturbations, and do more stable explanations necessarily mean more faithful explanations?*

---

## 2. Environment, Model & Dataset Setup

* **Compute Environment:** Google Colab (NVIDIA T4 GPU)
* **Software Stack:** TensorFlow `2.22.0`, Keras, NumPy, Pandas, Matplotlib, SciPy
* **Backbone Model:** ImageNet-pretrained `ResNet50` (177 layers, 1,000 output classes)
  * **Target Convolutional Layer:** `conv5_block3_out` with output shape `(None, 7, 7, 2048)`
  * **Logit Exposure:** Loaded with `classifier_activation=None` so gradients flow directly from raw pre-softmax logits ($y^c$), matching the original paper. Probabilities are computed separately via `tf.nn.softmax(logits)`.
* **Benchmark Dataset:** `Imagenette2-320` (validation split, shortest side 320px to avoid upsampling blur before evaluation)
  * **Sampling:** Deterministically sampled **20 images per class** across all 10 classes (`seed=42`) $\rightarrow$ **200 images total**.
  * **Baseline Performance:** $84.50\%$ Top-1 Accuracy ($169/200$), Mean Confidence $83.67\% \pm 23.61\%$.

---

## 3. Methods Implemented

### 3.1 Grad-CAM (Selvaraju et al., ICCV 2017)
Computes channel importance weights $\alpha_k^c$ by global-average-pooling the gradients of the pre-softmax class score $y^c$ with respect to the feature maps $A^k$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \operatorname{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$

### 3.2 Grad-CAM++ (Chattopadhay et al., WACV 2018)
Replaces uniform spatial gradient averaging with pixel-wise weights $\alpha_{ij}^{kc}$ derived from higher-order gradients of $Y^c = \exp(y^c)$:

$$\alpha_{ij}^{kc} = \frac{\left(\frac{\partial y^c}{\partial A_{ij}^k}\right)^2}{2\left(\frac{\partial y^c}{\partial A_{ij}^k}\right)^2 + \sum_{a,b} A_{ab}^k \left(\frac{\partial y^c}{\partial A_{ij}^k}\right)^3 + \epsilon}, \qquad w_k^c = \sum_{i,j} \alpha_{ij}^{kc} \cdot \operatorname{ReLU}\left(\frac{\partial y^c}{\partial A_{ij}^k}\right)$$

$$L_{\text{Grad-CAM++}}^c = \operatorname{ReLU}\left(\sum_{k} w_k^c A^k\right)$$

### 3.3 Score-CAM (Wang et al., CVPRW 2020)
Eliminates gradients entirely. Each activation map $A^k$ is normalized to $[0, 1]$, upsampled to $224 \times 224$, and multiplied element-wise with the input image. The target class probability of the masked image serves as the channel weight $w_k^c$.
* **Speed vs. Exactness Validation:** Selecting the **Top-128 channels** ranked by mean activation reduced runtime from $\approx 15\text{s}$ to $\approx 1.07\text{s}$ per image ($14\times$ speedup) while preserving a Pearson correlation of $r = 0.9933$ (`tench`) and $r = 0.9843$ (`parachute`) against Exact Score-CAM ($2{,}048$ channels).

---

## 4. Key Experimental Results

### 4.1 Pre-Softmax Logits vs. Softmax Probabilities (`grace_hopper.jpg`, $98.77\%$ confidence)

| Metric | Pre-Softmax Logit (Paper Method) | Softmax Probability (Shortcut) |
| :--- | :---: | :---: |
| **Mean Absolute Gradient** | $5.043190 \times 10^{-4}$ | $6.260323 \times 10^{-6}$ |
| **Gradient Scale Ratio** | **$80.56\times$ larger** | $1\times$ (baseline) |
| **Max Pixel Difference (Normalized Heatmap)** | **$0.3114$** | — |

### 4.2 200-Image Multi-Severity Stability Benchmark ($1{,}800$ Grad-CAM Runs)

| Perturbation | Severity | Pearson $r$ (Mean $\pm$ Std) | Cosine Sim (Mean $\pm$ Std) | Pred Consistency | Mean Conf Drop |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Brightness** | Mild ($+20$) | $0.997 \pm 0.003$ | $0.999 \pm 0.002$ | $95.5\%$ | $-0.92\%$ |
| **Brightness** | Moderate ($+40$) | $0.989 \pm 0.013$ | $0.994 \pm 0.007$ | $91.5\%$ | $-2.76\%$ |
| **Brightness** | Strong ($+60$) | $0.975 \pm 0.030$ | $0.987 \pm 0.015$ | $87.0\%$ | $-6.55\%$ |
| **Gaussian Noise** | Mild ($\sigma=10$) | $0.974 \pm 0.040$ | $0.987 \pm 0.013$ | $86.0\%$ | $-5.92\%$ |
| **Gaussian Noise** | Moderate ($\sigma=25$) | $0.922 \pm 0.109$ | $0.961 \pm 0.041$ | $70.0\%$ | $-21.20\%$ |
| **Gaussian Noise** | Strong ($\sigma=50$) | $0.817 \pm 0.196$ | $0.899 \pm 0.103$ | $31.5\%$ | $-55.62\%$ |
| **Gaussian Blur** | Mild ($\sigma=1.0$) | $0.950 \pm 0.054$ | $0.974 \pm 0.027$ | $74.5\%$ | $-19.69\%$ |
| **Gaussian Blur** | Moderate ($\sigma=2.0$) | $0.868 \pm 0.142$ | $0.928 \pm 0.078$ | $57.5\%$ | $-38.10\%$ |
| **Gaussian Blur** | Strong ($\sigma=3.0$) | $0.774 \pm 0.221$ | $0.872 \pm 0.129$ | $33.0\%$ | $-57.84\%$ |

* **Confidence vs. Stability:** Across all $1{,}800$ runs, baseline confidence strongly predicted *prediction* consistency ($30.4\% \rightarrow 83.1\%$), but barely correlated with *explanation* stability ($r = 0.0919$).

### 4.3 3-Method Stability vs. Occlusion Faithfulness (50 Balanced Images)

| Method | Mean Stability $r$ ($\uparrow$) | Std Stability $r$ | Deletion AUC ($\downarrow$ better) | Insertion AUC ($\uparrow$ better) |
| :--- | :---: | :---: | :---: | :---: |
| **Grad-CAM** | $0.9244$ | $0.0961$ | $0.1144$ | **$0.6447$** |
| **Grad-CAM++** | **$0.9467$** | **$0.0572$** | **$0.1129$** | $0.6346$ |
| **Score-CAM (Top-128)** | $0.8468$ | $0.1766$ | $0.1193$ | $0.6362$ |

**Main Takeaway:** **Grad-CAM++** was the most stable method across all perturbations, while **Score-CAM** was the most fragile ($r = 0.7883$ under blur). However, **higher stability did not yield meaningfully higher faithfulness**—all three methods were virtually tied on Deletion AUC ($0.1129\text{--}0.1193$) and Insertion AUC ($0.6346\text{--}0.6447$).

---

## 5. Repository Structure

```text
gradcam-stability-faithfulness/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── GradCAM_Research_Reproduction.ipynb
│   └── GradCAM_Stability_Benchmark.ipynb
└── results/
    ├── gradcam_stability_200img_results.csv
    ├── phase3_3method_stability_50img.csv
    ├── phase3_faithfulness_50img.csv
    ├── gradcam_class_comparison.png
    ├── gradcam_grace_hopper.png
    ├── gradcam_200img_stability_curves.png
    └── stability_vs_faithfulness_comparison.png
```

---

## 6. Quick Start

```bash
pip install -r requirements.txt
```

Open either notebook in **Google Colab (T4 GPU recommended)** or Jupyter Notebook—both notebooks automatically download the Imagenette2-320 validation set and pretrained ResNet50 weights.

---

## 7. References

1. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV 2017.
2. Chattopadhay, A., et al. (2018). *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks.* WACV 2018.
3. Wang, H., et al. (2020). *Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks.* CVPRW 2020.