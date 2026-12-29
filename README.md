# Grad-CAM Reproduction & Stability vs. Faithfulness Benchmark

A faithful, from-scratch TensorFlow/Keras reproduction of **Grad-CAM (ICCV 2017)** on ImageNet-pretrained **ResNet50**, extended into a 3-phase empirical study investigating how gradient-based (**Grad-CAM**, **Grad-CAM++**) and activation-based (**Score-CAM**) visual explanations behave under controlled input perturbations—and whether higher explanation stability actually translates to higher faithfulness.

![Stability Curves](results/gradcam_200img_stability_curves.png)
![Stability vs Faithfulness](results/stability_vs_faithfulness_comparison.png)

---

## 1. Research Motivation

Convolutional Neural Networks (CNNs) can achieve high classification accuracy without revealing *which* image regions drove a prediction. While **Grad-CAM** is widely used to visualize model focus, two practical questions often go untested:

1. **Implementation fidelity:** Many tutorials compute gradients on post-softmax probabilities rather than pre-softmax logits as defined in the original paper. How much does softmax saturation actually distort the gradients and heatmaps?
2. **Stability vs. Faithfulness:** When an image undergoes mild, realistic perturbations (Gaussian noise, brightness shift, Gaussian blur), how stable are the heatmaps—and do more stable explainability methods actually produce more *faithful* explanations?

---

## 2. Repository Structure

```text
gradcam-stability-faithfulness/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── GradCAM_Research_Reproduction.ipynb   # Phase A: Core reproduction & logit vs. softmax study
│   └── GradCAM_Stability_Benchmark.ipynb     # Phases 1–3: 200-image benchmark & 3-method comparison
└── results/
    ├── gradcam_stability_200img_results.csv  # Raw logs for 1,800 Grad-CAM evaluations
    ├── phase3_3method_stability_50img.csv    # Raw logs for 3-method stability comparison
    ├── phase3_faithfulness_50img.csv         # Raw logs for Deletion & Insertion AUC
    ├── gradcam_class_comparison.png
    ├── gradcam_grace_hopper.png
    ├── gradcam_200img_stability_curves.png
    └── stability_vs_faithfulness_comparison.png
