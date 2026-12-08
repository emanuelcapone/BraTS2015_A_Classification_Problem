# BraTS 2015: Brain Tumor MRI Binary Classification

A deep learning pipeline for binary classification of brain Magnetic Resonance Imaging (MRI) scans (Tumor vs. Non-Tumor) based on the **BraTS 2015** dataset. This repository implements, benchmarks, and combines multiple neural network architectures—from a Deep Fully Connected baseline to custom Convolutional Neural Networks (Deep CNN), VGG-Style networks, and weighted soft-voting ensembles.

---

## Table of Contents
- [Overview](#overview)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Architectures](#model-architectures)
- [Training Strategy & Optimization](#training-strategy--optimization)
- [Ensemble Learning](#ensemble-learning)
- [Evaluation & Results](#evaluation--results)
- [Tech Stack](#tech-stack)

---

## Overview

Automated detection of brain tumors from multi-parametric MRI (mpMRI) scans is challenging due to high morphological and structural heterogeneity across imaging protocols. The objective of this project is to build a robust, high-generalization binary classifier capable of distinguishing healthy brain scans from tumor-affected scans while minimizing false negatives and false positives.

The workflow progresses systematically through:
1. Handling class imbalance via cost-sensitive learning (**Class Weighting**).
2. Controlled **Data Augmentation** calibrated for medical imaging plausibility.
3. Iterative architectural scaling: **Baseline Fully Connected $\rightarrow$ Deep CNN $\rightarrow$ VGG-Style Network**.
4. Optimizer and hyperparameter tuning (**SGD with Nesterov Momentum**).
5. Variance reduction via **ROC-AUC Weighted Soft-Voting Ensembles**.

---

## Dataset & Preprocessing

* **Dataset:** BraTS 2015 (`3,672` grayscale MRI slices, $240 \times 240$ pixels).
* **Classes:**
  * `0` — Non-Tumor (`2,079` images, ~55%)
  * `1` — Tumor (`1,683` images, ~45%)
* **Data Split:** Stratified split into **60% Training**, **20% Validation**, and **20% Test** sets.
* **Normalization:** Pixel intensities rescaled to $[0, 1]$ by dividing by `255.0`.

### Class Imbalance Handling
Undersampling (data loss) and oversampling (redundancy/overfitting) were discarded in favor of **Class Weighting** computed via `sklearn.utils.class_weight.compute_class_weight`:
* Class `0` weight: `0.9050`
* Class `1` weight: `1.1173`

### Data Augmentation
To improve generalization without distorting anatomical structures, mild online transformations were applied via `tf.keras.layers`:
* `RandomFlip("horizontal")`
* `RandomRotation(0.03)`
* `RandomZoom(0.03)`
* `RandomContrast(factor=0.1)`
* `RandomTranslation(height_factor=0.02, width_factor=0.02)`
* Gaussian noise injection ($\sigma = 0.10$)

---

## Model Architectures

All models end with a single-unit `Dense` output layer with **Sigmoid** activation, trained using **Binary Cross-Entropy** loss.

### 1. Baseline: Deep Fully Connected (FC)
* **Input:** `Flatten` layer ($240 \times 240 \rightarrow 57,600$ features).
* **Classifier Head:** 16 consecutive `Dense` layers following a funnel topology from `544` neurons down to `64` neurons, regularized with `Dropout(0.2)`.

### 2. Deep CNN
* **Feature Extractor:** 4 convolutional blocks, each consisting of a `Conv2D` layer ($3 \times 3$ kernel, stride `1`, `valid` padding) followed by **Average Pooling** (selected over Max Pooling to better preserve diffuse, low-contrast tumor intensity patterns).
  * Filter progression: `64` $\rightarrow$ `128` $\rightarrow$ `256` $\rightarrow$ `512`
* **Classifier Head:** 5 `Dense` layers (`256` $\rightarrow$ `192` $\rightarrow$ `128` $\rightarrow$ `96` $\rightarrow$ `64`), each followed by `Dropout(0.2)`.

### 3. VGG-Style Network
* **Feature Extractor:** 4 modular VGG-inspired blocks, each containing **two consecutive `Conv2D` layers** ($3 \times 3$ kernel) followed by an **Average Pooling** layer.
  * Filter progression: `32` $\rightarrow$ `64` $\rightarrow$ `128` $\rightarrow$ `256`
* **Classifier Head:** 3 `Dense` layers (`128` $\rightarrow$ `64` $\rightarrow$ `32`) with `Dropout(0.2)` after each layer.

---

## Training Strategy & Optimization

* **Optimizer:** Stochastic Gradient Descent (**SGD**) with **Nesterov Momentum** (`learning_rate=0.005`, `momentum=0.95`), outperforming Adam in validation stability and generalization on this dataset.
* **Callbacks:**
  * `EarlyStopping`: monitors `val_loss` with `patience=8` and `restore_best_weights=True`.
  * `ReduceLROnPlateau`: monitors `val_accuracy` with `factor=0.3`, `patience=3`, and `min_lr=1e-6`.
* **Threshold Calibration:** The optimal binary classification threshold is determined on the **Validation Set** by maximizing the **F1-Score**, and subsequently applied unchanged to the **Test Set** to prevent data leakage.

---

## Ensemble Learning

To reduce model variance and improve predictive reliability without the computational cost of training dozens of networks, three bagging-inspired **Weighted Soft-Voting Ensembles** were constructed:
1. **CNN Ensemble:** 10 independently trained instances of the Deep CNN architecture.
2. **VGG-Style Ensemble:** 10 independently trained instances of the VGG-Style architecture.
3. **MIX Ensemble:** Combined pool of all 20 trained Deep CNN and VGG-Style models.

Each model $i$ is assigned a normalized weight $w_i$ proportional to its validation **ROC-AUC** score ($\sum_i w_i = 1$), and final class probabilities are computed via weighted averaging:

$$P_{\text{ensemble}}(y = 1 \mid x) = \sum_{i} w_i \, P_i(y = 1 \mid x)$$

---

## Evaluation & Results

Performance evaluated on the unseen **Test Set** (`753` images: `416` Non-Tumor, `337` Tumor):

| Model / Ensemble | Test ROC-AUC | Test AUPRC | Test F1-Score | Test Confusion Matrix (`TN` / `FP` / `FN` / `TP`) |
| :--- | :---: | :---: | :---: | :---: |
| **MIX Ensemble (CNN + VGG)** | **0.9966** | **0.9976** | **0.9835** | `414` / `2` / `9` / `328` |
| **VGG-Style Ensemble (10 models)** | 0.9962 | 0.9971 | 0.9807 | `410` / `6` / `7` / `330` |
| **CNN Ensemble (10 models)** | 0.9963 | 0.9971 | 0.9790 | `413` / `3` / `11` / `326` |
| **VGG-Style (Best Single Model)** | 0.9963 | 0.9971 | 0.9822 | `409` / `7` / `5` / `332` |
| **Deep CNN (Best Single Model)** | 0.9934 | 0.9944 | 0.9712 | `414` / `2` / `17` / `320` |
| **Baseline FC (Fully Connected)** | 0.8903 | 0.8332 | 0.8091 | — |

### Key Takeaways
* Replacing Max Pooling with **Average Pooling** significantly improved feature extraction on diffuse MRI tumor regions.
* **SGD with Nesterov Momentum** (`lr=0.005`, `momentum=0.95`) yielded smoother convergence and higher validation accuracy than adaptive optimizers.
* The **MIX Ensemble** achieved the highest overall discrimination (**ROC-AUC = 0.9966**, **AUPRC = 0.9976**, **F1 = 0.9835**), effectively balancing sensitivity and specificity.

---

## Tech Stack

* **Language:** Python 3
* **Deep Learning:** TensorFlow / Keras
* **Machine Learning & Metrics:** Scikit-learn (`compute_class_weight`, ROC-AUC, PR-AUC, F1-Score, Confusion Matrix)
* **Data Processing & Visualization:** NumPy, Matplotlib
