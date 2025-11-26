# Deep Learning for Fine-Grained Vehicle Classification

This project explores multiple deep learning approaches for **fine-grained vehicle classification** using the **Stanford Cars Dataset**.  
The work was completed as the **Final Project for the “Basics of Deep Learning” course (College of Management, 2024)**.

The project benchmarks three major approaches:
- Transfer Learning with EfficientNetB4  
- Feature-based Image Retrieval using Embeddings + KNN  
- Custom ResNet-inspired End-to-End CNN  

---

## Project Contributors

- **Gal Havshush**
- **Amos Zohar**

---

## Dataset

This project uses the **Stanford Cars Dataset**, a standard benchmark for fine-grained image classification.

- **16,185 images**
- **196 vehicle classes**
- Includes sedans, SUVs, trucks, and sports cars
- Images captured under:
  - Different lighting conditions  
  - Various viewing angles  
  - Complex backgrounds  

### Data Split
- Training set: **8,144 images**
- Test set: **8,041 images**

This dataset is challenging due to:
- High visual similarity between vehicle models
- Large visual variation inside each class

---

## Implemented Approaches

### 1. Transfer Learning with EfficientNetB4

A **pretrained EfficientNetB4 model (ImageNet)** was fine-tuned on the Stanford Cars dataset.

**Training Setup:**
- Input resolution: 380 × 380  
- Optimizer: Adam  
- Loss function: Categorical Cross-Entropy  
- Learning rate: 1e-3  
- Data augmentation:
  - Horizontal flipping  
  - Rotation ±10%  
  - Zoom ±10%  

#### Fine-Tuning Results

| Unfrozen Layers | Test Accuracy | Top-5 Accuracy |
|-----------------|---------------|----------------|
| 10 Layers       | 62.03%        | 88.97%         |
| 50 Layers       | 75.66%        | 95.36%         |
| 100 Layers      | **79.36%**    | **95.98%**     |

**Conclusion:**  
Deeper fine-tuning significantly improves classification accuracy but increases training complexity.

---

### 2. Image Retrieval Using Feature Embeddings + KNN

The fine-tuned EfficientNetB4 model was used as a **feature extractor** to generate embeddings.

- Embedding size: **1792 dimensions**
- Similarity matching using **K-Nearest Neighbors (KNN)**
- Distance metrics evaluated:

| Distance Metric | Accuracy |
|-----------------|----------|
| Euclidean       | **81.16%** |
| Manhattan       | 80.91%   |
| Chebyshev       | 70.26%   |

**Conclusion:**  
Euclidean distance achieved the best balance between accuracy and stability.

---

### 3. Custom ResNet-Inspired End-to-End CNN

Three custom residual CNN architectures were designed and trained from scratch:

| Model Type | Parameters | Accuracy | Top-5 Accuracy |
|------------|------------|----------|----------------|
| Lightweight ResNet | ~296K  | 26.97% | 56.41% |
| Intermediate ResNet | ~1.06M | 54.83% | 82.03% |
| Full ResNet | ~3.29M | **57.98%** | **83.80%** |

**Conclusion:**  
Deeper residual architectures improve performance, but still underperform compared to transfer learning.

---

## Technologies Used

- Python  
- TensorFlow / Keras  
- NumPy  
- Scikit-Learn  
- Matplotlib  
- Jupyter / Google Colab  

---

## Notebooks

This repository includes three core implementations:

- **Transfer Learning with EfficientNetB4**
- **Image Retrieval with Embeddings + KNN**
- **Custom End-to-End ResNet-Inspired CNN**

### Google Colab Links
- [Transfer Learning](https://colab.research.google.com/drive/1lAGRJEWhvRUP_2UMXtGkEXZuY0EG8_xk?usp=sharing)
- [Image Retrieval](https://colab.research.google.com/drive/1hCgTDCrsOdM1L8W_MCbilpyfp1btJGsm?usp=sharing)
- [End-to-End CNN](https://colab.research.google.com/drive/1xeS9A9V9gHKAfvPTElR66hwsFvfUKb6t?usp=sharing)

---

