# Handwritten Digit Recognition: From Linear Models to Deep Networks

A comprehensive machine learning project that explores the evolution of handwritten digit recognition models, progressing from classical linear classifiers to deep neural networks using the MNIST dataset.

Developed as part of the **Introduction to Machine Learning** course at **Alexandria University, Faculty of Engineering**.

---

## Project Overview

This project investigates how increasing model complexity impacts classification performance on handwritten digit recognition.

Starting with binary logistic regression and progressing to convolutional neural networks, the project implements, evaluates, and compares multiple machine learning approaches while analyzing the effects of architecture design, optimization strategies, and regularization techniques.

### Implemented Models

- Logistic Regression (Binary Classification)
- Softmax Regression (Multiclass Classification)
- Feedforward Neural Networks (PyTorch)
- Hyperparameter Optimization and Analysis
- Convolutional Neural Networks (CNNs)
- Dropout Regularization
- Batch Normalization

---

## Dataset

### MNIST Handwritten Digits Dataset

The MNIST dataset contains:

- 70,000 grayscale handwritten digit images
- Image size: 28 × 28 pixels
- 10 classes (digits 0–9)

### Data Preprocessing

- Pixel normalization to the range [0,1]
- Image flattening (784 features) for linear models
- Original image preservation for neural networks
- Stratified dataset splitting:
  - 60% Training
  - 20% Validation
  - 20% Testing

- PyTorch DataLoader creation for efficient mini-batch training

Dataset sources:

- Kaggle MNIST Dataset
- `torchvision.datasets.MNIST`

---

# Part A — Linear Classification Models

## Binary Logistic Regression

A binary classifier implemented completely from scratch using PyTorch tensors.

### Features

- Manual parameter initialization
- Sigmoid activation function
- Binary Cross-Entropy Loss
- Gradient Descent optimization
- Mini-batch training
- Accuracy tracking
- Confusion Matrix visualization

### Classification Task

Distinguishing between:

- Digit 0
- Digit 1

### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 99.76% |
| Test Loss     | 0.0187 |

### Key Observation

The model quickly converges and achieves near-perfect classification accuracy due to the simplicity and separability of the selected classes.

---

## Softmax Regression

A multiclass extension of logistic regression implemented entirely from scratch.

### Features

- Manual Softmax implementation
- Cross-Entropy Loss
- One-hot encoded targets
- Mini-batch Gradient Descent
- Confusion Matrix evaluation
- Per-class accuracy analysis

### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 89.56% |
| Test Loss     | 0.3740 |

### Per-Class Accuracy

| Digit | Accuracy |
| ----- | -------- |
| 0     | 92.99%   |
| 1     | 91.66%   |
| 2     | 89.89%   |
| 3     | 89.48%   |
| 4     | 90.36%   |
| 5     | 86.45%   |
| 6     | 91.64%   |
| 7     | 90.96%   |
| 8     | 85.27%   |
| 9     | 85.94%   |

### PyTorch Verification

To verify the correctness of the custom implementation, a second version was implemented using:

- `nn.Linear`
- `nn.CrossEntropyLoss`
- `torch.optim.SGD`

The PyTorch implementation achieved nearly identical results, validating the mathematical implementation.

---

# Part B — Feedforward Neural Networks

A configurable feedforward neural network implemented using PyTorch.

## Architecture

```text
Input (784)
    ↓
Hidden Layer (128)
    ↓
ReLU
    ↓
Hidden Layer (64)
    ↓
ReLU
    ↓
Output Layer (10)
```

### Features

- Flexible architecture design
- Xavier Initialization
- He Initialization
- SGD Optimizer
- Custom Training Loop
- Early Stopping
- Model Checkpointing
- GPU Support
- Learning Curve Visualization

### Baseline Configuration

| Parameter      | Value     |
| -------------- | --------- |
| Optimizer      | SGD       |
| Learning Rate  | 0.01      |
| Batch Size     | 64        |
| Hidden Layers  | [128, 64] |
| Epochs         | 10        |
| Initialization | Xavier    |

### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 94.59% |
| Test Loss     | 0.1821 |

### Key Observation

The neural network significantly outperformed softmax regression by learning non-linear decision boundaries and more expressive feature representations.

---

# Part C — Hyperparameter Analysis

Extensive experiments were conducted to analyze the effects of different hyperparameters.

---

## Learning Rate Analysis

Tested values:

```python
[0.001, 0.01, 0.1, 1.0]
```

### Findings

- Larger learning rates converged faster.
- Smaller learning rates required significantly more iterations.
- Learning rates of 0.01 and 0.1 provided the best balance between stability and convergence speed.
- Extremely high learning rates risk unstable optimization.

---

## Batch Size Analysis

Tested values:

```python
[16, 32, 64, 128]
```

### Findings

- Small batch sizes introduced noisier gradient estimates.
- Larger batch sizes produced smoother learning curves.
- Batch size 64 provided the best trade-off between speed and performance.

---

## Architecture Analysis

### Hidden Layers Tested

```python
[2, 3, 4, 5]
```

### Neurons Per Layer Tested

```python
[64, 128, 256, 512]
```

### Architecture Comparison

| Configuration | Capacity  | Training Speed | Overfitting Risk |
| ------------- | --------- | -------------- | ---------------- |
| 2 × 64        | Low       | Fast           | Low              |
| 3 × 128       | Medium    | Medium         | Medium           |
| 5 × 256       | High      | Slow           | High             |
| 5 × 512       | Very High | Very Slow      | Very High        |

### Best Practical Configuration

```text
Learning Rate = 0.1
Batch Size = 64
Hidden Layers = 3
Neurons Per Layer = 128
```

This configuration offered the best balance between model performance, computational cost, and training speed.

---

# Model Comparison

| Model                      | Classification Type | Accuracy                   |
| -------------------------- | ------------------- | -------------------------- |
| Logistic Regression        | Binary              | 99.76%                     |
| Softmax Regression         | Multiclass          | 89.56%                     |
| Feedforward Neural Network | Multiclass          | 94.59%                     |
| CNN + Regularization       | Multiclass          | 98.82% Validation Accuracy |

---

## Model Strengths and Weaknesses

### Logistic Regression

**Advantages**

- Fastest training
- Simple implementation
- Highly interpretable

**Limitations**

- Linear decision boundary
- Binary classification in this project

---

### Softmax Regression

**Advantages**

- Supports multiclass classification
- Computationally efficient

**Limitations**

- Limited representational power
- Lower accuracy than neural networks

---

### Feedforward Neural Networks

**Advantages**

- Learns non-linear relationships
- Better feature extraction
- Improved classification accuracy

**Limitations**

- More computationally expensive
- Requires hyperparameter tuning

---

### Convolutional Neural Networks

**Advantages**

- Learns spatial features directly from images
- Highest classification performance
- Superior generalization capability

**Limitations**

- Increased computational requirements
- Larger model complexity

---

# Part D — Advanced Techniques

## Convolutional Neural Networks (CNNs)

Implemented a CNN architecture consisting of:

```text
Conv2D (32 Filters)
      ↓
ReLU
      ↓
Max Pooling
      ↓
Conv2D (64 Filters)
      ↓
ReLU
      ↓
Max Pooling
      ↓
Fully Connected (128)
      ↓
Output Layer (10)
```

### Features

- Convolutional Feature Extraction
- Max Pooling Layers
- Dropout Regularization
- Batch Normalization

---

## Dropout Regularization

Tested dropout rates:

```python
[0.1, 0.3, 0.5, 0.7]
```

### Benefits

- Reduces overfitting
- Improves generalization
- Encourages robust feature learning

---

## Batch Normalization

### Benefits

- Faster convergence
- Improved training stability
- Better gradient flow
- Reduced sensitivity to initialization

---

## CNN Results

| Epoch | Validation Accuracy |
| ----- | ------------------- |
| 1     | 97.85%              |
| 2     | 98.22%              |
| 3     | 98.82%              |
| 4     | 98.74%              |
| 5     | 98.56%              |

### Key Observation

The CNN achieved the best overall performance by leveraging spatial information within the images, demonstrating the superiority of convolutional architectures for image recognition tasks.

---

# Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn
- Torchvision

---

# Repository Structure

```text
.
├── PartA/
│   ├── LogisticRegression
│   ├── SoftmaxRegression
│
├── PartB/
│   ├── FeedforwardNN
│
├── PartC/
│   ├── HyperparameterAnalysis
│
├── PartD/
│   ├── CNN_and_Regularization
│
├── outputs/
│   ├── checkpoints/
│   ├── plots/
│
├── data/
│   ├── mnist_train.csv
│   ├── mnist_test.csv
│
└── README.md
```

---

# Key Takeaways

This project demonstrates the complete progression from traditional machine learning techniques to deep learning architectures for image classification.

Major findings include:

- Logistic Regression performs exceptionally well on simple binary classification tasks.
- Softmax Regression provides a strong multiclass baseline.
- Feedforward Neural Networks significantly improve performance through non-linear modeling.
- Hyperparameter tuning has a substantial impact on convergence and accuracy.
- CNNs achieve the best results by learning spatial features directly from images.
- Batch Normalization and Dropout improve stability and generalization.

---

# Author

**Shams Saied**

Computer Engineering Student
Faculty of Engineering, Alexandria University

If you found this project useful, consider starring the repository.
