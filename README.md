# Dog Breed Classification | Computer Vision

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Transfer%20Learning-2563eb)

**Portfolio highlights:** Five-class image classification, custom CNN baseline, ResNet18 transfer learning, held-out evaluation and Grad-CAM interpretability. See the detailed project notes below.


A computer vision classification system that predicts the breed of a dog from an input image.

This project was developed as part of an AI/ML take-home assignment. The objective is to build, evaluate, compare, and explain a computer vision classification system for exactly five dog breeds.


## Model comparison

| Model | Best validation accuracy | Held-out test accuracy |
| --- | ---: | ---: |
| Custom CNN | 46.36% | — |
| ResNet18 with frozen backbone | 94.55% | — |
| Fine-tuned ResNet18 | 94.55% | 92.17% |

The fine-tuned model achieved **0.9218 macro-F1** on 115 test images, with 9 incorrect predictions. Only the final model was evaluated on the test split in this comparison. See the [notebook](dog_breed_classification.ipynb) and [confusion matrix](outputs/confusion_matrix.png).

### Grad-CAM and error analysis

![Original test image alongside its Grad-CAM overlay](assets/grad-cam.jpg)

The overlay highlights image regions that influenced the model's prediction for this example.

![A misclassified test image with the actual and predicted breed from the notebook](assets/misclassification.jpg)

The [error analysis table](outputs/error_analysis.csv) lists all nine misclassified test images.

## 1. Problem Statement

Given an image that already contains a dog, predict its correct breed.

Dog detection and object detection are not part of this project.

The model assumes that every input image already contains a dog.

This is therefore a 5-class image classification problem.

### Selected Breeds

1. Beagle
2. German Shepherd
3. Golden Retriever
4. Labrador Retriever
5. Siberian Husky


## 2. Dataset

### Dataset Source

The project uses the Stanford Dogs Dataset obtained through Kaggle.

The original dataset contains approximately 20,580 images across 120 dog breeds.

For this assignment, only five breeds were selected.

### Selected Classes

| Class ID | Breed |
|---:|---|
| 0 | Beagle |
| 1 | German Shepherd |
| 2 | Golden Retriever |
| 3 | Labrador Retriever |
| 4 | Siberian Husky |

### Dataset Information

The selected subset was constructed to maintain approximately balanced class distributions.

The final test set contained 115 images:

| Breed | Test Images |
|---|---:|
| Beagle | 23 |
| German Shepherd | 23 |
| Golden Retriever | 23 |
| Labrador Retriever | 23 |
| Siberian Husky | 23 |
| **Total** | **115** |


## 3. Dataset Analysis

The dataset was analyzed before model training.

The analysis included:

- Number of images per breed
- Class distribution
- Image dimensions
- Image quality
- Corrupted image checking
- Duplicate/near-duplicate considerations
- Visual characteristics of the selected breeds

The five selected classes were kept approximately balanced.

The test set was kept completely separate from training and validation data to reduce the risk of data leakage.


## 4. Train / Validation / Test Split

The selected dataset was divided into:

- 70% Training
- 15% Validation
- 15% Testing

The test set was not used during training or model selection.

This separation ensures that the final test metrics represent performance on previously unseen images.



## 5. Data Preprocessing

All images were converted to RGB format and resized to:

224 × 224 pixels

The images were converted into PyTorch tensors.

ImageNet normalization was applied:

Mean:

[0.485, 0.456, 0.406]

Standard Deviation:

[0.229, 0.224, 0.225]

The same normalization was applied to validation and test images.


## 6. Data Augmentation

Data augmentation was applied only to the training set.

The augmentation pipeline included:

- Random Resized Crop
- Random Horizontal Flip
- Random Rotation
- Color Jitter

### Why augmentation?

These transformations help the model handle variations in:

- Dog position
- Orientation
- Lighting
- Camera angle
- Image framing
- Pose

Augmentation also helps reduce overfitting.

Validation and test images were not augmented.


## 7. Baseline Model — Custom CNN

A custom Convolutional Neural Network was implemented as the baseline model.

The purpose of the baseline was to establish a reference point before introducing transfer learning.

### Architecture

Input Image
→ Conv2D 32
→ BatchNorm + ReLU
→ MaxPooling
→ Conv2D 64
→ BatchNorm + ReLU
→ MaxPooling
→ Conv2D 128
→ BatchNorm + ReLU
→ MaxPooling
→ Conv2D 256
→ BatchNorm + ReLU
→ MaxPooling
→ Adaptive Average Pooling
→ Dropout
→ Fully Connected Layer
→ 5 Classes

### Baseline Result

Validation Accuracy:

46.36%

Parameters:

390,661

The custom CNN performed substantially worse than the transfer-learning approach.


## 21. Technologies Used

- Python 3.11
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Grad-CAM
- Jupyter Notebook
- VS Code


## 22. Installation

### Create Virtual Environment

python -m venv venv

### Activate Environment — Windows

venv\Scripts\activate

### Install Dependencies

pip install -r requirements.txt


## 23. Running the Project

Open:

dog_breed_classification.ipynb

Select the:

Python (Dog Breed)

kernel.

Run the notebook cells sequentially.

The notebook contains the complete workflow from dataset analysis through model training, evaluation, error analysis, Grad-CAM, and inference.


## 25. Production Considerations

A production version could expose the model using FastAPI.

Architecture:

Client
↓
FastAPI
↓
Image Preprocessing
↓
ResNet18
↓
Prediction
↓
JSON Response

### CPU vs GPU

The current model achieves approximately:

60.71 ms/image

on CPU.

GPU inference could be considered for higher-throughput applications.

### Model Versioning

Production models should be versioned with:

- Model version
- Dataset version
- Training configuration
- Evaluation metrics

### Monitoring

Important production metrics include:

- Prediction confidence
- Inference latency
- Prediction distribution
- Error rate
- Data drift

### New / Unseen Breeds

The current model supports only five breeds.

An unseen breed will still be classified into one of the five known classes.

A production system should therefore consider:

- Confidence thresholds
- Out-of-distribution detection
- Unknown-breed handling
- Additional training classes
- Periodic retraining

### Model Rollback

Previous validated model versions should be retained so that a previous version can be restored if a new model performs poorly.


## 29. Dataset and License

This project uses the Stanford Dogs Dataset obtained through Kaggle.

The dataset is subject to the original dataset's license and terms of use.

The dataset itself is not claimed as original work by this project.

The source code and experimental work are provided for educational and technical evaluation purposes.

## 30. Author

**Durvesh Sonawane**

Computer Engineering  
AI / Machine Learning / Data Science
