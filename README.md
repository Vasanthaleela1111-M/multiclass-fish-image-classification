# 🐟 Multiclass Fish Image Classification Using Deep Learning

An AI-powered fish image classification application built using **Deep Learning, Transfer Learning, ResNet50, and Streamlit**. The application identifies fish images across 11 categories and includes an Unknown / Unsupported Image Detection mechanism.

The trained ResNet50 model and its reference data are hosted on Hugging Face, while the Streamlit application provides an interactive interface for image-based predictions.

---

## 🚀 Project Overview

This project focuses on developing an intelligent image classification system capable of recognizing different fish categories using deep learning techniques.

Multiple deep learning architectures were evaluated, and ResNet50 was selected as the final prediction model based on its reported test accuracy.

Users can upload a fish image through the Streamlit interface and receive:

- Predicted fish category.
- Model prediction score.
- Feature distance.
- Unknown / Unsupported category detection.
- Category-wise distance and threshold analysis.

## ✨ Key Features

- **Multiclass Fish Classification:** Recognizes 11 different fish categories.
- **ResNet50 Transfer Learning:** Uses a pretrained ResNet50 architecture fine-tuned for fish classification.
- **Unknown Image Detection:** Uses Mahalanobis distance and class-specific thresholds to identify unsupported images.
- **Image Upload:** Supports JPG, JPEG, and PNG image formats.
- **Model Comparison:** Displays performance metrics for six deep learning architectures.
- **Interactive Dashboard:** Built using Streamlit with a clean navigation interface.
- **Cloud-Based Model Hosting:** Stores large model files on Hugging Face Hub instead of the GitHub repository.

## 🧠 Deep Learning Models Evaluated

The project evaluates six deep learning architectures:

| Model | Description |
|---|---|
| CNN | Custom Convolutional Neural Network |
| VGG16 | Pretrained CNN architecture |
| ResNet50 | Residual Network with Transfer Learning |
| MobileNet | Lightweight pretrained CNN |
| InceptionV3 | Multi-scale feature extraction architecture |
| EfficientNetB0 | Efficient convolutional neural network |

**Final Selected Model: ResNet50**

ResNet50 achieved the highest reported test accuracy among the evaluated models.

## 📊 Model Performance Comparison

The following metrics are reported by the project:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| CNN | 11.26% | 6.46% | 11.26% | 6.49% |
| VGG16 | 98.78% | 98.75% | 98.78% | 98.76% |
| ResNet50 | **99.84%** | **99.84%** | **99.84%** | **99.83%** |
| MobileNet | 99.72% | 99.72% | 99.72% | 99.71% |
| InceptionV3 | 99.53% | 99.54% | 99.53% | 99.53% |
| EfficientNetB0 | 99.78% | 99.77% | 99.78% | 99.78% |

**Test Dataset:** 3,197 images.

*Note: These are the evaluation values recorded in the project code. Actual reproducibility depends on the original dataset, preprocessing, and evaluation setup.*

## 🐠 Supported Fish Categories

The application supports the following 11 categories:

1. Animal Fish
2. Animal Fish Bass
3. Black Sea Sprat
4. Gilt Head Bream
5. Horse Mackerel
6. Red Mullet
7. Red Sea Bream
8. Sea Bass
9. Shrimp
10. Striped Red Mullet
11. Trout

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning and model inference |
| ResNet50 | Fish image classification |
| NumPy | Numerical computations |
| Pandas | Prediction analysis and comparison tables |
| Pillow | Image loading and processing |
| Streamlit | Interactive web application |
| Hugging Face Hub | Model file hosting and downloading |
| Git & GitHub | Source code management |
| Streamlit Community Cloud | Application deployment |

## 🔄 Application Workflow

1. User uploads a fish image.
2. The uploaded image is converted to RGB format.
3. The image is resized to 224 × 224 pixels.
4. ResNet50 preprocessing is applied.
5. The trained ResNet50 model generates prediction probabilities.
6. An intermediate feature representation is extracted.
7. Mahalanobis distance is calculated against the stored class reference statistics.
8. The nearest category is identified.
9. The class-specific threshold is used for unknown image detection.
10. The application displays the classification result and analysis.

## 🛡️ Unknown / Unsupported Image Detection

In addition to normal fish classification, this project implements an unknown image detection mechanism.

It uses:

- Class mean feature vectors.
- Class precision matrices.
- Class-specific rejection thresholds.
- Mahalanobis distance calculation.

The extracted image features are compared against the reference statistics of the 11 supported categories.

If the calculated distance exceeds the selected category's threshold, the application identifies the image as:

**Unknown / Unsupported Category**

This helps prevent the application from confidently assigning every uploaded image to a supported fish category.

## 📁 Project Structure

```text
multiclass-fish-image-classification/
│
├── fish.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

**Model files are hosted separately on Hugging Face Hub:**

```text
fish-classification-resnet50/
│
├── resnet50_fish_classifier.h5
│
└── fish_ood_reference.npz
```

The application downloads these files automatically using `huggingface_hub`.

## 🧰 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Vasanthaleela1111-M/multiclass-fish-image-classification.git
```

### 2. Navigate to the Project Directory

```bash
cd multiclass-fish-image-classification
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run fish.py
```

The application will open in your browser.

## 📦 Dependencies

The application requires the following Python packages:

```text
streamlit
tensorflow
numpy
pandas
Pillow
huggingface_hub
```

Use a Python version supported by the installed TensorFlow release. Python 3.12 is a suitable starting point for this project.

## ☁️ Model Hosting and Deployment

The trained model is approximately 171 MB and is hosted separately on Hugging Face Hub.

**Hugging Face Model Repository:**

https://huggingface.co/VasanthaleelaM/fish-classification-resnet50

The application uses `hf_hub_download()` to retrieve the model and unknown detection reference file at runtime.

This approach keeps large model files outside the GitHub source repository.

**Deployment Platform:** Streamlit Community Cloud

## 🌐 Live Application

**Streamlit App:**

https://multiclass-fish-image-classification-0210.streamlit.app/

## 👩‍💻 Developer

**Vasantha Leela M**

B.E. Computer Science and Engineering

**Areas of Interest:**
- Artificial Intelligence
- Machine Learning
- Deep Learning
- Computer Vision
- Transfer Learning
- AI-Based Applications

## 🎯 Project Objective

The primary objective of this project is to develop a practical deep learning application that combines multiclass image classification with unknown image detection.

It demonstrates how transfer learning, feature extraction, statistical distance measurement, and cloud deployment can be integrated into an end-to-end AI application.

---

**Built with Python, TensorFlow, ResNet50, and Streamlit.** 🐟
