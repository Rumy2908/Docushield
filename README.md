# DocuShield – AI-Based Document Verification & Tampering Detection System

#Project Overview

DocuShield is an AI-based document verification and tampering detection system designed to identify potentially manipulated documents using deep learning techniques.

The system analyzes uploaded document images to classify them as authentic or tampered and aims to identify suspicious regions within documents. It combines image classification and image segmentation techniques to support document authenticity assessment.

# Objectives

- Detect potential document tampering using deep learning.
- Classify documents as authentic or tampered.
- Identify suspicious regions in document images.
- Provide a simple interface for document verification.
- Explore AI-based approaches to improve document security and reliability.

# Key Features

- **Document Classification:** Predicts whether an uploaded document is authentic or tampered.
- **Tampering Localization:** Uses image segmentation to highlight potentially manipulated regions.
- **Deep Learning Integration:** Implements CNN-based classification and U-Net-based localization.
- **Flask Backend:** Connects trained models with the web application.
- **Document Upload:** Allows users to upload document images for analysis.

#Model Architecture

DocuShield uses two deep learning models:

## 1. CNN-Based Classification Model
- Used to classify document images as authentic or tampered.
- Learns visual patterns and features from document images.
- Built and trained using TensorFlow/Keras.

## 2. U-Net-Based Localization Model
- Used for pixel-level tampering localization.
- Based on a MobileNetV2 encoder with a U-Net architecture.
- Generates segmentation masks to identify potentially manipulated regions.

# Dataset

The project uses the **Kriyam TamperFlow dataset**.

- Total Images: 2,307
- Unique Document IDs: 769
- Image variants: C0, C2 and C4
- Dataset includes authentic and tampered document images.

The dataset was divided into training, validation and testing sets for model development and evaluation.

#Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Image Processing | OpenCV |
| Model Architecture | CNN, U-Net, MobileNetV2 |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Model Storage | Keras |

# Model Evaluation

## Classification Model
- Test AUC: 0.742
- Test Accuracy: Approximately 91%

**Note:** The dataset is imbalanced, and the model has limited recall for authentic documents. Therefore, accuracy alone does not represent its complete performance.

## Localization Model
- Best validation Mean IoU: 0.1021
- Selected threshold: 0.2

Localization performance is still an area for improvement.

# Installation & Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd DocuShield
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment:

Windows:
```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the Flask application:

```bash
python app.py
```

7. Open the application in your browser:

```text
http://127.0.0.1:5000
```

#Future Scope

- Improve classification performance, especially authentic document recall.
- Enhance tampering localization accuracy.
- Integrate OCR-based text comparison.
- Add metadata analysis and QR-based verification.
- Implement document history and multi-document comparison.
- Generate downloadable PDF verification reports.

#Limitations

DocuShield is an experimental AI-based document verification system. Its predictions are not guaranteed proof of authenticity and should not be treated as legal verification. Model performance depends on the quality and characteristics of the input document and training dataset.

