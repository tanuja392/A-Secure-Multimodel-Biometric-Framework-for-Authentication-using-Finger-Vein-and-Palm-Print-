# 🔐 Biometric Authentication System

## 📌 Overview
This project is a biometric authentication system that uses **finger vein and palm print images** to identify users securely. It combines multiple biometric traits to improve accuracy and reliability compared to single biometric systems.

---

## 🚀 Features
- Multi-biometric authentication (Finger Vein + Palm Print)
- Image preprocessing using OpenCV
- Feature extraction using ResNet50 (CNN)
- Classification using Support Vector Machine (SVM)
- Feature fusion for improved accuracy
- User-friendly web interface

---

## 🛠️ Technologies Used
- Python  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- Scikit-learn  
- Flask  
- HTML, CSS, JavaScript  

---

## 📂 Project Structure
biometric-authentication/
│── backend/
│── frontend/
│── datasets/
│── uploads/
│── temp_extracted/
│── requirements.txt
│── flask_api.py


---

## ⚙️ How It Works
1. User uploads finger vein and palm print images  
2. Images are preprocessed (grayscale, noise removal, resizing)  
3. ResNet50 extracts important features  
4. Features are combined using fusion technique  
5. SVM classifies user as genuine or imposter  
6. Result is displayed on the web interface  
