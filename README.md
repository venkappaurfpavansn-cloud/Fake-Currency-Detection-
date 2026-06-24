# Fake Currency Detection System 💸

## 📌 Project Overview
This is a Machine Learning based web application that detects whether a currency note is **Real** or **Fake**. It uses Image Processing (OpenCV) and Support Vector Machine (SVM) algorithm to analyze the texture of uploaded currency images.

## 📂 Project Structure
```
Fake_Currency_Detection_System/
│
├── app.py                     # 🚀 Main Flask Backend (Server)
├── train_model.py             # 🧠 AI Training Script
├── requirements.txt           # 📦 List of required libraries
├── setup_and_run.bat          # ⚡ One-click installer & launcher
├── banknote_authentication.csv # 📊 Dataset for training
│
├── models/                    # 💾 Folder to save trained AI models
│   └── svm_currency_model.pkl #    The saved "Brain" of the AI
│
├── static/                    # 🎨 Public assets (CSS, Images)
│   ├── css/
│   │   └── style.css          #    Website styling (Colors, Fonts)
│   └── uploads/               #    Temp folder for user uploaded images
│
└── templates/                 # 🌐 HTML Files (Frontend)
    └── index.html             #    The main User Interface
```

## 🛠 Technologies Used
- **Frontend:** HTML, CSS, JavaScript (Jin ja2 Templates)
- **Backend:** Python, Flask
- **Machine Learning:** Scikit-Learn (SVM Algorithm)
- **Image Processing:** OpenCV, SciPy

## 🚀 How to Run
1. **Double-click** the `setup_and_run.bat` file.
   - It will install dependencies.
   - It will train the model.
   - It will start the server.
2. Open your browser and go to: `http://127.0.0.1:8888`

## 📸 Using Your Own Dataset
If you have your own images of Real/Fake currency:
1. Put Real images in `Dataset/Real`
2. Put Fake images in `Dataset/Fake`
3. Run this command:
   ```bash
   python create_dataset_from_images.py
   ```
4. It will generate `custom_dataset.csv`.
5. Open `train_model.py` and change line 10 to:
   ```python
   DATA_PATH = 'custom_dataset.csv'
   ```
6. Re-run `train_model.py`.

## 🖼 Image Preprocessing Steps
The system prepares images using these steps (see `preprocessing_demo.py`):
1. **Resize:** Converts all images to `500x300` pixels for consistency.
2. **Grayscale:** Converts color images to black & white to focus on texture patterns.
3. **Noise Removal:** Uses Gaussian Blur to remove dust marks or camera noise.
4. **Feature Extraction:** Calculates mathematical values (Variance, Skewness) from the clean image.

## 🧬 Feature Extraction Mathematics
SVM logic relies on these 4 mathematical features:
- **Variance (Texture):** $\sigma^2 = \frac{1}{N} \sum (x_i - \mu)^2$. High values mean sharp details (Real), low values mean blurry (Fake).
- **Skewness (Balance):** Measures histogram asymmetry. Fake notes often have skewed distributions due to reproduction errors.
- **Kurtosis (Sharpness):** Measures "peakedness". Real notes have very sharp, high-peaked patterns.
- **Entropy (Complexity):** $-\sum p_i \log p_i$. measures the information randomness. Intricate security patterns have specific entropy profiles.

## 👨‍💻 Developed For
MCA Mini Project - Fake Currency Detection using Machine Learning.
