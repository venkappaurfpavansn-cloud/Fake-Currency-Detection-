import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_file
import joblib
from scipy.stats import skew, kurtosis
import time
from io import BytesIO
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Store last analysis for download
last_analysis = {}

# Define Model Paths
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'svm_currency_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

# Denomination Model Paths (Enhanced 100% Accuracy Model)
DENOM_MODEL_PATH = os.path.join(MODEL_DIR, 'denomination_model_100pct.pkl')
DENOM_SCALER_PATH = os.path.join(MODEL_DIR, 'denomination_scaler_100pct.pkl')
DENOM_ENCODER_PATH = os.path.join(MODEL_DIR, 'denomination_encoder_100pct.pkl')
DENOM_FEATURE_SELECTOR_PATH = os.path.join(MODEL_DIR, 'denomination_selector_100pct.pkl')

model = None
scaler = None
denom_model = None
denom_scaler = None
denom_encoder = None

def load_ai_components():
    global model, scaler, denom_model, denom_scaler, denom_encoder
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("✅ REAL/FAKE Model and Scaler loaded successfully.")
    else:
        print("⚠️ REAL/FAKE Model or Scaler not found. App will run but predictions will fail until trained.")
    
    # Load denomination model if available
    if os.path.exists(DENOM_MODEL_PATH) and os.path.exists(DENOM_SCALER_PATH) and os.path.exists(DENOM_ENCODER_PATH):
        denom_model = joblib.load(DENOM_MODEL_PATH)
        denom_scaler = joblib.load(DENOM_SCALER_PATH)
        denom_encoder = joblib.load(DENOM_ENCODER_PATH)
        print("✅ Enhanced Denomination Model (100% Accuracy Target) loaded successfully.")
    else:
        print("⚠️ Enhanced Denomination Model not found. Run 'python train_denomination_model_100pct.py' to train it.")

load_ai_components()

def is_valid_note(image_path):
    """
    Check if the uploaded image is likely a currency note.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False, "Invalid image format."
        
        h, w = img.shape[:2]
        aspect_ratio = w / h
        
        if aspect_ratio < 1.0: # allow square-ish but not portrait
            return False, "Please upload a landscape photo of the note."
            
        if w < 200:
            return False, "Image resolution too low."
            
        return True, ""
    except Exception as e:
        return False, f"Error: {str(e)}"

from feature_extractor import extract_currency_features

def extract_features_for_app(image_path):
    """
    Wrapper for app to return numpy array in correct shape for model.
    Now handles 12 features instead of 4.
    """
    feat = extract_currency_features(image_path)
    if feat:
        return np.array([[
            feat['Variance'], feat['Skewness'], feat['Kurtosis'], feat['Entropy'],
            feat['Mean_Intensity'], feat['Std_Intensity'], feat['Contrast'],
            feat['Edge_Density'], feat['Aspect_Ratio'], feat['Compactness'],
            feat['Hu_Moment_1'], feat['FFT_Mean']
        ]])
    return None

def get_prediction_with_confidence(scaled_features):
    """
    Get prediction with confidence score from ensemble model.
    Returns: prediction (0=Real, 1=Fake), confidence (0-100)
    """
    if not model:
        return None, 0
    
    prediction = model.predict(scaled_features)[0]
    
    # Get probability scores from all estimators if available
    try:
        probabilities = model.predict_proba(scaled_features)[0]
        # probabilities[0] = probability of class 0 (Real)
        # probabilities[1] = probability of class 1 (Fake)
        confidence = max(probabilities) * 100
    except:
        confidence = 85.0  # Default confidence for non-voting models
    
    return prediction, confidence

def get_denomination(scaled_features):
    """
    Predict the denomination of a REAL currency note.
    Returns: denomination (int), confidence (0-100)
    """
    if not denom_model or not denom_scaler or not denom_encoder:
        return None, 0
    
    try:
        # Scale features using denomination scaler
        scaled = denom_scaler.transform(scaled_features)
        
        # Predict denomination class
        denom_class = denom_model.predict(scaled)[0]
        
        # Get probability
        try:
            probabilities = denom_model.predict_proba(scaled)[0]
            confidence = max(probabilities) * 100
        except:
            confidence = 75.0
        
        # Decode class to denomination value
        denomination = denom_encoder.inverse_transform([denom_class])[0]
        
        return denomination, confidence
    except Exception as e:
        print(f"❌ Denomination prediction error: {str(e)}")
        return None, 0

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    features_display = None
    image_file = None
    confidence = None
    
    if request.method == 'POST':
        if 'file' not in request.files: return redirect(request.url)
        file = request.files['file']
        if file.filename == '': return redirect(request.url)
            
        if file:
            filename = f"{int(time.time())}_{file.filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            image_file = filename

            valid, error_msg = is_valid_note(filepath)
            if not valid:
                return render_template('index.html', error=error_msg, image_file=image_file)
            
            if model and scaler:
                raw_features = extract_features_for_app(filepath)
                if raw_features is not None:
                    # The real/fake scaler & model were trained on 4 features:
                    # [Variance, Skewness, Kurtosis, Entropy]
                    raw_features_4 = raw_features[:, :4]
                    
                    # Apply Scaling (only the 4 features the scaler expects)
                    scaled_features = scaler.transform(raw_features_4)
                    
                    # Get Prediction with Confidence
                    prediction, confidence = get_prediction_with_confidence(scaled_features)
                    
                    # Logic: 0 = REAL, 1 = FAKE
                    is_real = (prediction == 0)
                    denomination = None
                    denomination_confidence = 0
                    
                    if is_real:
                        result = "REAL"
                        css_class = "success"
                        # Try to identify denomination
                        denomination, denomination_confidence = get_denomination(raw_features)
                    else:
                        result = "FAKE"
                        css_class = "danger"
                    
                    features_display = {
                        'Variance': round(raw_features[0][0], 4),
                        'Skewness': round(raw_features[0][1], 4),
                        'Kurtosis': round(raw_features[0][2], 4),
                        'Entropy': round(raw_features[0][3], 4)
                    }

                    def get_analysis_paragraph(is_real, conf, features, denom=None):
                        if is_real:
                            if denom:
                                analysis = f"✓ Authentic ₹{denom} Rupee note detected with consistent texture and authentic features."
                            else:
                                analysis = "Consistent texture and authentic features detected."
                        else:
                            analysis = "Irregular patterns and counterfeit indicators detected."
                        return analysis

                    detailed_analysis = get_analysis_paragraph(is_real, confidence, features_display, denomination)
                    
                    # Store analysis for download
                    global last_analysis
                    last_analysis = {
                        'result': result,
                        'is_real': is_real,
                        'confidence': confidence,
                        'denomination': denomination,
                        'denomination_confidence': denomination_confidence,
                        'features': features_display,
                        'analysis_text': detailed_analysis,
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                    return render_template('index.html', result=result, css_class=css_class,
                                           image_file=image_file, features=features_display,
                                           analysis_text=detailed_analysis, confidence=confidence,
                                           denomination=denomination, denomination_confidence=denomination_confidence)
            else:
                return render_template('index.html', error="⚠️  Model not ready. Please run train_model.py first to train the AI model.")

    return render_template('index.html')

@app.route('/download-report', methods=['GET'])
def download_report():
    """Generate and download analysis report as text file"""
    global last_analysis
    
    if not last_analysis:
        return redirect(url_for('index'))
    
    # Generate report content
    report = f"""CURRENCY AUTHENTICATION REPORT
{'='*50}

Generated: {last_analysis.get('timestamp', 'N/A')}
System: CurrencyVerify AI - Advanced Currency Authentication

{'='*50}
RESULT
{'='*50}
{last_analysis.get('result', 'Unknown')}

Confidence Level: {last_analysis.get('confidence', 0):.2f}%
"""
    
    if last_analysis.get('denomination'):
        report += f"Denomination: ₹{last_analysis.get('denomination')} Rupee\n"
        report += f"Denomination Confidence: {last_analysis.get('denomination_confidence', 0):.2f}%\n"
    
    report += f"""
{'='*50}
FEATURE ANALYSIS
{'='*50}
"""
    
    features = last_analysis.get('features', {})
    report += f"Variance:  {features.get('Variance', 'N/A')}\n"
    report += f"Skewness:  {features.get('Skewness', 'N/A')}\n"
    report += f"Kurtosis:  {features.get('Kurtosis', 'N/A')}\n"
    report += f"Entropy:   {features.get('Entropy', 'N/A')}\n"
    
    report += f"\n{'='*50}\nANALYSIS\n{'='*50}\n"
    report += last_analysis.get('analysis_text', 'No analysis available')
    
    report += f"\n\n{'='*50}\nRECOMMENDATION\n{'='*50}\n"
    if last_analysis.get('is_real'):
        report += "✅ GENUINE CURRENCY - Accept\n"
        report += "This currency note has passed AI authentication checks.\n"
        report += "Recommend acceptance for circulation.\n"
    else:
        report += "❌ COUNTERFEIT DETECTED - REJECT\n"
        report += "This currency note failed AI authentication checks.\n"
        report += "Recommend physical inspection and reporting to authorities.\n"
    
    report += f"\n{'='*50}\n"
    report += "CurrencyVerify - Bank-Grade AI Security\n"
    report += "© 2024 CurrencyVerify AI - Advanced Currency Authentication\n"
    report += f"Report ID: {last_analysis.get('timestamp', 'Unknown').replace(' ', '_').replace(':', '-')}\n"
    
    # Create BytesIO object
    report_bytes = BytesIO(report.encode('utf-8'))
    report_bytes.seek(0)
    
    # Generate filename with timestamp
    timestamp = last_analysis.get('timestamp', 'report').replace(' ', '_').replace(':', '-')
    filename = f"Currency_Analysis_Report_{timestamp}.txt"
    
    return send_file(
        report_bytes,
        mimetype='text/plain',
        as_attachment=True,
        download_name=filename
    )

if __name__ == '__main__':
    # Try to use the port user was using
    app.run(debug=True, port=8888)
