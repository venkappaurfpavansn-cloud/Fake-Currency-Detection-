import cv2
import numpy as np
from scipy.stats import skew, kurtosis

def preprocess_and_crop(img):
    """
    Attempts to detect the currency note in the image and crop it.
    Useful for photos taken 'outside' with a background.
    Enhanced with better preprocessing.
    """
    if img is None: 
        return None
    
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # 3. Bilateral filter to preserve edges while reducing noise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 4. Edge detection with Canny
    edged = cv2.Canny(gray, 30, 100)
    
    # 5. Morphological operations to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    
    # 6. Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return cv2.resize(gray, (400, 400))

    # 7. Find the largest contour (likely the note)
    large_cnt = max(contours, key=cv2.contourArea)
    
    # 8. Get bounding box and crop
    x, y, w, h = cv2.boundingRect(large_cnt)
    
    # Area check: if the detected area is too small, fallback to original
    if w * h < (img.shape[0] * img.shape[1] * 0.1): 
        return cv2.resize(gray, (400, 400))
        
    cropped = gray[y:y+h, x:x+w]
    return cv2.resize(cropped, (400, 400))

def extract_currency_features(image_path):
    """
    Extracts 12 high-quality features for currency authentication.
    Enhanced features for better denomination classification.
    Features: Variance, Skewness, Kurtosis, Entropy, Color features, Shape features
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Preprocess (Crop and enhance)
    processed_img = preprocess_and_crop(img)
    if processed_img is None:
        return None

    # Convert to float for calculations
    processed_img = processed_img.astype(np.float64)

    # Feature 1: Variance of Laplacian (Texture/Sharpness)
    laplacian = cv2.Laplacian(processed_img, cv2.CV_64F)
    variance = np.var(laplacian)
    variance = variance / 1000.0  # Scale down

    # Feature 2: Skewness (Asymmetry of distribution)
    skewness = skew(laplacian.flatten())

    # Feature 3: Kurtosis (Heaviness of tails)
    kurtosis_val = kurtosis(laplacian.flatten())

    # Feature 4: Entropy (Information content/texture complexity)
    hist = cv2.calcHist([processed_img.astype(np.uint8)], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    hist = hist[hist > 0]  # Remove zero bins
    entropy = -np.sum(hist * np.log2(hist))
    entropy = entropy - 4.0  # Center around 0

    # Additional Features for Better Classification

    # Feature 5: Mean intensity
    mean_intensity = np.mean(processed_img)

    # Feature 6: Standard deviation of intensity
    std_intensity = np.std(processed_img)

    # Feature 7: Contrast (RMS contrast)
    contrast = np.sqrt(np.mean((processed_img - mean_intensity) ** 2))

    # Feature 8: Edge density (percentage of edge pixels)
    edges = cv2.Canny(processed_img.astype(np.uint8), 100, 200)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

    # Feature 9: Aspect ratio (width/height)
    h, w = processed_img.shape[:2]
    aspect_ratio = w / h if h > 0 else 1.0

    # Feature 10: Compactness (area/perimeter ratio)
    contours, _ = cv2.findContours(processed_img.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        compactness = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
    else:
        compactness = 0

    # Feature 11: Hu moments (shape descriptors)
    if contours:
        moments = cv2.moments(largest_contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        hu_moment_1 = hu_moments[0] if len(hu_moments) > 0 else 0
    else:
        hu_moment_1 = 0

    # Feature 12: FFT magnitude (frequency domain feature)
    f_transform = np.fft.fft2(processed_img)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1e-10)  # Add small value to avoid log(0)
    fft_mean = np.mean(magnitude_spectrum)

    return {
        "Variance": round(float(variance), 6),
        "Skewness": round(float(skewness), 6),
        "Kurtosis": round(float(kurtosis_val), 6),
        "Entropy": round(float(entropy), 6),
        "Mean_Intensity": round(float(mean_intensity), 6),
        "Std_Intensity": round(float(std_intensity), 6),
        "Contrast": round(float(contrast), 6),
        "Edge_Density": round(float(edge_density), 6),
        "Aspect_Ratio": round(float(aspect_ratio), 6),
        "Compactness": round(float(compactness), 6),
        "Hu_Moment_1": round(float(hu_moment_1), 6),
        "FFT_Mean": round(float(fft_mean), 6)
    }
