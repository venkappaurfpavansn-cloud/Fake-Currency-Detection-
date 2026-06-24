import os
import pandas as pd
from feature_extractor import extract_currency_features

# Define paths
REAL_PATH = 'Dataset/Real'
FAKE_PATH = 'Dataset/Fake'
OUTPUT_CSV = 'custom_dataset.csv'

def main():
    data = []
    print("🚀 Starting Feature Extraction for Custom Dataset...")
    
    # 1. Process Real Images
    if os.path.exists(REAL_PATH):
        files = [f for f in os.listdir(REAL_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Found {len(files)} Real images.")
        for file in files:
            path = os.path.join(REAL_PATH, file)
            features_dict = extract_currency_features(path)
            if features_dict:
                features_list = [
                    features_dict['Variance'],
                    features_dict['Skewness'],
                    features_dict['Kurtosis'],
                    features_dict['Entropy'],
                    0 # Label 0 = Real
                ]
                data.append(features_list)
    else:
        print(f"Directory {REAL_PATH} not found.")

    # 2. Process Fake Images
    if os.path.exists(FAKE_PATH):
        files = [f for f in os.listdir(FAKE_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Found {len(files)} Fake images.")
        for file in files:
            path = os.path.join(FAKE_PATH, file)
            features_dict = extract_currency_features(path)
            if features_dict:
                features_list = [
                    features_dict['Variance'],
                    features_dict['Skewness'],
                    features_dict['Kurtosis'],
                    features_dict['Entropy'],
                    1 # Label 1 = Fake
                ]
                data.append(features_list)
    else:
        print(f"Directory {FAKE_PATH} not found.")

    # 3. Save to CSV
    if len(data) > 0:
        columns = ['variance', 'skewness', 'curtosis', 'entropy', 'class']
        df = pd.DataFrame(data, columns=columns)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"✅ Success! Created {OUTPUT_CSV} with {len(data)} samples.")
    else:
        print("❌ No images processed. Please verify your Dataset/Real and Dataset/Fake folders.")

if __name__ == "__main__":
    main()
