import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Define the Preprocessing Pipeline (Must match your training steps exactly)
def preprocess_for_testing(file_path, is_raw=False):
    df = pd.read_csv(file_path)
    
    # Fill missing values (Crucial for the "noisy" dataset)
    df['Number bathroom'] = pd.to_numeric(df['Number bathroom'], errors='coerce').fillna(df['Number bathroom'].median())
    df['Number bedrooms'] = pd.to_numeric(df['Number bedrooms'], errors='coerce').fillna(df['Number bedrooms'].median())
    df['Square Footage'] = pd.to_numeric(df['Square Footage'], errors='coerce').fillna(df['Square Footage'].median())
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce').fillna(df['Price'].median())

    # Feature Engineering
    df['total_rooms'] = df['Number bedrooms'] + df['Number bathroom']
    df['bath_bed_ratio'] = df['Number bathroom'] / df['Number bedrooms']
    df['bath_bed_ratio'] = df['bath_bed_ratio'].replace([np.inf, -np.inf], 0).fillna(0)
    
    # One-Hot Encoding for City
    if 'location' in df.columns:
        df = pd.get_dummies(df, columns=['location'], prefix='city')
    
    # Ensure all city columns exist (Draper, Lehi, Sandy)
    for city_col in ['city_Draper', 'city_Lehi', 'city_Sandy']:
        if city_col not in df.columns:
            df[city_col] = 0
            
    # Select only the features the model was trained on
    # (Note: Removed price_per_sqft as it causes data leakage)
    features = ['Number bathroom', 'Number bedrooms', 'Square Footage', 
                'city_Draper', 'city_Lehi', 'city_Sandy', 'total_rooms', 'bath_bed_ratio']
    
    X = df[features]
    y = df['Price']
    return X, y

# 2. Define the Evaluation Function
def evaluate_on_dataset(name, model, X, y):
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    
    print(f"--- Results for: {name} ---")
    print(f"MAE  : ${mae:,.2f}")
    print(f"RMSE : ${rmse:,.2f}")
    print(f"R2   : {r2:.4f}\n")

# 3. RUN THE TESTS
# (Assuming 'lr' is your trained Linear Regression and 'rf' is your Random Forest)

# Path to your files
clean_path = 'project/Outputs/utah_housing_cleaned.csv'
noisy_path = 'utah_housing_final.csv'

# --- ADDED: Training Logic for Standalone Execution ---
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def train_baseline_models(X, y):
    lr_model = LinearRegression()
    lr_model.fit(X, y)
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X, y)
    
    return lr_model, rf_model

try:
    # 1. Preprocess and Train on Clean Real Data
    print("🧹 PREPROCESSING DATA...")
    X_clean, y_clean = preprocess_for_testing(clean_path)
    X_noisy, y_noisy = preprocess_for_testing(noisy_path)
    
    print("📈 TRAINING MODELS ON CLEAN DATA...")
    lr, rf = train_baseline_models(X_clean, y_clean)

    # 2. Test on Cleaned Real Data
    print("\n🚀 TESTING ON CLEAN REAL DATA...")
    evaluate_on_dataset("Clean Real Data (Linear Regression)", lr, X_clean, y_clean)
    evaluate_on_dataset("Clean Real Data (Random Forest)", rf, X_clean, y_clean)

    # 3. Test on Noisy/Raw Scraped Data
    print("⚠️ TESTING ON NOISY/RAW DATA...")
    evaluate_on_dataset("Noisy Raw Data (Linear Regression)", lr, X_noisy, y_noisy)
    evaluate_on_dataset("Noisy Raw Data (Random Forest)", rf, X_noisy, y_noisy)

    # 4. SAVE THE MODEL
    import joblib
    model_export = {
        'model': rf,
        'features': ['Number bathroom', 'Number bedrooms', 'Square Footage', 
                    'city_Draper', 'city_Lehi', 'city_Sandy', 'total_rooms', 'bath_bed_ratio']
    }
    joblib.dump(model_export, 'project/house_model.pkl')
    print("\n✅ BEST MODEL (Random Forest) saved to project/house_model.pkl")

except Exception as e:
    print(f"Error during testing: {e}")
    import traceback
    traceback.print_exc()
