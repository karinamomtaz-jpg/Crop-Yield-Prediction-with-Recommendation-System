import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🌾 BANGLADESH SMART FARMING SYSTEM 🌾")
print("Crop Yield Prediction + Crop Recommendation + AI Assistant")
print("="*60)

# ========== LOAD BOTH DATASETS ==========
print("\n📂 Loading datasets...")

# Dataset 1: Your existing Agroclimatic dataset
df_yield = pd.read_csv('Bangladesh Agroclimatic Crop Yield (2000-2024).csv')
print(f"✅ Agroclimatic Dataset: {df_yield.shape[0]} rows, {df_yield.shape[1]} cols")
print(f"   → Contains: Boro Rice yield data (2000-2024)")

# Dataset 2: SPAS-Dataset-BD (for crop recommendation)
try:
    df_rec = pd.read_csv('SPAS-Dataset-BD.csv')
    print(f"✅ SPAS Dataset: {df_rec.shape[0]} rows, {df_rec.shape[1]} cols")
    print(f"   → Columns: {df_rec.columns.tolist()[:10]}...")
except FileNotFoundError:
    print("❌ SPAS-Dataset-BD.csv not found!")
    print("   Please check the file name and location")
    exit()

# ========== PART 1: YIELD PREDICTION MODEL ==========
print("\n" + "="*60)
print("📊 PART 1: CROP YIELD PREDICTION MODEL")
print("="*60)

# Features for yield prediction
yield_features = ['Max temp', 'Min temp', 'Humidity', 'Precipitation Corrected Sum', 
                  'Root Zone Soil Wetness', 'Surface Soil Wetness', 'Earth Skin Temp']

X_yield = df_yield[yield_features]
y_target = df_yield['Crop yield']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_yield, y_target, test_size=0.2, random_state=42)

# Train Random Forest Regressor
yield_model = RandomForestRegressor(n_estimators=100, random_state=42)
yield_model.fit(X_train, y_train)

# Evaluate
y_pred = yield_model.predict(X_test)
print(f"📈 Model Performance:")
print(f"   R² Score: {r2_score(y_test, y_pred):.3f}")
print(f"   MAE: {mean_absolute_error(y_test, y_pred):.3f} M.ton/hectares")

# Save model
with open('yield_model.pkl', 'wb') as f:
    pickle.dump(yield_model, f)
print("✅ Yield model saved as 'yield_model.pkl'")

# ========== PART 2: CROP RECOMMENDATION MODEL ==========
print("\n" + "="*60)
print("📊 PART 2: CROP RECOMMENDATION MODEL")
print("="*60)

# Check SPAS dataset columns
print(f"📋 SPAS Dataset columns: {df_rec.columns.tolist()}")

# Find crop column (different possible names)
crop_col = None
for col in ['Crop Name', 'Crop', 'crop', 'Crop_Type', 'Crops']:
    if col in df_rec.columns:
        crop_col = col
        break

if crop_col:
    unique_crops = df_rec[crop_col].nunique()
    print(f"📋 Total crops available: {unique_crops}")
    print(f"   Sample crops: {df_rec[crop_col].unique()[:10]}")
    
    # Find temperature and humidity columns
    temp_col = None
    humidity_col = None
    
    for col in df_rec.columns:
        if 'temp' in col.lower() or 'temperature' in col.lower():
            temp_col = col
        if 'hum' in col.lower() or 'humidity' in col.lower():
            humidity_col = col
    
    if temp_col and humidity_col:
        print(f"   Using Temperature column: {temp_col}")
        print(f"   Using Humidity column: {humidity_col}")
        
        # Features for recommendation
        rec_features = [temp_col, humidity_col]
        
        # Prepare data
        X_rec = df_rec[rec_features].dropna()
        y_rec = df_rec.loc[X_rec.index, crop_col]
        
        # Encode crop names
        le = LabelEncoder()
        y_rec_encoded = le.fit_transform(y_rec)
        
        # Train classifier
        rec_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rec_model.fit(X_rec, y_rec_encoded)
        
        # Evaluate
        y_rec_pred = rec_model.predict(X_rec)
        print(f"📈 Model Accuracy: {accuracy_score(y_rec_encoded, y_rec_pred)*100:.1f}%")
        
        # Save model and encoder
        with open('recommendation_model.pkl', 'wb') as f:
            pickle.dump(rec_model, f)
        with open('label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        print("✅ Recommendation model saved")
    else:
        print("❌ Temperature/Humidity columns not found!")
        rec_model = None
else:
    print("❌ Crop column not found in SPAS dataset!")
    rec_model = None

# ========== PART 3: PREDICTION FUNCTIONS ==========
def predict_yield(temp, humidity, rainfall, soil_wetness=0.5):
    """Predict Boro Rice yield based on conditions"""
    input_data = pd.DataFrame([[
        temp, temp-10, humidity, rainfall, soil_wetness, soil_wetness, 28.0
    ]], columns=yield_features)
    prediction = yield_model.predict(input_data)[0]
    return prediction

def recommend_crop(temp, humidity):
    """Recommend best crop based on conditions"""
    if rec_model is not None:
        with open('label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        
        input_data = pd.DataFrame([[temp, humidity]], columns=rec_features)
        prediction_encoded = rec_model.predict(input_data)[0]
        crop_name = le.inverse_transform([prediction_encoded])[0]
        
        # Get confidence
        probs = rec_model.predict_proba(input_data)[0]
        confidence = max(probs) * 100
        
        return crop_name, confidence
    else:
        # Rule-based fallback recommendation
        if temp > 30:
            return "Boro Rice", 85
        elif temp > 25:
            return "Aman Rice", 80
        else:
            return "Wheat", 75

# ========== PART 4: MAIN INTERFACE ==========
print("\n" + "="*60)
print("🌾 WELCOME TO SMART FARMING SYSTEM 🌾")
print("="*60)

print("\n📋 What this system provides:")
print("   1. 🌱 Predict how many tons of Boro Rice you will get")
print("   2. 🌾 Recommend which crop is best for your land")
print("   3. 💬 Answer your farming questions (coming soon with Gemini)")

while True:
    print("\n" + "-"*40)
    print("📋 MAIN MENU:")
    print("   1. 🌱 Predict Boro Rice Yield")
    print("   2. 🌾 Get Crop Recommendation")
    print("   3. 📊 Show Best Divisions for Boro Rice")
    print("   4. 🚪 Exit")
    
    choice = input("\n👉 Select option (1-4): ")
    
    if choice == '1':
        print("\n📊 Enter your field conditions:")
        try:
            temp = float(input("   Temperature (°C): "))
            humidity = float(input("   Humidity (%): "))
            rainfall = float(input("   Rainfall (mm): "))
            
            yield_pred = predict_yield(temp, humidity, rainfall)
            print(f"\n🌾 Predicted Boro Rice Yield: {yield_pred:.2f} M.ton/hectares")
            
            if yield_pred > 3.5:
                print("   ✅ Excellent! High yield expected.")
                print("   💡 Tip: Maintain water level 5-10 cm")
            elif yield_pred > 2.5:
                print("   📈 Good yield expected.")
                print("   💡 Tip: Apply fertilizer at right time")
            else:
                print("   ⚠️ Low yield predicted.")
                print("   💡 Tip: Consider irrigation or better fertilizer")
        except:
            print("   Please enter valid numbers!")
    
    elif choice == '2':
        print("\n📊 Enter your field conditions:")
        try:
            temp = float(input("   Temperature (°C): "))
            humidity = float(input("   Humidity (%): "))
            
            crop, confidence = recommend_crop(temp, humidity)
            print(f"\n🌾 Recommended Crop: {crop}")
            print(f"   Confidence: {confidence:.1f}%")
            
            # Additional tips based on crop
            if 'Boro' in crop:
                print("   💡 Boro rice grows best in Nov-May, needs 1500-2000mm water")
            elif 'Aman' in crop:
                print("   💡 Aman rice grows in monsoon (Jun-Nov), rain-fed")
            elif 'Wheat' in crop:
                print("   💡 Wheat grows in winter (Nov-Mar), needs less water")
        except:
            print("   Please enter valid numbers!")
    
    elif choice == '3':
        print("\n📊 Best Divisions for Boro Rice (Average Yield 2000-2024):")
        division_stats = df_yield.groupby('Division')['Crop yield'].agg(['mean', 'count']).sort_values('mean', ascending=False)
        for div, row in division_stats.iterrows():
            print(f"   {div}: {row['mean']:.2f} M.ton/hectares ({int(row['count'])} records)")
        
        print("\n💡 Recommendation: Plant Boro Rice in Sylhet or Chittagong for best yield")
    
    elif choice == '4':
        print("\n👋 Happy Farming! Stay safe!")
        break
    
    else:
        print("Invalid choice! Please select 1-4")

print("\n" + "="*60)
print("✅ System Demo Complete!")
print("="*60)