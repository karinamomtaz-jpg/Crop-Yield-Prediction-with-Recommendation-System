import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("="*50)
print("CROP YIELD PREDICTION SYSTEM")
print("="*50)

# Load the CSV file
try:
    df = pd.read_csv('Bangladesh Agroclimatic Crop Yield (2000-2024).csv')
    print("\n✅ Dataset loaded successfully!")
    print(f"📊 Total rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print(f"\n📋 Column names:\n{df.columns.tolist()}")
    print(f"\n👀 First 3 rows:\n{df.head(3)}")
    
    # Check for missing values
    print(f"\n🔍 Missing values:\n{df.isnull().sum()}")
    
    # Basic stats - FIXED column name
    print(f"\n📈 Crop Yield Statistics:")
    print(df['Crop yield'].describe())
    
    print("\n" + "="*50)
    print("MACHINE LEARNING MODEL")
    print("="*50)
    
    # Select features for prediction
    feature_columns = ['Max temp', 'Min temp', 'Humidity', 'Precipitation Corrected Sum', 
                       'Root Zone Soil Wetness', 'Surface Soil Wetness', 'Earth Skin Temp',
                       'Max Wind Speed', 'Min wind speed', 'All Sky Surface Total PAR']
    
    X = df[feature_columns]  # Features
    y = df['Crop yield']  # Target (what we want to predict)
    
    print(f"\n🔧 Features used: {len(feature_columns)} climate factors")
    print(f"🎯 Target: Crop yield (M.ton/hectares)")
    
    # Split data for training and testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n📚 Training data: {len(X_train)} rows")
    print(f"🧪 Testing data: {len(X_test)} rows")
    
    # Train Random Forest Model
    print("\n🔄 Training Random Forest Model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model training complete!")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate model
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print(f"\n📊 R² Score: {r2_score(y_test, y_pred):.3f}")
    print(f"   (1.0 = perfect prediction, 0 = random guess)")
    print(f"\n📊 MAE (Mean Absolute Error): {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"   (Average prediction error in M.ton/hectares)")
    
    # Feature importance
    importance = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\n🔑 TOP 5 Most Important Factors for Crop Yield:")
    for i, row in importance.head(5).iterrows():
        print(f"   {row['Feature']}: {row['Importance']:.3f}")
    
    # Visualization
    print("\n" + "="*50)
    print("VISUALIZATIONS")
    print("="*50)
    
    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(10, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, color='green')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Crop Yield')
    plt.ylabel('Predicted Crop Yield')
    plt.title('Actual vs Predicted Crop Yield')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Plot 2: Feature Importance
    plt.figure(figsize=(10, 5))
    plt.barh(importance['Feature'][:5], importance['Importance'][:5], color='skyblue')
    plt.xlabel('Importance')
    plt.title('Top 5 Features Affecting Crop Yield')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Sample prediction example
    print("\n" + "="*50)
    print("SAMPLE PREDICTION")
    print("="*50)
    sample = X_test.iloc[0:1]
    actual = y_test.iloc[0]
    predicted = model.predict(sample)[0]
    print(f"\n🌾 For a specific farm in {df.loc[X_test.index[0], 'Division']} (Year: {df.loc[X_test.index[0], 'year']}):")
    print(f"   Actual Yield: {actual:.2f} M.ton/hectares")
    print(f"   Predicted Yield: {predicted:.2f} M.ton/hectares")
    print(f"   Prediction Error: {abs(actual - predicted):.2f} M.ton/hectares")
    
    # Recommendation system
    print("\n" + "="*50)
    print("CROP RECOMMENDATION SYSTEM")
    print("="*50)
    
    # Find best division for high yield
    division_yield = df.groupby('Division')['Crop yield'].mean().sort_values(ascending=False)
    print(f"\n🌟 Best Division for Boro Rice (Average Yield):")
    for i, (div, yield_val) in enumerate(division_yield.head(3).items(), 1):
        print(f"   {i}. {div}: {yield_val:.2f} M.ton/hectares")
    
    # Find best year
    year_yield = df.groupby('year')['Crop yield'].mean().sort_values(ascending=False)
    print(f"\n🌟 Best Years for Boro Rice (Average Yield):")
    for i, (year, yield_val) in enumerate(year_yield.head(3).items(), 1):
        print(f"   {i}. {year}: {yield_val:.2f} M.ton/hectares")
    
    # Simple recommendation based on current conditions
    print(f"\n💡 Quick Recommendation:")
    recent_year = df['year'].max()
    recent_data = df[df['year'] == recent_year]
    best_division = recent_data.loc[recent_data['Crop yield'].idxmax(), 'Division']
    print(f"   For {recent_year}, the highest yield was in {best_division}")
    
    print("\n" + "="*50)
    print("✅ ANALYSIS COMPLETE!")
    print("="*50)
    
except Exception as e:
    print(f"❌ Error: {e}")