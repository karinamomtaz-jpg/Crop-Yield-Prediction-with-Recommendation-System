import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
import requests
import time
import pickle
import os
from datetime import datetime
import random

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Bangladesh Smart Farming System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS
# ============================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f0f7f4 0%, #e8f5e9 30%, #f1f8e9 60%, #e0f2f1 100%);
    }
    
    .main-container {
        animation: fadeIn 0.5s ease-in-out;
        padding: 10px 0;
    }
    
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    
    .main-title {
        font-size: 36px !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #1a5c32, #388E3C, #2E7D32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center !important;
        margin-bottom: 5px !important;
        letter-spacing: -0.5px;
    }
    
    .sub-title {
        text-align: center !important;
        color: #4a7c59 !important;
        font-size: 16px !important;
        font-weight: 400 !important;
        margin-bottom: 20px !important;
    }
    
    .sub-title .highlight {
        color: #2E7D32;
        font-weight: 600;
    }
    
    .section-title {
        font-size: 22px !important;
        font-weight: 600 !important;
        color: #1a5c32 !important;
        margin: 15px 0 !important;
    }
    
    .custom-divider {
        border: none;
        height: 2px;
        background: linear-gradient(to right, transparent, #4CAF50, #2196F3, transparent);
        margin: 20px 0;
        border-radius: 10px;
        opacity: 0.5;
    }
    
    .result-card-green {
        background: linear-gradient(135deg, #43A047, #1b5e20);
        padding: 25px 20px;
        border-radius: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(76, 175, 80, 0.35);
        transition: all 0.3s ease;
    }
    .result-card-green:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 48px rgba(76, 175, 80, 0.45);
    }
    .result-card-green .value {
        font-size: 36px !important;
        font-weight: 700 !important;
        margin: 5px 0;
    }
    .result-card-green .label {
        font-size: 14px !important;
        opacity: 0.9;
    }
    
    .result-card-blue {
        background: linear-gradient(135deg, #1E88E5, #0D47A1);
        padding: 25px 20px;
        border-radius: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(33, 150, 243, 0.35);
        transition: all 0.3s ease;
    }
    .result-card-blue:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 48px rgba(33, 150, 243, 0.45);
    }
    .result-card-blue .value {
        font-size: 36px !important;
        font-weight: 700 !important;
        margin: 5px 0;
    }
    .result-card-blue .label {
        font-size: 14px !important;
        opacity: 0.9;
    }
    
    .result-card-orange {
        background: linear-gradient(135deg, #FB8C00, #E65100);
        padding: 16px 24px;
        border-radius: 14px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 20px rgba(255, 152, 0, 0.3);
        transition: all 0.3s ease;
    }
    .result-card-orange:hover {
        transform: translateY(-3px);
    }
    
    .result-card-red {
        background: linear-gradient(135deg, #EF5350, #B71C1C);
        padding: 16px 24px;
        border-radius: 14px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 20px rgba(244, 67, 54, 0.3);
        transition: all 0.3s ease;
    }
    .result-card-red:hover {
        transform: translateY(-3px);
    }
    
    .metric-box {
        background: rgba(255,255,255,0.85);
        backdrop-filter: blur(20px);
        padding: 18px 15px;
        border-radius: 14px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.3);
        box-shadow: 0 4px 16px rgba(0,0,0,0.06);
        transition: all 0.3s ease;
    }
    .metric-box:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 26px !important;
        font-weight: 700 !important;
        color: #1a5c32 !important;
    }
    .metric-label {
        font-size: 13px !important;
        color: #555 !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a5c32, #2E7D32, #388E3C) !important;
        padding: 20px 0 !important;
    }
    [data-testid="stSidebar"] .st-emotion-cache-1v0mbdj {
        color: white !important;
    }
    .stSidebar .stRadio > div {
        background: rgba(255,255,255,0.08) !important;
        border-radius: 12px !important;
        padding: 8px !important;
    }
    .stSidebar .stRadio > div label {
        color: white !important;
        font-weight: 500 !important;
        padding: 10px 16px !important;
        border-radius: 8px !important;
        transition: all 0.3s ease;
        cursor: pointer !important;
    }
    .stSidebar .stRadio > div label:hover {
        background: rgba(255,255,255,0.12) !important;
    }
    .stSidebar .stRadio > div label[data-selected="true"] {
        background: rgba(255,255,255,0.15) !important;
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .stButton button {
        background: linear-gradient(135deg, #43A047, #1b5e20) !important;
        color: white !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 28px !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px rgba(76, 175, 80, 0.3) !important;
    }
    .stButton button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 8px 40px rgba(76, 175, 80, 0.45) !important;
    }
    
    .stSlider > div > div > div {
        background: linear-gradient(135deg, #43A047, #66BB6A) !important;
    }
    .stSlider > div > div > div > div {
        background: #1b5e20 !important;
        border-color: #1b5e20 !important;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background: rgba(255,255,255,0.6) !important;
        padding: 6px !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.3) !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 20px !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        color: #333 !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #43A047, #2E7D32) !important;
        color: white !important;
        box-shadow: 0 4px 16px rgba(76, 175, 80, 0.3) !important;
    }
    
    /* ===== CUSTOM CHAT STYLES ===== */
    .chat-container {
        max-width: 900px;
        margin: 0 auto;
        padding: 10px 0;
    }
    
    .chat-header {
        text-align: center;
        padding: 10px 0 15px 0;
        border-bottom: 1px solid rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }
    
    .chat-header .title {
        font-size: 24px;
        font-weight: 700;
        color: #1a5c32;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .chat-header .sub {
        font-size: 14px;
        color: #999;
        font-weight: 400;
        margin-top: 2px;
    }
    
    .chat-header .sub span {
        color: #2E7D32;
        font-weight: 500;
    }
    
    /* Custom message bubbles */
    .custom-chat {
        display: flex;
        flex-direction: column;
        gap: 8px;
        margin-bottom: 10px;
    }
    
    .message-user {
        background: #dcf8c6;
        border: 1px solid #b7e1a0;
        border-radius: 18px 18px 4px 18px;
        padding: 10px 16px;
        max-width: 70%;
        align-self: flex-end;
        color: #1a5c32;
        font-size: 15px;
        line-height: 1.5;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
        animation: slideRight 0.3s ease-out;
        text-align: right;
    }
    
    .message-assistant {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 18px 18px 18px 4px;
        padding: 10px 16px;
        max-width: 70%;
        align-self: flex-start;
        color: #333333;
        font-size: 15px;
        line-height: 1.5;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
        animation: slideLeft 0.3s ease-out;
        text-align: left;
    }
    
    @keyframes slideRight {
        0% { opacity: 0; transform: translateX(20px); }
        100% { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes slideLeft {
        0% { opacity: 0; transform: translateX(-20px); }
        100% { opacity: 1; transform: translateX(0); }
    }
    
    /* Typing indicator */
    .typing-indicator {
        display: flex !important;
        align-items: center !important;
        gap: 6px;
        padding: 8px 0;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        align-self: flex-start !important;
    }
    
    .typing-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #4CAF50;
        display: inline-block;
        animation: typingBounce 1.4s infinite ease-in-out;
    }
    
    .typing-dot:nth-child(1) { animation-delay: 0s; }
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }
    
    @keyframes typingBounce {
        0%, 60%, 100% { transform: translateY(0); opacity: 0.3; }
        30% { transform: translateY(-6px); opacity: 1; }
    }
    
    .typing-text {
        color: #999;
        font-size: 13px;
        font-weight: 400;
        margin-left: 6px;
    }
    
    /* Chat input */
    .stChatInput > div {
        background: #ffffff !important;
        border-radius: 14px !important;
        border: 2px solid #e8e8e8 !important;
        padding: 4px 8px 4px 16px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
    }
    
    .stChatInput > div:focus-within {
        border-color: #4CAF50 !important;
        box-shadow: 0 0 0 3px rgba(76, 175, 80, 0.10) !important;
    }
    
    .stChatInput input {
        padding: 10px 14px !important;
        font-size: 14px !important;
        border: none !important;
        outline: none !important;
        background: transparent !important;
        color: #333 !important;
    }
    
    .stChatInput input::placeholder {
        color: #aaa !important;
        font-weight: 400 !important;
    }
    
    .sidebar-logo {
        text-align: center;
        padding: 10px 0 15px 0;
    }
    .sidebar-logo .icon {
        font-size: 44px;
    }
    .sidebar-logo .title {
        color: white;
        font-size: 20px;
        font-weight: 700;
        margin-top: 2px;
        letter-spacing: 0.5px;
    }
    .sidebar-logo .sub {
        color: rgba(255,255,255,0.4);
        font-size: 13px;
        margin-top: -2px;
    }
    
    .app-footer {
        text-align: center;
        padding: 12px 0 5px 0;
        color: #bbb;
        font-size: 12px;
        border-top: 1px solid rgba(0,0,0,0.04);
        margin-top: 25px;
        letter-spacing: 0.3px;
    }
    
    .app-footer .brand {
        color: #2E7D32;
        font-weight: 600;
    }
    
    .app-footer .divider {
        color: #ddd;
        padding: 0 6px;
    }
    
    .app-footer .heart {
        color: #E53935;
    }
    
    .info-box {
        background: rgba(255,255,255,0.7);
        backdrop-filter: blur(20px);
        padding: 14px 20px;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.3);
        margin: 10px 0;
    }
    
    .chat-warning {
        text-align: center;
        padding: 12px 0 5px 0;
        color: #ccc;
        font-size: 11px;
        border-top: 1px solid rgba(0,0,0,0.04);
        margin-top: 10px;
    }
    
    @media (max-width: 768px) {
        .message-user, .message-assistant {
            max-width: 85% !important;
        }
        .main-title {
            font-size: 28px !important;
        }
        .chat-header .title {
            font-size: 20px !important;
        }
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR 
# ============================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="icon">🌾</div>
        <div class="title">Smart Farming</div>
        <div class="sub">Bangladesh</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<hr style="border-color: rgba(255,255,255,0.08); margin: 10px 0;">', unsafe_allow_html=True)
    
    option = st.radio(
        "",
        ["Predict Yield", "Model Performance", "AI Assistant"],
        index=0,
        key="nav_radio"
    )
    
    st.markdown('<hr style="border-color: rgba(255,255,255,0.08); margin: 10px 0;">', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="color: rgba(255,255,255,0.3); font-size: 11px; padding: 10px; text-align: center; letter-spacing: 0.5px;">
        BANGLADESH<br>
        <span style="font-size: 10px;">Agricultural Intelligence</span>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# GEMINI API SETUP
# ============================================
GEMINI_API_KEY = "AIzaSyCD2Xg36VJI58IIETENfo14FMHgngdWejI"

def ask_gemini(question, retry_count=2):
    if "gemini_cache" not in st.session_state:
        st.session_state.gemini_cache = {}
    
    cache_key = question.lower().strip()
    if cache_key in st.session_state.gemini_cache:
        return st.session_state.gemini_cache[cache_key]
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    
    prompt = f"""You are a professional agricultural assistant for Bangladesh. Provide a clear, helpful, and conversational response to this question: {question}

    Guidelines:
    - Be friendly and professional
    - Give 2-4 clear sentences
    - Include practical advice
    - Be specific to Bangladesh agriculture
    - Keep responses natural and conversational"""
    
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    
    for attempt in range(retry_count):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=15)
            result = response.json()
            
            if 'candidates' in result and len(result['candidates']) > 0:
                answer = result['candidates'][0]['content']['parts'][0]['text'].strip()
                st.session_state.gemini_cache[cache_key] = answer
                return answer
            else:
                error_msg = result.get('error', {}).get('message', 'Unknown error')
                if '429' in error_msg or 'quota' in error_msg.lower():
                    if attempt < retry_count - 1:
                        time.sleep(3)
                        continue
                return get_fallback_answer(question)
        except requests.exceptions.Timeout:
            if attempt < retry_count - 1:
                time.sleep(2)
                continue
            return get_fallback_answer(question)
        except Exception as e:
            if attempt < retry_count - 1:
                time.sleep(2)
                continue
            return get_fallback_answer(question)
    
    return get_fallback_answer(question)

def get_fallback_answer(question):
    q = question.lower().strip()
    
    if any(word in q for word in ['hi', 'hello', 'hey', 'hai', 'good morning', 'good afternoon', 'good evening']):
        return "Hey! 😊 How can I help you today?"
    
    if any(word in q for word in ['how are you', 'how are you doing', 'how do you do']):
        return "I'm doing great, thank you for asking! How are you doing today? What can I help you with?"
    
    if any(word in q for word in ['thanks', 'thank you', 'thank you so much']):
        return "You're welcome! I'm happy to help. Let me know if you have any more questions about farming in Bangladesh."
    
    if any(word in q for word in ['help', 'need help', 'help me', 'can you help']):
        return "I'm here to help! Feel free to ask me about Boro rice cultivation, fertilizer application, pest management, irrigation methods, soil health, or any other agricultural topic for Bangladesh. What would you like to know?"
    
    fallbacks = {
        'boro': "Boro rice is Bangladesh's main winter crop, planted from November to December and harvested in April to May. For optimal yield, maintain water depth of 5-10 cm and use HYV seeds. Apply balanced fertilizer split across growth stages.",
        'water': "Boro rice requires approximately 1200-1500 mm of water throughout its growing season. Using the Alternate Wetting and Drying (AWD) method can save up to 30% water while maintaining yield.",
        'fertilizer': "For Boro rice, apply 80-100 kg Urea, 40-50 kg TSP, and 30-40 kg MOP per hectare. Split applications work best: apply at planting, tillering, and panicle initiation stages.",
        'pest': "Common rice pests in Bangladesh include stem borer, leaf folder, and rice hispa. Integrated Pest Management (IPM) strategies include using neem extract, maintaining field hygiene, and applying recommended pesticides only when thresholds are exceeded.",
        'irrigation': "The Alternate Wetting and Drying (AWD) method is recommended for Boro rice irrigation. This method saves water while maintaining yields. Irrigate when water level drops 5 cm below the soil surface.",
        'soil': "Bangladesh soils range from alluvial in floodplains to acidic in hilly regions. Most crops prefer a pH between 6.0 and 7.0. Regular addition of organic matter and balanced fertilizers maintains soil health.",
        'weather': "Bangladesh has three main seasons: Summer (March-June), Monsoon (July-October), and Winter (November-February). Boro rice is cultivated in winter, Aman rice during monsoon, and Aus rice in summer.",
        'yield': "To increase crop yield, use quality seeds, apply balanced fertilizers, ensure proper irrigation, and implement pest management strategies. Crop rotation and using recommended varieties also significantly improve productivity.",
        'amra': "Mango season in Bangladesh is April to June. Popular varieties include Himsagar, Langra, and Fazli. Ensure adequate water during flowering and fruit development stages for better yield.",
        'jute': "Jute cultivation requires warm and humid conditions. Plant in March-April and harvest in July-August. Alluvial soil is most suitable, and crop rotation helps maintain soil health.",
        'wheat': "Wheat is cultivated in Bangladesh during winter (November-March). Plant in well-drained soil and ensure adequate moisture. Wheat requires less water than rice and is suitable for crop rotation.",
        'best crop': "Bangladesh has many crops! Boro rice is the most important winter crop. Other major crops include Aman rice, Aus rice, jute, wheat, and various vegetables. The best crop depends on season, soil type, and water availability.",
        'crop': "Bangladesh's main crops include Boro rice (winter), Aman rice (monsoon), Aus rice (summer), jute, wheat, and vegetables. Each crop has specific growing seasons and requirements.",
    }
    
    for key, answer in fallbacks.items():
        if key in q:
            return answer
    
    return "I'd be happy to help with that! Could you please provide more specific details about what you'd like to know? I can assist with Boro rice cultivation, fertilizer application, pest management, irrigation methods, soil health, or any other agricultural topic for Bangladesh."

# ============================================
# LOAD MODELS & DATA
# ============================================
@st.cache_resource
def load_data_and_models():
    try:
        df_yield = pd.read_csv('Bangladesh Agroclimatic Crop Yield (2000-2024).csv')
    except FileNotFoundError:
        st.error("Dataset file not found. Please check 'Bangladesh Agroclimatic Crop Yield (2000-2024).csv'")
        st.stop()
    
    try:
        df_rec = pd.read_csv('SPAS-Dataset-BD.csv')
    except FileNotFoundError:
        df_rec = None
    
    features = [
        'Max temp', 'Precipitation Corrected Sum', 'Humidity',
        'Root Zone Soil Wetness', 'Earth Skin Temp', 'Max Wind Speed'
    ]
    
    missing_features = [f for f in features if f not in df_yield.columns]
    if missing_features:
        st.error(f"Missing columns: {missing_features}")
        st.stop()
    
    X = df_yield[features]
    y = df_yield['Crop yield']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    yield_model = RandomForestRegressor(n_estimators=100, random_state=42)
    yield_model.fit(X_train, y_train)
    
    y_pred = yield_model.predict(X_test)
    yield_r2 = r2_score(y_test, y_pred)
    yield_mae = mean_absolute_error(y_test, y_pred)
    
    rec_model = None
    le = None
    rec_accuracy = 0
    
    if df_rec is not None:
        try:
            crop_col = None
            for col in ['Crop Name', 'Crop', 'crop', 'Crop_Type', 'Crops']:
                if col in df_rec.columns:
                    crop_col = col
                    break
            
            temp_col = None
            humidity_col = None
            for col in df_rec.columns:
                if 'temp' in col.lower() or 'temperature' in col.lower():
                    temp_col = col
                if 'hum' in col.lower() or 'humidity' in col.lower():
                    humidity_col = col
            
            if crop_col and temp_col and humidity_col:
                rec_features = [temp_col, humidity_col]
                X_rec = df_rec[rec_features].dropna()
                y_rec = df_rec.loc[X_rec.index, crop_col]
                
                le = LabelEncoder()
                y_rec_encoded = le.fit_transform(y_rec)
                
                rec_model = RandomForestClassifier(n_estimators=100, random_state=42)
                rec_model.fit(X_rec, y_rec_encoded)
                
                X_train_rec, X_test_rec, y_train_rec, y_test_rec = train_test_split(
                    X_rec, y_rec_encoded, test_size=0.2, random_state=42
                )
                rec_model_temp = RandomForestClassifier(n_estimators=100, random_state=42)
                rec_model_temp.fit(X_train_rec, y_train_rec)
                y_pred_rec = rec_model_temp.predict(X_test_rec)
                rec_accuracy = accuracy_score(y_test_rec, y_pred_rec)
        except Exception as e:
            pass
    
    return yield_model, rec_model, le, df_yield, df_rec, X_train, X_test, y_train, y_test, yield_r2, yield_mae, rec_accuracy, features

yield_model, rec_model, le, df_yield, df_rec, X_train, X_test, y_train, y_test, yield_r2, yield_mae, rec_accuracy, features = load_data_and_models()

# ============================================
# FEATURE 1: PREDICT YIELD
# ============================================
if option == "Predict Yield":
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    st.markdown('<p class="main-title">Bangladesh Smart Farming</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Intelligent <span class="highlight">Crop Yield Prediction</span> and <span class="highlight">Recommendation</span> System</p>', unsafe_allow_html=True)
    
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    
    st.markdown('<p class="section-title">Boro Rice Yield Prediction</p>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Enter field conditions to predict Boro Rice yield</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Maximum Temperature**")
        max_temp = st.slider("", 25.0, 45.0, 35.0, 0.5, key="max_temp", label_visibility="collapsed")
        st.caption("°C")
    
    with col2:
        st.markdown("**Rainfall**")
        rainfall = st.slider("", 50.0, 500.0, 200.0, 5.0, key="rainfall", label_visibility="collapsed")
        st.caption("mm")
    
    with col3:
        st.markdown("**Humidity**")
        humidity = st.slider("", 40.0, 90.0, 70.0, 1.0, key="humidity", label_visibility="collapsed")
        st.caption("%")
    
    st.markdown('<hr class="custom-divider" style="margin: 10px 0;">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Root Zone Soil Wetness**")
        soil_wetness = st.slider("", 0.1, 1.0, 0.5, 0.05, key="soil_wetness", label_visibility="collapsed")
    
    with col2:
        st.markdown("**Earth Skin Temperature**")
        earth_temp = st.slider("", 20.0, 40.0, 28.0, 0.5, key="earth_temp", label_visibility="collapsed")
        st.caption("°C")
    
    with col3:
        st.markdown("**Maximum Wind Speed**")
        wind_speed = st.slider("", 0.5, 10.0, 3.0, 0.5, key="wind_speed", label_visibility="collapsed")
        st.caption("m/s")
    
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    
    if st.button("Predict & Recommend Crop", use_container_width=True, type="primary"):
        input_data = pd.DataFrame([[
            max_temp, rainfall, humidity, soil_wetness, earth_temp, wind_speed
        ]], columns=features)
        
        predicted = yield_model.predict(input_data)[0]
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="result-card-green">
                <div class="label">Predicted Boro Rice Yield</div>
                <div class="value">{predicted:.2f}</div>
                <div class="label">Metric tons per hectare</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            if rec_model is not None and le is not None:
                try:
                    rec_input = pd.DataFrame([[max_temp, humidity]], columns=['Avg Temp', 'Avg Humidity'])
                    pred_crop = rec_model.predict(rec_input)[0]
                    crop_name = le.inverse_transform([pred_crop])[0]
                    
                    st.markdown(f"""
                    <div class="result-card-blue">
                        <div class="label">Recommended Crop</div>
                        <div class="value" style="font-size:28px;">{crop_name}</div>
                        <div class="label">Best suited for conditions</div>
                    </div>
                    """, unsafe_allow_html=True)
                except:
                    st.markdown("""
                    <div class="result-card-blue">
                        <div class="label">Recommended Crop</div>
                        <div class="value" style="font-size:28px;">Boro Rice</div>
                        <div class="label">Best suited for conditions</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                if max_temp > 30 and rainfall > 150:
                    crop = "Boro Rice"
                elif max_temp > 28:
                    crop = "Aman Rice"
                else:
                    crop = "Wheat"
                
                st.markdown(f"""
                <div class="result-card-blue">
                    <div class="label">Recommended Crop</div>
                    <div class="value" style="font-size:28px;">{crop}</div>
                    <div class="label">Best suited for conditions</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        if predicted > 3.5:
            st.markdown("""
            <div class="result-card-green" style="padding:14px 24px;">
                <p style="margin:0; font-size:17px; font-weight:600;">High Yield Expected - Excellent Conditions</p>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:13px;">Maintain water level and apply fertilizer on schedule</p>
            </div>
            """, unsafe_allow_html=True)
        elif predicted > 2.5:
            st.markdown("""
            <div class="result-card-orange" style="padding:14px 24px;">
                <p style="margin:0; font-size:17px; font-weight:600;">Moderate Yield Expected - Good Conditions</p>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:13px;">Apply fertilizer at correct growth stages for better results</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-card-red" style="padding:14px 24px;">
                <p style="margin:0; font-size:17px; font-weight:600;">Low Yield Expected - Conditions Need Improvement</p>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:13px;">Ensure proper irrigation and use quality seeds</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================
# FEATURE 2: MODEL PERFORMANCE
# ============================================
elif option == "Model Performance":
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    st.markdown('<p class="main-title">Model Performance Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Performance metrics for <span class="highlight">Machine Learning</span> models</p>', unsafe_allow_html=True)
    
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Crop Yield Model", "Crop Recommendation Model"])
    
    with tab1:
        st.markdown('<p class="section-title">Crop Yield Prediction Model</p>', unsafe_allow_html=True)
        
        y_pred = yield_model.predict(X_test)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{yield_r2:.3f}</div>
                <div class="metric-label">R² Score</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{yield_mae:.3f}</div>
                <div class="metric-label">Mean Absolute Error</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{len(features)}</div>
                <div class="metric-label">Features Used</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{len(X_train)}</div>
                <div class="metric-label">Training Samples</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        st.subheader("Actual vs Predicted Yield")
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        ax1.scatter(y_test, y_pred, alpha=0.6, color='#1a8a3f', edgecolors='white', linewidth=0.5)
        ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
        ax1.set_xlabel('Actual Yield (M.ton/ha)')
        ax1.set_ylabel('Predicted Yield (M.ton/ha)')
        ax1.set_title('Actual vs Predicted Crop Yield', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)
        
        st.subheader("Feature Importance")
        importance = pd.DataFrame({
            'Feature': features,
            'Importance': yield_model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.barh(importance['Feature'], importance['Importance'], color='#4CAF50')
        ax2.set_xlabel('Importance Score')
        ax2.set_title('Feature Importance for Crop Yield Prediction', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        st.pyplot(fig2)
    
    with tab2:
        st.markdown('<p class="section-title">Crop Recommendation Model</p>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{rec_accuracy*100:.1f}%</div>
                <div class="metric-label">Accuracy</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            crop_count = len(le.classes_) if le is not None else 0
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{crop_count}</div>
                <div class="metric-label">Total Crops</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{len(X_train)}</div>
                <div class="metric-label">Training Samples</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{len(X_test)}</div>
                <div class="metric-label">Test Samples</div>
            </div>
            """, unsafe_allow_html=True)
        
        if df_rec is not None:
            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
            
            st.subheader("Crop Distribution")
            crop_col = None
            for col in ['Crop Name', 'Crop', 'crop', 'Crop_Type', 'Crops']:
                if col in df_rec.columns:
                    crop_col = col
                    break
            
            if crop_col:
                crop_counts = df_rec[crop_col].value_counts().head(10)
                fig3, ax3 = plt.subplots(figsize=(10, 5))
                colors = plt.cm.Set3(np.linspace(0, 1, len(crop_counts)))
                ax3.barh(crop_counts.index, crop_counts.values, color=colors)
                ax3.set_xlabel('Number of Records')
                ax3.set_title('Top 10 Crops in Dataset', fontsize=14, fontweight='bold')
                for i, (crop, count) in enumerate(crop_counts.items()):
                    ax3.text(count + 5, i, str(count), va='center', fontsize=10)
                st.pyplot(fig3)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================
# FEATURE 3: AI ASSISTANT 
# ============================================
elif option == "AI Assistant":
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    # Chat Header
    st.markdown("""
    <div class="chat-header">
        <div class="title">AI Farming Assistant</div>
        <div class="sub">Powered by <span>Gemini</span> · Agricultural Intelligence</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize chat messages
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hey! 😊 How can I help you today?"}
        ]
    
    # Display chat messages 
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="custom-chat">
                    <div class="message-user">{message["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="custom-chat">
                    <div class="message-assistant">{message["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input - using Streamlit's built-in chat input
    if prompt := st.chat_input("Ask your farming question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Show user message immediately
        with st.container():
            st.markdown(f"""
            <div class="custom-chat">
                <div class="message-user">{prompt}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show typing indicator
        typing_placeholder = st.empty()
        with typing_placeholder:
            st.markdown("""
            <div class="typing-indicator">
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-text">Thinking...</span>
            </div>
            """, unsafe_allow_html=True)
        
        # Get response
        response = ask_gemini(prompt)
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Clear typing indicator and show response
        typing_placeholder.empty()
        st.markdown(f"""
        <div class="custom-chat">
            <div class="message-assistant">{response}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.rerun()
    
    # AI warning
    st.markdown("""
    <div class="chat-warning">
        AI can make mistakes. Verify important information.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================
# APP FOOTER - ONLY FOR OTHER PAGES
# ============================================
if option != "AI Assistant":
    st.markdown("""
    <div class="app-footer">
        <span class="brand">Bangladesh Smart Farming System</span>
        <span class="divider">·</span>
        Powered by AI
        <span class="divider">·</span>
        Made with <span class="heart">♥</span> for Bangladeshi Farmers
    </div>
    """, unsafe_allow_html=True)