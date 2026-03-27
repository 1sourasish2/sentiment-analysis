import streamlit as st
import joblib
import spacy
import re
import os
import pandas as pd

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Sentiment Pro | Behavioral AI",
    page_icon="🧠",
    layout="centered"
)

# --- 2. CUSTOM STYLING (The "Beautiful" Part) ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #6c63ff;
        color: white;
        font-weight: bold;
    }
    .persona-card {
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #e0e0e0;
        background-color: white;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOAD ASSETS (The "Brain") ---
@st.cache_resource
def load_assets():
    # Load the Model & Vectorizer
    model = joblib.load('models/model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')
    
    # Load Spacy with safety check
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        os.system("python -m spacy download en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
        
    # Compatibility Fix for scikit-learn versioning
    if not hasattr(model, 'multi_class'):
        model.multi_class = 'auto'
        
    return model, vectorizer, nlp

model, vectorizer, nlp = load_assets()

# --- 4. THE NEGATION-AWARE CLEANER (Cell 3 Logic) ---
def advanced_clean(text):
    # Protect these words for behavioral context
    PROTECTED_WORDS = {'not', 'no', 'never', 'none', 'but', 'however', 'without'}
    
    # Basic Cleaning
    text = re.sub(r'<.*?>', '', str(text)) # Remove HTML
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove Symbols
    text = text.lower().strip()
    
    # Spacy Lemmatization
    doc = nlp(text)
    tokens = [
        token.lemma_ for token in doc 
        if (not token.is_stop or token.lemma_ in PROTECTED_WORDS) 
        and not token.is_punct
    ]
    return " ".join(tokens)

# --- 5. BEHAVIORAL MAPPING (Cell 7 Logic) ---
def get_persona(sentiment, confidence):
    # These match the dynamic thresholds we calculated in the notebook
    # You can adjust these based on your Cell 13 output!
    HIGH_CONF = 0.78 
    
    if sentiment == 1:
        if confidence >= HIGH_CONF:
            return "Brand Promoter", "🌟", "Green", "Customer is extremely happy! Reward them with loyalty perks."
        else:
            return "Passive Satisfied", "👍", "Blue", "Happy but not enthusiastic. Send a 'Thank You' email."
    else:
        if confidence >= HIGH_CONF:
            return "Urgent Detractor", "🚨", "Red", "CRITICAL: High frustration detected. Needs human intervention."
        else:
            return "Mixed/Disappointed", "😐", "Yellow", "Minor issues. Follow up to resolve small frustrations."

# --- 6. MAIN USER INTERFACE ---
st.title("🧠 Sentiment Pro")
st.subheader("Behavioral Analysis Engine")
st.markdown("---")

user_input = st.text_area(
    "Paste Customer Review Below:", 
    placeholder="e.g., The phone is not good but the camera is okay...",
    height=150
)

if st.button("Analyze User Behavior ✨"):
    if user_input.strip():
        with st.spinner("Decoding language patterns..."):
            # 1. Preprocess
            cleaned_text = advanced_clean(user_input)
            
            # 2. Vectorize
            vectorized_input = vectorizer.transform([cleaned_text])
            
            # 3. Predict
            prediction = model.predict(vectorized_input)[0]
            probability = model.predict_proba(vectorized_input).max()
            
            # 4. Map Persona
            persona, emoji, color, action = get_persona(prediction, probability)
            
            # 5. Display Results
            st.write("### Analysis Results")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Sentiment", "Positive 😊" if prediction == 1 else "Negative 😡")
                st.write(f"**Confidence Score:** {probability:.2%}")
                st.progress(float(probability))
            
            with col2:
                st.markdown(f"""
                <div class="persona-card">
                    <h1 style="margin:0;">{emoji}</h1>
                    <h3 style="color:{color}; margin:0;">{persona}</h3>
                    <p style="font-size:0.9em; color:#666;">{action}</p>
                </div>
                """, unsafe_allow_html=True)
                
            # Bonus: Show what the AI "saw" after cleaning
            with st.expander("View AI Interpretation (Cleaned Text)"):
                st.write(f"*{cleaned_text}*")
                
    else:
        st.warning("Please enter a review to analyze!")

# --- 7. SIDEBAR ---
st.sidebar.title("System Info")
st.sidebar.info(f"""
**Model:** Logistic Regression  
**Feature:** TF-IDF (N-Grams 1,2)  
**Status:** Negation-Aware Active ✅  
""")

st.sidebar.markdown("---")
st.sidebar.write("Developed by **SOURASISH**")