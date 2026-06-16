import pickle
import streamlit as st
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from pypdf import PdfReader

# Set Streamlit Page Configuration with premium styling
st.set_page_config(
    page_title="AI Resume Screener & Analyzer",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS for styling, dark/glassmorphism details, and spacing
st.markdown("""
<style>
    /* Main container styling */
    .reportview-container {
        background: #0f172a;
    }
    
    /* Modern gradient header */
    .main-title {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 2.5rem;
        font-weight: 400;
    }
    
    /* Cards for metrics and results */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        margin-bottom: 1.5rem;
    }
    
    .category-highlight {
        color: #f43f5e;
        font-size: 2.2rem;
        font-weight: 700;
        text-align: center;
        margin: 1rem 0;
        text-shadow: 0 0 15px rgba(244, 63, 94, 0.2);
    }
    
    /* Progress bar override */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #3b82f6, #8b5cf6);
    }
</style>
""", unsafe_allow_html=True)

# Resolve paths relative to this script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model, vectorizer, and label binarizer/encoder
@st.cache_resource
def load_models():
    model_path = os.path.join(BASE_DIR, "resume_model.pkl")
    tfidf_path = os.path.join(BASE_DIR, "tfidf.pkl")
    lb_path = os.path.join(BASE_DIR, "lb.pkl")
    
    loaded_model = pickle.load(open(model_path, "rb"))
    loaded_tfidf = pickle.load(open(tfidf_path, "rb"))
    loaded_lb = pickle.load(open(lb_path, "rb"))
    
    return loaded_model, loaded_tfidf, loaded_lb

try:
    model, tfidf, lb = load_models()
except Exception as e:
    st.error(f"Error loading model assets: {e}. Please run the training script first.")
    st.stop()

# Ensure stopwords are available
try:
    stop_words = stopwords.words('english')
except Exception:
    nltk.download('stopwords')
    stop_words = stopwords.words('english')

def preprocess_text(text):
    text = text.lower()
    text = text.replace("javascript", " js ")
    text = text.replace("java script", " js ")
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'[^\x00-\x7f]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    result = [word for word in words if word not in stop_words]
    return " ".join(result)

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    extracted_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            extracted_text += text + "\n"
    return extracted_text

# --- Sidebar Content ---
with st.sidebar:
    st.image("https://img.icons8.com/gradient/100/resume.png", width=70)
    st.markdown("### **AI Resume Screener**")
    st.markdown("Analyzing resumes using Advanced Machine Learning models.")
    st.markdown("---")
    st.markdown("💡 **Supported Fields:**")
    st.caption("Works best with IT, Data Science, HR, Sales, Advocate, Marketing, Health, Engineering, and more.")
    st.markdown("---")
    st.markdown("Created with 💖 using Streamlit & Scikit-Learn")

# --- Main Page Layout ---
st.markdown("<h1 class='main-title'>AI Resume Screener & Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Instantly parse, analyze, and categorize resumes into industry divisions.</p>", unsafe_allow_html=True)

# Layout columns for interaction
col_upload, col_preview = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📤 Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload a PDF or TXT resume to run prediction", 
        type=["pdf", "txt"],
        help="Make sure the document contains plain text details of your skills and experiences."
    )
    
    st.markdown("### ✍️ Or Paste Resume Text")
    pasted_text = st.text_area("Paste the resume text content directly here:", height=200, placeholder="Paste text...")
    
    # Analyze trigger button
    btn_predict = st.button("🚀 Analyze Profile", use_container_width=True)

with col_preview:
    st.markdown("### 🔍 Model Inference & Breakdown")
    
    # Determine the source of text
    resume_text = ""
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".pdf"):
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
            except Exception as e:
                st.error(f"Error parsing PDF file: {e}")
        else:
            resume_text = uploaded_file.read().decode("utf-8")
    elif pasted_text:
        resume_text = pasted_text

    if btn_predict:
        if not resume_text.strip():
            st.warning("⚠️ Please upload a resume or paste text first.")
        else:
            with st.spinner("Processing text and running predictions..."):
                # Run preprocess and predict
                clean_txt = preprocess_text(resume_text)
                vectorized = tfidf.transform([clean_txt])
                pred = model.predict(vectorized)
                pred_label = lb.inverse_transform(pred)[0]
                
                # Get prediction probabilities if supported by the model
                prob_scores = None
                if hasattr(model, "predict_proba"):
                    prob_scores = model.predict_proba(vectorized)[0]
                
            # Display stunning custom styled prediction card
            st.markdown(f"""
            <div class="metric-card">
                <h4 style="margin:0; text-align:center; color:#94a3b8; text-transform:uppercase; font-size:0.85rem; letter-spacing: 1.5px;">Best Matched Category</h4>
                <div class="category-highlight">{pred_label}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence or Extra details
            if prob_scores is not None and hasattr(lb, "classes_"):
                st.markdown("#### Confidence Breakdown")
                class_probs = list(zip(lb.classes_, prob_scores))
                # Sort by probability descending, take top 3
                class_probs = sorted(class_probs, key=lambda x: x[1], reverse=True)[:3]
                
                for label, prob in class_probs:
                    st.write(f"**{label}** ({prob*100:.1f}%)")
                    st.progress(float(prob))
            
            # Show processed sample details
            with st.expander("Show Preprocessed Resume String (Cleaned)"):
                st.write(clean_txt[:1000] + "..." if len(clean_txt) > 1000 else clean_txt)
    else:
        st.info("👈 Upload a resume or paste text in the left panel and click 'Analyze Profile' to see results.")
