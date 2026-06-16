import streamlit as st
import pathlib
import platform
import os
import requests
from fastai.vision.all import *

# 1. תיקון נתיבים (חובה!)
plt = platform.system()
if plt == 'Linux':
    pathlib.WindowsPath = pathlib.PosixPath

# הלינק הישיר לקובץ שלך בהאגינג פייס
MODEL_URL = "https://huggingface.co/itamar123454/galaxy1234/resolve/main/fastai_classification_model_galaxies_dan_v4.7.pkl"
MODEL_FILE = "model.pkl"

# 2. פונקציית טעינה שבודקת אם הקובץ ירד במלואו
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        with st.spinner("מוריד את המודל מהענן... (זה לוקח רגע)"):
            response = requests.get(MODEL_URL, stream=True)
            with open(MODEL_FILE, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
    
    # טעינה עם טיפול בשגיאות
    try:
        return load_learner(MODEL_FILE)
    except Exception as e:
        st.error(f"שגיאת טעינה: {e}")
        # אם יש שגיאה, נמחק את הקובץ התקול כדי שבפעם הבאה יוריד שוב
        if os.path.exists(MODEL_FILE):
            os.remove(MODEL_FILE)
        st.stop()

st.title("Galaxy Morphological Classifier")
learn = load_model()

# ... (שאר הקוד להעלאת תמונה)