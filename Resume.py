# -----------------------------------------------
# RESUME CLASSIFICATION DASHBOARD (Professional Modern Look)
# -----------------------------------------------

# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import streamlit as st
from io import BytesIO
import spacy
import docx2txt
import pdfplumber
import joblib
import re
import os
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import plotly.express as px

# NLTK Downloads
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('omw-1.4')

# Load spaCy model
import en_core_web_sm
nlp = en_core_web_sm.load()

# Stopwords
stop = set(stopwords.words('english'))

# Load Skills CSV globally
skills_df = pd.read_csv(r"c:\\Users\\HP\\Downloads\\skills.csv")
skills_list_global = list(skills_df.columns.values)

# Streamlit Page Config
st.set_page_config(page_title="Resume Classification Dashboard", layout="wide")

# -----------------------------------------------
# CLEAN & PROFESSIONAL CSS DESIGN
# -----------------------------------------------
# -----------------------------------------------
# CLEAN & PROFESSIONAL CSS DESIGN (WORKING VERSION)
# -----------------------------------------------
st.markdown("""
    <style>
    /* === Main Background === */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #dbeafe, #f0f9ff);
        background-size: cover;
    }

    /* === Sidebar Background === */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #b2f0e9, #d7fdf9);
        color: #003366;
    }

    /* === Titles === */
    h1 {
        color: #004aad;
        text-align: center;
        font-size: 45px;
        font-weight: 700;
        margin-bottom: 0.3em;
    }

    h2, h3 {
        color: #007b83;
        font-weight: 600;
    }

    /* === Data Table === */
    .stTable th {
        background-color: #004aad !important;
        color: white !important;
        text-align: center !important;
        font-size: 16px !important;
    }

    .stTable td {
        background-color: #f1f3f6 !important;
        text-align: center !important;
        font-size: 15px !important;
    }

    /* === File Uploader === */
    [data-testid="stFileUploader"] {
        border: 2px dashed #004aad;
        border-radius: 12px;
        padding: 15px;
        background-color: #f0f7ff;
    }

    /* === Buttons === */
    div.stButton > button {
        background: linear-gradient(to right, #004aad, #007b83);
        color: white;
        border: none;
        padding: 0.6rem 1.3rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 15px;
        transition: 0.3s ease;
    }

    div.stButton > button:hover {
        background: linear-gradient(to right, #007b83, #004aad);
        transform: scale(1.05);
    }

    /* === Selectbox === */
    .stSelectbox {
        background-color: #f1f3f6;
        border-radius: 8px;
        padding: 10px;
    }

    /* === Plotly Chart Container === */
    .plotly {
        border-radius: 10px;
        background: #ffffff;
        box-shadow: 0 0 20px rgba(0,0,0,0.05);
        padding: 10px;
    }

    /* === Section spacing === */
    .css-1d391kg { 
        padding-top: 2rem;
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------------
# HEADER SECTION
# -----------------------------------------------
st.title("Resume Classification Dashboard")
st.subheader("Upload, Analyze, and Classify Resumes by Job Role")

# -----------------------------------------------
# FUNCTIONS
# -----------------------------------------------
def extract_skills(resume_text):
    nlp_text = nlp(resume_text)
    noun_chunks = nlp_text.noun_chunks
    tokens = [token.text for token in nlp_text if not token.is_stop]

    skillset = []
    for token in tokens:
        if token.lower() in skills_list_global:
            skillset.append(token)

    for chunk in noun_chunks:
        token = chunk.text.lower().strip()
        if token in skills_list_global:
            skillset.append(token)

    return [i.capitalize() for i in set([i.lower() for i in skillset])]

def display(doc_file):
    resume = ''
    if doc_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        with open("temp.docx", "wb") as f:
            f.write(doc_file.getbuffer())
        resume = docx2txt.process("temp.docx")
        os.remove("temp.docx")
    else:
        with pdfplumber.open(doc_file) as pdf:
            for page in pdf.pages:
                resume += page.extract_text() or ''
    return resume

def preprocess(sentence):
    sentence = str(sentence).lower()
    sentence = sentence.replace('{html}', "")
    cleanr = re.compile('<.*?>')
    cleantext = re.sub(cleanr, '', sentence)
    rem_url = re.sub(r'http\S+', '', cleantext)
    rem_num = re.sub('[0-9]+', '', rem_url)
    tokenizer = RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(rem_num)
    filtered_words = [w for w in tokens if len(w) > 2 and w not in stop]
    lemmatizer = WordNetLemmatizer()
    lemma_words = [lemmatizer.lemmatize(w) for w in filtered_words]
    return " ".join(lemma_words)

# -----------------------------------------------
# LOAD MODEL AND VECTORIZER
# -----------------------------------------------
model = joblib.load(r"C:\\Users\\HP\\OneDrive\\Desktop\\Resume_Classification_project\\ModelRFC.joblib")
Vectorizer = joblib.load(r"C:\\Users\\HP\\OneDrive\\Desktop\\Resume_Classification_project\\VECTOR.joblib")

# -----------------------------------------------
# FILE UPLOADER
# -----------------------------------------------
st.markdown("### 📂 Upload Resume Files (.docx or .pdf)")
upload_file = st.file_uploader('', type=['docx', 'pdf'], accept_multiple_files=True)

filename = []
predicted = []
skills_list = []

if upload_file:
    with st.spinner("Processing resumes..."):
        for doc_file in upload_file:
            filename.append(doc_file.name)
            text = display(doc_file)
            cleaned_text = preprocess(text)
            prediction = model.predict(Vectorizer.transform([cleaned_text]))[0]
            predicted.append(prediction)
            skills_list.append(extract_skills(text))
    st.success("✅ Resumes processed successfully!")

# -----------------------------------------------
# DISPLAY RESULTS
# -----------------------------------------------
if predicted:
    file_type = pd.DataFrame({
        'Uploaded File': filename,
        'Extracted Skills': skills_list,
        'Predicted Profile': predicted
    })

    st.markdown("### 🧾 Resume Analysis Summary")
    st.dataframe(
        file_type.style.background_gradient(cmap='Blues')
                      .set_properties(**{'color': '#000', 'font-weight': 'bold'})
    )

    select = sorted(file_type['Predicted Profile'].unique())
    st.markdown("### 🎯 Filter by Job Role")
    option = st.selectbox('Select a Role', select)

    if option:
        st.markdown(f"### 📁 Resumes for **{option}**")
        st.dataframe(
            file_type[file_type['Predicted Profile'] == option]
                     .style.background_gradient(cmap='Greens')
                     .set_properties(**{'color': '#000', 'font-weight': 'bold'})
        )

# -----------------------------------------------
# VISUALIZATION
# -----------------------------------------------
if predicted:
    category_counts = pd.Series(predicted).value_counts().reset_index()
    category_counts.columns = ['Category', 'Count']

    fig = px.bar(category_counts,
                 x='Category', y='Count',
                 color='Category',
                 text='Count',
                 color_discrete_sequence=px.colors.sequential.Teal,
                 title="Resume Count by Predicted Role")

    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis_title="Predicted Job Roles",
        yaxis_title="Number of Resumes",
        font=dict(size=14, color='#2c3e50'),
        title_font=dict(size=22, color='#004aad', family="Segoe UI"),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)
