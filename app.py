import streamlit as st
import pdfplumber
import docx
import re
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson.natural_language_understanding_v1 import Features, EntitiesOptions, CategoriesOptions

# -------------------------------
# IBM WATSON SETUP
# -------------------------------
WATSON_API_KEY = "YOUR_WATSON_KEY"
WATSON_URL = "YOUR_WATSON_URL"

authenticator = IAMAuthenticator(WATSON_API_KEY)
nlu = NaturalLanguageUnderstandingV1(
    version="2022-04-07",
    authenticator=authenticator
)
nlu.set_service_url(WATSON_URL)

# -------------------------------
# GRANITE MODEL LOADING
# -------------------------------
tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-h-1b")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-1b")

def granite_generate(prompt):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=200)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])


# -------------------------------
# TEXT EXTRACTION HELPERS
# -------------------------------
def extract_text_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_docx(uploaded_file):
    doc = docx.Document(uploaded_file)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_clauses(text):
    clauses = re.split(r"\n\d+\.\s+|\n\d+\)", text)
    return [c.strip() for c in clauses if len(c.strip()) > 30]


# -------------------------------
# STREAMLIT UI
# -------------------------------
st.title("📄 ClauseWise: Legal Document Analyzer")
st.write("AI-Powered Legal Analyzer using IBM Watson & Granite")

uploaded = st.file_uploader("Upload PDF, DOCX, or TXT File", type=["pdf", "docx", "txt"])

if uploaded:
    st.success("File uploaded successfully!")

    # Text Extraction
    if uploaded.type == "application/pdf":
        text = extract_text_pdf(uploaded)
    elif uploaded.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        text = extract_text_docx(uploaded)
    else:
        text = uploaded.read().decode("utf-8")

    st.subheader("📜 Extracted Text")
    st.text_area("Document Text", text, height=200)

    # Clause Extraction
    st.subheader("🔍 Detected Clauses")
    clauses = extract_clauses(text)
    for i, c in enumerate(clauses):
        st.write(f"### Clause {i+1}")
        st.write(c)

        if st.button(f"Simplify Clause {i+1}"):
            simplified = granite_generate(f"Simplify this legal clause: {c}")
            st.write("#### Simplified")
            st.write(simplified)

        if st.button(f"Summarize Clause {i+1}"):
            summary = granite_generate(f"Summarize this legal clause: {c}")
            st.write("#### Summary")
            st.write(summary)

    # Watson NER + classification
    st.subheader("🧠 Watson NLU Analysis")
    watson_output = nlu.analyze(
        text=text,
        features=Features(
            entities=EntitiesOptions(emotion=False, sentiment=False, limit=20),
            categories=CategoriesOptions(limit=3)
        )
    ).get_result()

    st.write("### Named Entities")
    st.json(watson_output.get("entities", []))

    st.write("### Document Categories")
    st.json(watson_output.get("categories", []))
