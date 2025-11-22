import re
import os
import time
import pandas as pd
import streamlit as st
import google.generativeai as genai

def load_and_clean_chat(file_path):
    """Load a WhatsApp chat export (.txt) and strip metadata, returning a list of messages."""
    messages = []
    pattern = re.compile(r'^\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}\s[APMapm]{2}\s-\s[^:]+:\s')
    with open(file_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cleaned = pattern.sub('', line)
            messages.append(cleaned)
    return messages

def classify_message(message, api_key, keywords=""):
    """Classify a WhatsApp message using Gemini and return structured info.
    Returns a dict with keys:
        - relevancia: "relevant" or "irrelevant"
        - categoria: short category label (or "N/A")
        - resumen: one-sentence summary of the message
    The optional *keywords* string (comma-separated) is included in the prompt to guide relevance.
    """
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        prompt = (
            "You are an AI assistant that classifies WhatsApp messages. "
            "Given the following message, determine if it is relevant to the provided keywords, assign a concise category, and provide a one-sentence summary. "
            "Return the result as a JSON object with keys 'relevancia', 'categoria', and 'resumen'.\n"
            f"Keywords: {keywords}\n"
            f"Message: {message}"
        )
        response = model.generate_content(prompt, generation_config={'temperature': 0.0})
        import json, re as _re
        json_match = _re.search(r'\{.*?\}', response.text, _re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            relevancia = str(result.get('relevancia', '')).lower()
            categoria = result.get('categoria', '') or 'N/A'
            resumen = result.get('resumen', '') or ''
            if relevancia not in ('relevant', 'irrelevant'):
                relevancia = 'irrelevant'
            return {'relevancia': relevancia, 'categoria': categoria, 'resumen': resumen}
        return {'relevancia': 'irrelevant', 'categoria': 'N/A', 'resumen': ''}
    except Exception as e:
        st.error(f"Classification error: {e}")
        return {'relevancia': 'irrelevant', 'categoria': 'N/A', 'resumen': ''}

def process_chat(file):
    """Load, clean, classify each message and return a pandas DataFrame with results."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Gemini API key not found. Set GEMINI_API_KEY env var or provide it in the UI.")
        return pd.DataFrame()
    temp_path = f"temp_{int(time.time())}.txt"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())
    messages = load_and_clean_chat(temp_path)
    os.remove(temp_path)
    keywords = st.session_state.get("keywords_input", "")
    results = []
    progress = st.progress(0)
    for i, msg in enumerate(messages):
        info = classify_message(msg, api_key, keywords)
        results.append({
            "Message": msg,
            "Relevancia": info["relevancia"],
            "Categoria": info["categoria"],
            "Resumen": info["resumen"]
        })
        progress.progress((i + 1) / len(messages))
    return pd.DataFrame(results)

def main():
    st.title("WhatsApp Chat Classifier (Gemini)")
        # Check for API key in environment; if not present, ask user
    if not os.getenv("GEMINI_API_KEY"):
        api_key_input = st.text_input("Gemini API Key", type="password")
        if api_key_input:
            os.environ["GEMINI_API_KEY"] = api_key_input
    else:
        st.info("Using GEMINI_API_KEY from environment")
    keywords_input = st.text_input("Palabras Clave de Interes (separadas por comas)", value="")
    st.session_state["keywords_input"] = keywords_input
    uploaded_file = st.file_uploader("Upload WhatsApp .txt export", type=["txt"])
    if uploaded_file is not None:
        with st.spinner("Processing..."):
            df = process_chat(uploaded_file)
        if not df.empty:
            st.subheader("Classification Results")
            st.dataframe(df)

if __name__ == "__main__":
    main()
