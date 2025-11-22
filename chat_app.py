import re
import os
import time
import json
import pandas as pd
import streamlit as st
import google.generativeai as genai

def load_chat_lines(file_path):
    """Load a WhatsApp chat export (.txt) and return raw lines.
    Handles utf-8-sig to remove BOM.
    """
    with open(file_path, encoding='utf-8-sig', errors='replace') as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines

def classify_raw_chunk(raw_lines, api_key, keywords=""):
    """Send raw chat lines to Gemini for parsing and classification.
    Returns a list of dicts with keys: 'message', 'relevancia', 'categoria', 'resumen'.
    """
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        raw_text = "\n".join(raw_lines)
        
        prompt = (
            "You are an AI assistant that processes WhatsApp chat logs. "
            "I will provide a block of raw text from a chat export. "
            "Your task is to:\n"
            "1. Analyze and split the text into valid individual messages, ignoring attachments, metadata, and format glitches.\n"
            "2. For each valid message, determine if it is relevant to the provided keywords, "
            "assign a concise category (e.g., 'Logística', 'Queja', 'Social', 'Solicitud', 'Información'), and provide a very concise summary (max 8 words).\n\n"
            f"Keywords: {keywords}\n\n"
            "Raw Text:\n"
            f"{raw_text}\n\n"
            "Return the result as a STRICT JSON list of objects. Do not include any markdown formatting, backticks, or extra text. "
            "Each object must have keys: 'message' (the cleaned message text), 'relevancia' (relevant/irrelevant), 'categoria', and 'resumen'."
        )
        
        # Request JSON response type if supported
        try:
            response = model.generate_content(prompt, generation_config={'temperature': 0.0, 'response_mime_type': 'application/json'})
        except:
            response = model.generate_content(prompt, generation_config={'temperature': 0.0})
        
        text_response = response.text.strip()
        if text_response.startswith("```json"):
            text_response = text_response[7:]
        if text_response.startswith("```"):
            text_response = text_response[3:]
        if text_response.endswith("```"):
            text_response = text_response[:-3]
            
        try:
            results = json.loads(text_response)
        except json.JSONDecodeError:
            # Try to find list brackets
            start = text_response.find('[')
            end = text_response.rfind(']')
            if start != -1 and end != -1:
                try:
                    results = json.loads(text_response[start:end+1])
                except:
                    return []
            else:
                return []
        
        sanitized_results = []
        for item in results:
            relevancia = str(item.get('relevancia', '')).lower()
            if relevancia not in ('relevant', 'irrelevant'):
                relevancia = 'irrelevant'
            sanitized_results.append({
                'Message': item.get('message', ''),
                'Relevancia': relevancia,
                'Categoria': item.get('categoria', 'N/A'),
                'Resumen': item.get('resumen', '')
            })
            
        return sanitized_results

    except Exception as e:
        st.error(f"Batch classification error: {e}")
        return []

def process_chat(file):
    """Load raw lines, classify in chunks using AI, and return a pandas DataFrame."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Gemini API key not found. Set GEMINI_API_KEY env var or provide it in the UI.")
        return pd.DataFrame()
        
    temp_path = f"temp_{int(time.time())}.txt"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())
    
    raw_lines = load_chat_lines(temp_path)
    os.remove(temp_path)
    
    if not raw_lines:
        st.warning("File is empty or could not be read.")
        return pd.DataFrame()

    keywords = st.session_state.get("keywords_input", "")
    
    # Chunking logic - Send raw lines in batches
    CHUNK_SIZE = 30 # Lines per chunk
    chunks = [raw_lines[i:i + CHUNK_SIZE] for i in range(0, len(raw_lines), CHUNK_SIZE)]
    
    all_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, chunk in enumerate(chunks):
        status_text.text(f"Processing batch {i+1}/{len(chunks)}...")
        batch_results = classify_raw_chunk(chunk, api_key, keywords)
        all_results.extend(batch_results)
        progress_bar.progress((i + 1) / len(chunks))
        time.sleep(0.5)
        
    status_text.empty()
    
    df = pd.DataFrame(all_results)
    
    if not df.empty and keywords:
        keyword_list = [k.strip().lower() for k in keywords.split(',') if k.strip()]
        if keyword_list:
            mask = df.apply(lambda row: any(k in str(row.get('Message', '')).lower() or 
                                          k in str(row.get('Categoria', '')).lower() or 
                                          k in str(row.get('Resumen', '')).lower() 
                                          for k in keyword_list), axis=1)
            df = df[mask]
            
    return df

def main():
    st.title("WhatsApp Chat Classifier (Gemini Batch)")
    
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
        df = process_chat(uploaded_file)
        if not df.empty:
            st.subheader("Classification Results")
            st.dataframe(df)

if __name__ == "__main__":
    main()
