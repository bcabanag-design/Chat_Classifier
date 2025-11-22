import re
import os
import time
import json
import pandas as pd
import streamlit as st
import google.generativeai as genai

def load_and_clean_chat(file_path):
    """Load a WhatsApp chat export (.txt) and parse it robustly.
    Handles multiple timestamp formats, multi-line messages, and system messages.
    Returns a list of message strings (content only).
    """
    messages = []
    # Regex patterns for common WhatsApp formats:
    # 1. "dd/mm/yy, hh:mm - Sender: Message" (Android/standard)
    # 2. "[dd/mm/yy, hh:mm:ss] Sender: Message" (iOS)
    # 3. "dd/mm/yyyy, hh:mm a.m./p.m. - Sender: Message"
    # 4. "dd/mm/yyyy, hh:mm AM/PM - Sender: Message" (Sample Chat format)
    patterns = [
        re.compile(r'^(\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}\s?[APMapm]*) - ([^:]+): (.+)$'),
        re.compile(r'^\[(\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}:\d{2})\] ([^:]+): (.+)$'),
        re.compile(r'^(\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}\s?[a-zA-Z.]*) - ([^:]+): (.+)$'),
        re.compile(r'^(\d{1,2}/\d{1,2}/\d{4}, \d{1,2}:\d{2}\s?[APMapm]{2}) - ([^:]+): (.+)$')
    ]
    
    current_message = None
    
    # Use utf-8-sig to handle BOM if present
    with open(file_path, encoding='utf-8-sig') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        match = None
        for pattern in patterns:
            m = pattern.match(line)
            if m:
                match = m
                break
        
        if match:
            # Found a new message start
            if current_message:
                messages.append(current_message)
            
            # Extract message content (always the last group in our patterns)
            current_message = match.group(match.lastindex)
        else:
            # Heuristic Fallback: If line looks like a message but regex failed
            # Check for " - " and ": " structure
            if " - " in line and ": " in line:
                parts = line.split(" - ", 1)
                if len(parts) == 2:
                    subparts = parts[1].split(": ", 1)
                    if len(subparts) == 2:
                        # Likely a message
                        if current_message:
                            messages.append(current_message)
                        current_message = subparts[1]
                        continue

            # Continuation of previous message
            if current_message:
                current_message += " " + line
                
    if current_message:
        messages.append(current_message)
        
    return messages

def classify_batch(messages, api_key, keywords=""):
    """Classify a list of WhatsApp messages using Gemini in a single batch call.
    Returns a list of dicts with keys: 'relevancia', 'categoria', 'resumen'.
    """
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        numbered_messages = "\n".join([f"{i+1}. {msg}" for i, msg in enumerate(messages)])
        
        prompt = (
            "You are an AI assistant that classifies WhatsApp messages. "
            "I will provide a list of messages. For each message, determine if it is relevant to the provided keywords, "
            "assign a concise category (e.g., 'Logística', 'Queja', 'Social', 'Solicitud', 'Información'), and provide a very concise summary (max 8 words).\n"
            f"Keywords: {keywords}\n\n"
            "Messages:\n"
            f"{numbered_messages}\n\n"
            "Return the result as a STRICT JSON list of objects. Do not include any markdown formatting, backticks, or extra text. "
            "Each object must have keys: 'relevancia' (relevant/irrelevant), 'categoria', and 'resumen'."
        )
        
        # Request JSON response type if supported, otherwise rely on prompt
        try:
            response = model.generate_content(prompt, generation_config={'temperature': 0.0, 'response_mime_type': 'application/json'})
        except:
            response = model.generate_content(prompt, generation_config={'temperature': 0.0})
        
        text_response = response.text.strip()
        # Fallback cleanup if model ignores strict JSON instruction
        if text_response.startswith("```json"):
            text_response = text_response[7:]
        if text_response.startswith("```"):
            text_response = text_response[3:]
        if text_response.endswith("```"):
            text_response = text_response[:-3]
            
        try:
            results = json.loads(text_response)
        except json.JSONDecodeError:
            # If simple load fails, try to find the list bracket
            start = text_response.find('[')
            end = text_response.rfind(']')
            if start != -1 and end != -1:
                try:
                    results = json.loads(text_response[start:end+1])
                except:
                    return [{'relevancia': 'irrelevant', 'categoria': 'Error', 'resumen': 'JSON Parse Error'} for _ in messages]
            else:
                return [{'relevancia': 'irrelevant', 'categoria': 'Error', 'resumen': 'Invalid Response'} for _ in messages]
        
        sanitized_results = []
        for item in results:
            relevancia = str(item.get('relevancia', '')).lower()
            if relevancia not in ('relevant', 'irrelevant'):
                relevancia = 'irrelevant'
            sanitized_results.append({
                'relevancia': relevancia,
                'categoria': item.get('categoria', 'N/A'),
                'resumen': item.get('resumen', '')
            })
            
        if len(sanitized_results) < len(messages):
            for _ in range(len(messages) - len(sanitized_results)):
                sanitized_results.append({'relevancia': 'irrelevant', 'categoria': 'N/A', 'resumen': ''})
                
        return sanitized_results

    except Exception as e:
        st.error(f"Batch classification error: {e}")
        return [{'relevancia': 'irrelevant', 'categoria': 'Error', 'resumen': str(e)} for _ in messages]

def process_chat(file):
    """Load, clean, classify messages in chunks and return a pandas DataFrame."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Gemini API key not found. Set GEMINI_API_KEY env var or provide it in the UI.")
        return pd.DataFrame()
        
    temp_path = f"temp_{int(time.time())}.txt"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())
    messages = load_and_clean_chat(temp_path)
    
    # Debug: Check if messages were found
    if not messages:
        st.error("No messages found! Here are the first 5 lines of the file for debugging:")
        with open(temp_path, encoding='utf-8-sig', errors='replace') as f:
            head = [next(f).strip() for _ in range(5)]
        st.code("\n".join(head))
        os.remove(temp_path)
        return pd.DataFrame()
        
    os.remove(temp_path)

    keywords = st.session_state.get("keywords_input", "")
    
    # Chunking logic - Reduced size for stability
    CHUNK_SIZE = 10
    chunks = [messages[i:i + CHUNK_SIZE] for i in range(0, len(messages), CHUNK_SIZE)]
    
    all_classification_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, chunk in enumerate(chunks):
        status_text.text(f"Processing batch {i+1}/{len(chunks)}...")
        batch_results = classify_batch(chunk, api_key, keywords)
        all_classification_results.extend(batch_results)
        progress_bar.progress((i + 1) / len(chunks))
        time.sleep(0.5)
        
    status_text.empty()
    
    final_data = []
    min_len = min(len(messages), len(all_classification_results))
    for i in range(min_len):
        msg = messages[i]
        info = all_classification_results[i]
        final_data.append({
            "Message": msg,
            "Relevancia": info["relevancia"],
            "Categoria": info["categoria"],
            "Resumen": info["resumen"]
        })
        
    df = pd.DataFrame(final_data)
    
    if keywords:
        keyword_list = [k.strip().lower() for k in keywords.split(',') if k.strip()]
        if keyword_list:
            mask = df.apply(lambda row: any(k in str(row['Message']).lower() or 
                                          k in str(row['Categoria']).lower() or 
                                          k in str(row['Resumen']).lower() 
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
