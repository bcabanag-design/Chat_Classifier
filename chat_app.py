import re
import os
import time
import json
import pandas as pd
import streamlit as st
import google.generativeai as genai
import concurrent.futures

def load_and_clean_chat(file_path):
    """Load a WhatsApp chat export (.txt) using a simple heuristic parser.
    Splits messages based on date-like prefixes.
    """
    messages = []
    current_message = None
    
    # Heuristic: Line starts with a digit or square bracket followed by a digit
    # e.g. "12/05/2023" or "[12/05/2023"
    date_pattern = re.compile(r'^\[?\d{1,2}[/-]\d{1,2}[/-]\d{2,4}')
    
    with open(file_path, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            if date_pattern.match(line):
                # New message start
                if current_message:
                    messages.append(current_message)
                current_message = line
            else:
                # Continuation
                if current_message:
                    current_message += " " + line
                else:
                    # If file starts with non-date line (unlikely but possible), treat as first message
                    current_message = line
                    
    if current_message:
        messages.append(current_message)
        
    return messages

def classify_batch(messages, api_key, keywords=""):
    """Classify a list of WhatsApp messages using Gemini in a single batch call.
    Returns a list of dicts with keys: 'relevancia', 'categoria', 'resumen'.
    """
    # Default error result for the whole batch
    error_result = [{'relevancia': 'Error', 'categoria': 'Fallo API', 'resumen': 'Lote fallido por error de red/cuota'} for _ in messages]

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
            "Each object must have keys: 'relevancia' (relevant/irrelevant), 'categoria', and 'resumen'. "
            "Ensure the JSON is valid and the list length matches the number of messages."
        )
        
        try:
            response = model.generate_content(prompt, generation_config={'temperature': 0.0, 'response_mime_type': 'application/json'})
        except Exception as e:
            # If generation fails (e.g. 429), return error result immediately
            return error_result
        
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
        # Catch-all for any other errors
        return error_result

def process_chat(file):
    """Load, clean, classify messages in PARALLEL chunks and return a pandas DataFrame."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Gemini API key not found. Set GEMINI_API_KEY env var or provide it in the UI.")
        return pd.DataFrame()
        
    temp_path = f"temp_{int(time.time())}.txt"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())
    messages = load_and_clean_chat(temp_path)
    os.remove(temp_path)
    
    if not messages:
        st.warning("No messages found in the file.")
        return pd.DataFrame()

    keywords = st.session_state.get("keywords_input", "")
    
    # Chunking logic
    CHUNK_SIZE = 10
    chunks = [messages[i:i + CHUNK_SIZE] for i in range(0, len(messages), CHUNK_SIZE)]
    
    all_classification_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Parallel Processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # Map chunks to futures
        future_to_chunk = {executor.submit(classify_batch, chunk, api_key, keywords): i for i, chunk in enumerate(chunks)}
        
        completed_count = 0
        results_dict = {} # Store by index to preserve order
        
        for future in concurrent.futures.as_completed(future_to_chunk):
            chunk_index = future_to_chunk[future]
            try:
                batch_results = future.result()
                results_dict[chunk_index] = batch_results
            except Exception as exc:
                st.error(f"Batch {chunk_index} generated an exception: {exc}")
                results_dict[chunk_index] = [{'relevancia': 'irrelevant', 'categoria': 'Error', 'resumen': 'Exception'} for _ in chunks[chunk_index]]
            
            completed_count += 1
            progress_bar.progress(completed_count / len(chunks))
            status_text.text(f"Processed batch {completed_count}/{len(chunks)}")

    status_text.empty()
    
    # Reassemble results in order
    for i in range(len(chunks)):
        if i in results_dict:
            all_classification_results.extend(results_dict[i])
            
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
