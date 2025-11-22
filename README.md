# WhatsApp Chat Classifier

This Streamlit application classifies WhatsApp chat messages using Google's Gemini Flash model. It processes chat exports to identify relevant messages based on user-defined keywords, categorizes them, and provides concise summaries.

## Features

- **AI-Powered Classification**: Uses `gemini-2.5-flash` for fast and accurate classification.
- **Batch Processing**: Processes messages in parallel batches for high speed ("Industry Speed").
- **Robust Parsing**: Handles various WhatsApp export formats (Android, iOS, etc.) and encoding (BOM).
- **Keyword Filtering**: Filter results by specific keywords of interest.
- **Exportable Results**: View results in an interactive data table.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **API Key**:
    - The app requires a Google Gemini API Key.
    - You can set it as an environment variable `GEMINI_API_KEY` or enter it in the UI.

3.  **Run the App**:
    ```bash
    streamlit run chat_app.py
    ```

## Usage

1.  Upload your WhatsApp chat export file (`.txt`).
2.  (Optional) Enter keywords to filter the results.
3.  The app will process the chat and display the classification results (Relevance, Category, Summary).
