from flask import Flask, render_template, request, jsonify
from huggingface_hub import InferenceClient
from flask_cors import CORS
import fitz  # PyMuPDF
import os
import json
import re
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
HF_API_KEY = os.getenv("HF_API_KEY")
if not HF_API_KEY:
    raise ValueError("HF_API_KEY environment variable not set")

app = Flask(__name__)
CORS(app)

client = InferenceClient(api_key=HF_API_KEY)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def chunk_text(text, max_len=1000):
    """Split text into chunks of max_len characters without breaking words."""
    words = text.split()
    chunks = []
    current_chunk = ""
    for word in words:
        if len(current_chunk) + len(word) + 1 <= max_len:
            current_chunk += " " + word if current_chunk else word
        else:
            chunks.append(current_chunk)
            current_chunk = word
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def merge_json_results(results):
    """Merge a list of JSON strings into one dictionary with combined info."""
    merged = {
        "revenue": None,
        "profit": None,
        "expenses": None,
        "risks": None,
        "forecasts": None,
    }

    for res_str in results:
        try:
            # Clean up common trailing commas or formatting issues:
            cleaned = re.sub(r',(\s*[}\]])', r'\1', res_str.strip())
            data = json.loads(cleaned)
        except Exception:
            # If parsing fails, skip that chunk
            continue

        for key in merged.keys():
            if data.get(key) and (merged[key] is None or merged[key] == ""):
                merged[key] = data[key]

    return merged

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload-pdf', methods=['POST'])
def upload_pdf():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Extract text
    text = ""
    with fitz.open(filepath) as pdf:
        for page in pdf:
            text += page.get_text()

    # Split into small chunks
    chunks = chunk_text(text, max_len=10000)  # ~500 characters
    small_text = chunks[0]  # use first chunk only

    # Stage 1 - key data extraction
    stage1_results = analyze_document(small_text)

    # Optional: Skip forecasting if you want to save compute/APIs
    return jsonify({
        "stage1": stage1_results,
        "processed_text_preview": small_text[:200] + "..."  # to see what was analyzed
    })




import re

def safe_json_loads(raw_text):
    """Extract JSON from raw text and parse it safely."""
    if not raw_text or not raw_text.strip():
        return {}  # return empty dict if nothing came back
    
    # Try to find JSON block inside text
    match = re.search(r'\{.*\}', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass  # will fall back to empty dict
    
    # If nothing worked
    return {}

def analyze_document(text):
    try:
        extraction_instruction = f"""
        Extract the following if present: revenue, profit, expenses, risks, forecasts.
        Return valid JSON: {{
          "revenue": "...",
          "profit": "...",
          "expenses": "...",
          "risks": "...",
          "forecasts": "..."
        }}
        Missing fields should be null.
        Text: {text}
        """

        extraction_messages = [
            {"role": "system", "content": "You are a precise financial data extraction assistant."},
            {"role": "user", "content": extraction_instruction}
        ]

        extraction_response = client.chat.completions.create(
            model="meta-llama/Llama-3.2-3B-Instruct",
            messages=extraction_messages,
            max_tokens=512
        )
        raw_content = extraction_response.choices[0].message.content

        extracted_data = safe_json_loads(raw_content)

        return {
            "extracted_data": extracted_data,
            "raw_model_output": raw_content
        }
    except Exception as e:
        return {
            "extracted_data": {
                "revenue": None,
                "profit": None,
                "expenses": None,
                "risks": None,
                "forecasts": None
            },
            "raw_model_output": f"Error: {str(e)}"
        }


import yfinance as yf
from datetime import datetime, timedelta
import pandas as pd
from prophet import Prophet

def forecast_financials(ticker):
    """Predict future stock prices using Prophet."""
    stock = yf.download(ticker, start="2022-01-01", end=datetime.today().strftime('%Y-%m-%d'))
    df = stock.reset_index()[["Date", "Close"]]
    df.rename(columns={"Date": "ds", "Close": "y"}, inplace=True)

    model = Prophet(daily_seasonality=True)
    model.fit(df)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30).to_dict(orient="records")


def recommend_investment(forecast_data, sentiment, anomalies):
    """Generate buy/sell/hold recommendation."""
    avg_future_price = sum([day["yhat"] for day in forecast_data]) / len(forecast_data)
    current_price = forecast_data[0]["yhat"]
    
    if sentiment.lower() == "positive" and avg_future_price > current_price * 1.05:
        return "Buy"
    elif sentiment.lower() == "negative" or "significant risk" in anomalies.lower():
        return "Sell"
    else:
        return "Hold"


if __name__ == '__main__':
    app.run(debug=True)
