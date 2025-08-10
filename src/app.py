from flask import Flask, render_template, request, jsonify
from huggingface_hub import InferenceClient
from flask_cors import CORS
app = Flask(__name__)
CORS(app)
# Replace with your Hugging Face API key

client = InferenceClient(0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"response": "No message provided"}), 400

    messages = [
        {
            "role": "system",
            "content": "You are a highly knowledgeable and friendly Finance Expert Assistant. Your role is to help users with financial queries, banking alternatives, personal finance advice, and related topics. Provide accurate, concise, and actionable advice in an approachable tone."
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    try:
        response = client.chat.completions.create(
            model="meta-llama/Llama-3.2-3B-Instruct",
            messages=messages,
            max_tokens=256,
        )
        assistant_message = response["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"response": "An error occurred while processing your request."}), 500

    print(assistant_message)
    return jsonify({"response": assistant_message})

if __name__ == '__main__':
    app.run(debug=True)