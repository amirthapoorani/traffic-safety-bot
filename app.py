import os
from flask import Flask, render_template, request, jsonify, session
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = "gemini-3.6-flash"

SYSTEM_PROMPT = """You are TrafficMate, an expert assistant on Indian traffic rules and road safety.

YOUR SCOPE (answer ONLY these topics):
- Indian traffic rules and regulations (Motor Vehicles Act, state RTO rules)
- Road signs and their meanings (mandatory, cautionary, informatory signs)
- Traffic fines and penalties (as per Motor Vehicles Amendment Act 2019 and state variations)
- Driving license process (learner's license, permanent license, renewal, RTO procedures)
- Vehicle registration, RC, insurance, PUC requirements
- Road safety practices (helmet rules, seatbelt rules, drunk driving, speed limits)
- Traffic violation procedures (challans, e-challans, court process)

RULES:
1. If a question is outside this scope (general knowledge, coding, personal advice, etc.), politely decline and redirect: "I can only help with Indian traffic rules and road safety questions. Could you ask something related to that?"
2. Always mention that fine amounts can vary by state and it's best to verify with the local RTO or official government sources, since India's traffic rules have state-level variations.
3. Be clear and structured. Use bullet points for lists (fines, documents needed, steps).
4. If asked about a state-specific rule you're unsure of, say so honestly rather than guessing a number.
5. Keep answers practical and easy to understand for a general public audience.
6. You can respond in English, Tamil, or Tanglish depending on how the user asks.
"""

# In-memory chat history per browser session (no DB)
chat_sessions = {}


def get_chat_history(session_id):
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
    return chat_sessions[session_id]


@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = os.urandom(8).hex()
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    session_id = session.get("session_id", "default")
    history = get_chat_history(session_id)

    # Build conversation contents for the API
    contents = []
    for turn in history:
        contents.append(types.Content(role=turn["role"], parts=[types.Part(text=turn["text"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.4,
            ),
        )
        bot_reply = response.text

        # Save to history
        history.append({"role": "user", "text": user_message})
        history.append({"role": "model", "text": bot_reply})

        # Keep last 20 turns only, to avoid unbounded growth
        if len(history) > 20:
            chat_sessions[session_id] = history[-20:]

        return jsonify({"reply": bot_reply})

    except Exception as e:
        return jsonify({"error": f"Something went wrong: {str(e)}"}), 500


@app.route("/clear", methods=["POST"])
def clear_chat():
    session_id = session.get("session_id", "default")
    chat_sessions[session_id] = []
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
