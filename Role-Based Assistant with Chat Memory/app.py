from flask import Flask, render_template, request, jsonify
import ollama

app = Flask(__name__)
# Secret key is required by Flask to securely store session memory
app.secret_key = "super_secret_travel_key"

SYSTEM_ROLE = "You are a helpful travel assistant who suggests budget-friendly trips."

# Global dictionary to hold memory for active sessions
# (Keeps user conversations isolated)
sessions_memory = {}

@app.route("/")
def home():
    # Generate a unique session ID for the user window (simplified for demo)
    session_id = request.remote_addr
    # Reset/Initialize memory when they first load or refresh the page
    sessions_memory[session_id] = [{"role": "system", "content": SYSTEM_ROLE}]
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    session_id = request.remote_addr
    user_message = request.json.get("message", "").strip()
    
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Ensure memory exists for this session
    if session_id not in sessions_memory:
        sessions_memory[session_id] = [{"role": "system", "content": SYSTEM_ROLE}]

    # 1. Append User message to memory
    sessions_memory[session_id].append({"role": "user", "content": user_message})

    try:
        # 2. Call Ollama with the full memory history
        response = ollama.chat(
            model="llama3.2:1b",
            messages=sessions_memory[session_id]
        )
        assistant_response = response['message']['content']

        # 3. Append Assistant response to memory
        sessions_memory[session_id].append({"role": "assistant", "content": assistant_response})

        return jsonify({"response": assistant_response})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Runs the local development server
    app.run(debug=True)