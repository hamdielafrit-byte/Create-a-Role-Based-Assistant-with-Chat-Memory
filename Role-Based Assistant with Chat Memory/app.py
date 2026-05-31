from flask import Flask, render_template, request, jsonify
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

app = Flask(__name__)
app.secret_key = "langchain_strict_travel_secret"

# Initialize our LangChain ChatOllama Model
model = ChatOllama(model="llama3.2:1b")

# =====================================================================
# SYSTEM PERSONA WITH STRICT GUARDRAILS
# =====================================================================
# We explicitly state what the model is allowed to do, and forbid everything else.
STRICT_TRAVEL_ROLE = (
    "You are a strict, helpful travel assistant who ONLY suggests budget-friendly trips "
    "and answers travel-related questions.\n\n"
    "CRITICAL RULE: You must absolutely refuse to answer any questions that are not related "
    "to travel, destinations, itineraries, packing, or trip budgeting. If a user asks you about "
    "coding, math, general knowledge, science, history, or anything outside of travel, you must "
    "politely reply with exactly: 'I am sorry, but I am programmed exclusively as a budget travel assistant. "
    "I cannot help with non-travel related inquiries.'"
)

# Define the Chat Prompt layout
prompt_template = ChatPromptTemplate.from_messages([
    ("system", STRICT_TRAVEL_ROLE),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Create the LangChain processing chain (LCEL pipe)
chain = prompt_template | model

# Global store to hold chat history objects isolated by session IDs
session_histories = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Helper function to fetch or create chat history for a specific user."""
    if session_id not in session_histories:
        session_histories[session_id] = InMemoryChatMessageHistory()
    return session_histories[session_id]

# Wrap our chain with message history capability
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

@app.route("/")
def home():
    session_id = request.remote_addr
    if session_id in session_histories:
        session_histories[session_id].clear()
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    session_id = request.remote_addr
    user_message = request.json.get("message", "").strip()
    
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    try:
        config = {"configurable": {"session_id": session_id}}
        result = chain_with_history.invoke({"input": user_message}, config=config)
        
        # Extract the text content from LangChain's response
        assistant_response = result.content

        return jsonify({"response": assistant_response})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)