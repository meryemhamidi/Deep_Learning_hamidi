import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage # FIX: Updated import for LangChain V0.2+

# --- 1. Streamlit Setup ---
st.set_page_config(page_title="🦙 Ollama Llama 3.2 Chatbot (EMSI)")
st.title("💡 EMSI Llama 3.2 Chatbot")

# --- 2. Sidebar for LLM Configuration ---
st.sidebar.header("LLM Parameters (Ollama)")

# NOTE: Ensure you have run 'ollama run llama3.2' in your terminal
MODEL = "llama3.2" 
st.sidebar.markdown(f"**Model:** `{MODEL}`")

# Parameter Sliders/Inputs
TEMPERATURE = st.sidebar.slider("Temperature (Randomness)", 0.0, 1.0, 0.7, 0.01)
MAX_TOKENS = st.sidebar.number_input("Max Output Tokens (num_predict)", 100, 2048, 512, 100)
TOP_K = st.sidebar.number_input("Top K (Token Filtering)", 1, 100, 40, 1)
TOP_P = st.sidebar.slider("Top P (Nucleus Sampling)", 0.0, 1.0, 0.9, 0.01)

st.sidebar.info(
    "1. **Start Ollama Server:** `ollama run llama3.2`\n"
    "2. **Run Streamlit:** `streamlit run chatbot_emsi_PE.py`"
)

# --- 3. Initialize Chat History in Session State ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        AIMessage(content=f"Hello! I am {MODEL}. Let's chat about EMSI or anything else.")
    ]

# --- 4. Function to Get LLM Response with Parameters ---
@st.cache_resource
def get_ollama_client(model, temperature, max_tokens, top_k, top_p):
    """Initializes and returns the ChatOllama client with all parameters."""
    # ChatOllama uses num_predict for Max Tokens and passes other options directly
    llm = ChatOllama(
        model=model,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_predict=max_tokens,  # Maps to the Ollama API 'num_predict'
        streaming=True,          # Enable streaming for real-time output
        # Ollama v0.13.1 should support all these options
    )
    return llm

# Get the client based on sidebar inputs
llm_client = get_ollama_client(MODEL, TEMPERATURE, MAX_TOKENS, TOP_K, TOP_P)

def get_ollama_response(prompt):
    """Generates the model response, streams it, and updates history."""

    # Convert chat history to a format LangChain understands
    messages_to_send = [msg for msg in st.session_state.messages]
    messages_to_send.append(HumanMessage(content=prompt))

    # Stream the response from the LLM
    full_response = ""
    placeholder = st.empty() # Placeholder for streamed text
    
    # Use the cached client to stream the response
    for chunk in llm_client.stream(messages_to_send):
        # LangChain's stream returns an AIMessage chunk
        full_response += chunk.content
        placeholder.markdown(full_response + "▌") # Use a cursor effect
        
    placeholder.markdown(full_response) # Final content

    return full_response

# --- 5. Display Chat Messages ---
for msg in st.session_state.messages:
    # Use st.chat_message for a native chat look
    st.chat_message(msg.type).write(msg.content)

# --- 6. Handle User Input ---
if prompt := st.chat_input("Ask Llama 3.2 a question..."):
    # 1. Add user message to history and display it
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get and stream assistant response
    with st.chat_message("assistant"):
        response = get_ollama_response(prompt)
        
    # 3. Add assistant response to history
    st.session_state.messages.append(AIMessage(content=response))