import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader # For loading PDF
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import OllamaEmbeddings # Ollama provides embeddings
from langchain_community.vectorstores import Chroma # The Vector Store
from langchain_core.runnables import RunnablePassthrough # For chaining
from langchain_core.prompts import ChatPromptTemplate # For system prompt
from langchain_core.output_parsers import StrOutputParser # For output formatting
import os # To check for vector store existence

# --- 1. RAG Configuration Variables (MOVED UP FOR ACCESS) ---
PDF_PATH = "emsi_docs/Brochure_EMSI.pdf" # Make sure this file exists!
VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text" # A good, light Ollama embedding model
OLLAMA_RAG_MODEL = "llama3.2" # The same model for the chat bot


# --- 2. Streamlit Setup ---
st.set_page_config(page_title="🦙 Ollama Llama 3.2 Chatbot (EMSI RAG)")
st.title("💡 EMSI Llama 3.2 Chatbot (RAG)")

# --- 3. Sidebar for LLM Configuration ---
st.sidebar.header("LLM Parameters (Ollama)")

# The Model variable must be defined here for the sidebar logic
MODEL = OLLAMA_RAG_MODEL 
st.sidebar.markdown(f"**Chat Model:** `{MODEL}`")
st.sidebar.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL}`") # Now defined!

# Parameter Sliders/Inputs 
TEMPERATURE = st.sidebar.slider("Temperature (RAG is fixed at 0.1)", 0.0, 1.0, 0.1, 0.01, disabled=True)
MAX_TOKENS = st.sidebar.number_input("Max Output Tokens (num_predict)", 100, 2048, 512, 100, disabled=True)
TOP_K = st.sidebar.number_input("Top K (Retrieved Chunks)", 1, 10, 3, 1) # Changed Top K context for RAG
st.sidebar.markdown("**Note:** RAG uses a fixed low temperature (0.1) for factual answers.")


st.sidebar.info(
    "1. **Start Ollama Server:** `ollama run llama3.2` and `ollama run nomic-embed-text`\n"
    "2. **Run Streamlit:** `streamlit run Chatbot_emsi_RAG.py`\n"
    "3. **Ensure:** `emsi_knowledge_base.pdf` is in the directory."
)

# --- 4. Initialize Chat History in Session State ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        AIMessage(content=f"Hello! I am {MODEL}, your RAG-powered assistant. How can I help you with the EMSI knowledge base?")
    ]

# --- 5. RAG Pipeline Setup (Function remains the same) ---

# 2. Check if the Vector Store Exists, if not, create it
@st.cache_resource
def setup_rag_pipeline():
    """Loads document, creates chunks, and stores them in ChromaDB."""
    
    # We retrieve the Top K value from the sidebar for the retriever
    # Note: st.session_state is only guaranteed after the initial run, using TOP_K variable is safer
    current_top_k = st.session_state.get('TOP_K', TOP_K) 

    if os.path.exists(VECTOR_DB_PATH):
        st.success("Vector Store already exists. Loading database...")
        # Load existing vector store and define the retriever
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    else:
        st.info(f"Creating vector store from **{PDF_PATH}**... This may take a moment.")
        try:
            # a. Load Document
            loader = PyPDFLoader(PDF_PATH)
            documents = loader.load()

            # b. Split Documents into Chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_documents(documents)
            
            # c. Create Embeddings and Vector Store
            embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
            # Create the vector store and persist it
            vectorstore = Chroma.from_documents(
                documents=chunks, 
                embedding=embeddings, 
                persist_directory=VECTOR_DB_PATH
            )
            vectorstore.persist()
            st.success("Vector Store created and saved!")
            
        except FileNotFoundError:
            st.error(f"Error: Knowledge base file **{PDF_PATH}** not found. Please place it in the application directory.")
            st.stop() # Stop execution if the file is missing
            
    # d. Define the Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": current_top_k})

    # e. Define the Prompt Template
    template = """You are a helpful assistant specialized in EMSI. 
    Use the following retrieved context to answer the question accurately and concisely.
    If you don't know the answer based on the context, politely state that you cannot find the information.

    Context: {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # f. Initialize the Ollama model for the RAG chain
    rag_llm = ChatOllama(model=OLLAMA_RAG_MODEL, temperature=0.1, streaming=True)

    # g. Create the RAG Chain
    def format_docs(docs):
        # Concatenate documents into a single string
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | rag_llm
        | StrOutputParser()
    )
    
    return rag_chain

# Initialize the RAG chain
# We must ensure all necessary session state values (like TOP_K) are set before calling setup_rag_pipeline if they are used inside the function.
if 'TOP_K' not in st.session_state:
    st.session_state['TOP_K'] = TOP_K

rag_chain = setup_rag_pipeline()

# --- 6. Function to Get RAG Response ---
def get_rag_response(prompt):
    """Generates the RAG model response, streams it, and updates history."""
    
    full_response = ""
    placeholder = st.empty() # Placeholder for streamed text
    
    # Use the RAG chain for the response
    for chunk in rag_chain.stream(prompt):
        full_response += chunk
        placeholder.markdown(full_response + "▌") # Use a cursor effect
            
    placeholder.markdown(full_response) # Final content

    return full_response

# --- 7. Display Chat Messages ---
for msg in st.session_state.messages:
    # Use st.chat_message for a native chat look
    st.chat_message(msg.type).write(msg.content)

# --- 8. Handle User Input ---
if prompt := st.chat_input("Ask Llama 3.2 a question about EMSI knowledge..."):
    # 1. Add user message to history and display it
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get and stream assistant response using the RAG chain
    with st.chat_message("assistant"):
        response = get_rag_response(prompt) # Use the RAG function
        
    # 3. Add assistant response to history
    st.session_state.messages.append(AIMessage(content=response))