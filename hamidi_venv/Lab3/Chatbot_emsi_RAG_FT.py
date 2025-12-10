import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os 
import shutil # For deleting the vector store directory

# --- 1. RAG Configuration Variables ---
PDF_PATH = "emsi_docs/Brochure_EMSI.pdf" # Make sure this file exists!
VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text" 
OLLAMA_RAG_MODEL = "llama3.2" 


# --- 2. Streamlit Setup ---
st.set_page_config(page_title="🦙 Ollama Llama 3.2 Chatbot (EMSI RAG Tuning)")
st.title("💡 EMSI Llama 3.2 Chatbot (RAG Tuner)")

# --- 3. Sidebar for RAG & LLM Tuning ---
st.sidebar.header("LLM Parameters (Ollama)")
MODEL = OLLAMA_RAG_MODEL 
st.sidebar.markdown(f"**Chat Model:** `{MODEL}`")
st.sidebar.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL}`")

# Retrieval (RAG) Tuning Parameters
st.sidebar.subheader("Retrieval Tuning")
TOP_K = st.sidebar.number_input("Top K (Retrieved Chunks)", 1, 10, 3, 1, key="TOP_K_SLIDER")
CHUNK_SIZE = st.sidebar.number_input("Chunk Size (Characters)", 100, 2000, 1000, 100)
CHUNK_OVERLAP = st.sidebar.number_input("Chunk Overlap", 0, 500, 200, 50)

# Rebuild Logic
if st.sidebar.button("Rebuild Vector Store"):
    if os.path.exists(VECTOR_DB_PATH):
        shutil.rmtree(VECTOR_DB_PATH)
        st.cache_resource.clear()
        st.success("Vector Store deleted. Re-run app to rebuild with new settings.")
        st.experimental_rerun()
    else:
        st.warning("Vector Store not found. It will be built on next run.")
        st.experimental_rerun()

st.sidebar.info(
    "1. **Adjust Chunking:** Change the Size/Overlap above to try different RAG approaches.\n"
    "2. **Rebuild:** Click 'Rebuild Vector Store' to apply chunking changes."
)

# --- 4. Initialize Chat History in Session State ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        AIMessage(content=f"Hello! I am {MODEL}. Use the RAG Tuner settings on the left to optimize my knowledge retrieval.")
    ]
if "last_sources" not in st.session_state:
    st.session_state["last_sources"] = []


# --- 5. RAG Pipeline Setup (Function uses new tuning parameters) ---

@st.cache_resource
def setup_rag_pipeline(chunk_size, chunk_overlap):
    """Loads document, creates chunks using dynamic parameters, and stores/loads them in ChromaDB."""
    
    current_top_k = st.session_state.get('TOP_K_SLIDER', 3) 

    if os.path.exists(VECTOR_DB_PATH):
        st.success("Vector Store already exists. Loading database...")
        # Load existing vector store and define the retriever
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    else:
        st.info(f"Creating vector store from **{PDF_PATH}** with Chunk Size: {chunk_size}...")
        try:
            # a. Load Document
            loader = PyPDFLoader(PDF_PATH)
            documents = loader.load()

            # b. Split Documents into Chunks using tuning parameters
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap
            )
            chunks = text_splitter.split_documents(documents)
            
            # c. Create Embeddings and Vector Store
            embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
            vectorstore = Chroma.from_documents(
                documents=chunks, 
                embedding=embeddings, 
                persist_directory=VECTOR_DB_PATH
            )
            vectorstore.persist()
            st.success(f"Vector Store created and saved! Total Chunks: {len(chunks)}")
            
        except FileNotFoundError:
            st.error(f"Error: Knowledge base file **{PDF_PATH}** not found. Check path.")
            st.stop()
            
    # d. Define the Retriever and RAG Chain
    retriever = vectorstore.as_retriever(search_kwargs={"k": current_top_k})

    template = """You are a helpful assistant specialized in EMSI. 
    Use the following retrieved context to answer the question accurately and concisely.
    If you don't know the answer based on the context, politely state that you cannot find the information.

    Context: {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    rag_llm = ChatOllama(model=OLLAMA_RAG_MODEL, temperature=0.1, streaming=True)

    # RAG chain using LCEL
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | rag_llm
        | StrOutputParser()
    )
    
    # We return the retriever separately to enable source display
    return rag_chain, retriever

# Initialize the RAG chain and retriever using current tuning parameters
rag_chain, retriever = setup_rag_pipeline(CHUNK_SIZE, CHUNK_OVERLAP)

# --- 6. Function to Get RAG Response (UPDATED to get sources) ---
def get_rag_response(prompt, retriever):
    """Generates the RAG model response, streams it, updates history, and stores sources."""
    
    # 1. Retrieve the relevant documents first
    retrieved_docs = retriever.invoke(prompt)
    
    # 2. Format documents for the context
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # 3. Define the full input to the chain (context + question)
    chain_input = {"context": context, "question": prompt}
    
    # 4. Stream the response
    full_response = ""
    placeholder = st.empty() 
    
    # Run the chain starting from the prompt and formatted context
    # Note: We manually format the context here because the original chain structure assumed 
    # the retriever was part of the LCEL chain. We need to split it to capture sources.
    rag_chain_with_context = (
        ChatPromptTemplate.from_template(setup_rag_pipeline.__closure__[0].cell_contents.template) # Access the template cell from the cached function
        | ChatOllama(model=OLLAMA_RAG_MODEL, temperature=0.1, streaming=True)
        | StrOutputParser()
    )
    
    for chunk in rag_chain_with_context.stream(chain_input):
        full_response += chunk
        placeholder.markdown(full_response + "▌") 
            
    placeholder.markdown(full_response) 

    # 5. Extract sources for display
    sources = []
    for doc in retrieved_docs:
        # Extract source and page number
        source_name = os.path.basename(doc.metadata.get('source', 'Unknown Document'))
        page_num = doc.metadata.get('page', 'N/A')
        sources.append(f"Source: **{source_name}** (Page: {page_num})")

    st.session_state["last_sources"] = sources
    return full_response

# --- 7. Display Chat Messages ---
for msg in st.session_state.messages:
    with st.chat_message(msg.type):
        st.write(msg.content)
        # If it's an AI message, display the sources if they exist
        if msg.type == 'assistant' and st.session_state.last_sources:
            with st.expander("📚 Sources Used"):
                for source in st.session_state.last_sources:
                    st.markdown(f"- {source}")
            st.session_state.last_sources = [] # Clear sources after displaying

# --- 8. Handle User Input ---
if prompt := st.chat_input("Ask Llama 3.2 a question about EMSI knowledge..."):
    # 1. Add user message to history and display it
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get and stream assistant response using the RAG chain
    with st.chat_message("assistant"):
        # Pass the retriever to the response function
        response = get_rag_response(prompt, retriever) 
        
    # 3. Add assistant response to history
    st.session_state.messages.append(AIMessage(content=response))
    