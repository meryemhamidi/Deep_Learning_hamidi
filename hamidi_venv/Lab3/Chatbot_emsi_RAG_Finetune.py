import os
import json
import time
import streamlit as st
from typing import List, Dict

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Optional fine-tuning stack
FT_AVAILABLE = True
FT_IMPORT_ERROR = ""
try:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig, PeftModel
    from trl import SFTTrainer
except Exception as _e:
    FT_AVAILABLE = False
    FT_IMPORT_ERROR = str(_e)

# --- 1. RAG Configuration Variables ---
PDF_PATH = "emsi_docs/Brochure_EMSI.pdf"
VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_RAG_MODEL = "llama3.2"

# --- 2. Streamlit Setup ---
st.set_page_config(page_title="🦙 Ollama Llama 3.2 Chatbot (EMSI RAG + LoRA SFT)")
st.title("💡 EMSI Llama 3.2 Chatbot (RAG + Optional Fine-Tuning)")

# --- 3. Sidebar ---
st.sidebar.header("LLM Parameters (Ollama)")
MODEL = OLLAMA_RAG_MODEL
st.sidebar.markdown(f"**Chat Model:** `{MODEL}`")
st.sidebar.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL}`")

TOP_K = st.sidebar.number_input("Top K (Retrieved Chunks)", 1, 10, 3, 1)

with st.sidebar.expander("Fine-Tuning (LoRA SFT)", expanded=False):
    if not FT_AVAILABLE:
        st.warning("Fine-tuning dependencies missing. Install: pip install transformers peft trl datasets accelerate")
        st.caption(f"Import error: {FT_IMPORT_ERROR}")

    BASE_MODEL_ID = st.text_input(
        "Base HF model id",
        value="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="A small public model to fine-tune."
    )
    l_col, r_col = st.columns(2)
    with l_col:
        lora_r = st.number_input("LoRA r", 1, 256, 16, 1)
        batch_size = st.number_input("Batch size", 1, 64, 4, 1)
        lr = st.number_input("Learning rate", 1e-6, 1e-2, 2e-4, format="%e")
    with r_col:
        lora_alpha = st.number_input("LoRA alpha", 1, 1024, 16, 1)
        epochs = st.number_input("Epochs", 1, 20, 2, 1)
        max_seq_length = st.number_input("Max seq length", 64, 4096, 1024, 64)
    lora_dropout = st.slider("LoRA dropout", 0.0, 0.5, 0.05, 0.01)

    dataset_file = st.file_uploader("Training dataset (.json or .jsonl)", type=["json", "jsonl"], accept_multiple_files=False)
    ds_type = st.selectbox("Dataset format", ["prompt+response", "single-text"], index=0)
    prompt_field = st.text_input("Prompt field (if prompt+response)", value="prompt")
    response_field = st.text_input("Response field (if prompt+response)", value="response")
    text_field = st.text_input("Text field (if single-text)", value="text")

    adapter_dir_default = os.path.join("lora_adapters", time.strftime("%Y%m%d_%H%M%S"))
    adapter_dir = st.text_input("Adapter output dir", value=adapter_dir_default)

    do_train = st.button("Start Fine-Tuning", disabled=not FT_AVAILABLE)

    st.markdown("---")
    st.caption("Load existing adapter for inference")
    load_adapter_path = st.text_input("Adapter path to load", value=st.session_state.get("adapter_dir", ""))
    base_for_load = st.text_input("Base model for loading adapter", value=BASE_MODEL_ID)
    do_load = st.button("Load Adapter For Inference", disabled=not FT_AVAILABLE)

# --- 4. Session State ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        AIMessage(content=f"Hello! I am {MODEL}. Use RAG or fine-tune a small HF model with LoRA.")
    ]

# --- 5. RAG Pipeline ---
@st.cache_resource
def setup_rag_pipeline(top_k: int):
    if os.path.exists(VECTOR_DB_PATH):
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    else:
        try:
            loader = PyPDFLoader(PDF_PATH)
            documents = loader.load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(documents)
            embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
            vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=VECTOR_DB_PATH)
            vectorstore.persist()
        except FileNotFoundError:
            st.error(f"Error: Knowledge base file **{PDF_PATH}** not found.")
            st.stop()

    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    template = """You are a helpful assistant specialized in EMSI.
Use the following retrieved context to answer the question accurately and concisely.
If you don't know the answer based on the context, politely state that you cannot find the information.

Context: {context}

Question: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    rag_llm = ChatOllama(model=OLLAMA_RAG_MODEL, temperature=0.1, streaming=True)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | rag_llm
        | StrOutputParser()
    )
    return rag_chain, retriever, template

rag_chain, retriever, RAG_TEMPLATE = setup_rag_pipeline(TOP_K)

# --- 6. Fine-Tuning Utilities ---
def _read_dataset_file(uploaded) -> List[Dict]:
    if uploaded is None:
        return []
    name = uploaded.name.lower()
    data = uploaded.read().decode("utf-8", errors="ignore")
    records: List[Dict] = []
    if name.endswith(".jsonl"):
        for line in data.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(obj)
            except Exception:
                continue
    else:
        try:
            obj = json.loads(data)
            if isinstance(obj, list):
                records = [x for x in obj if isinstance(x, dict)]
            elif isinstance(obj, dict):
                records = [obj]
        except Exception:
            pass
    return records

def _prepare_sft_dataset(records: List[Dict], ds_type: str, prompt_field: str, response_field: str, text_field: str) -> Dataset:
    texts: List[str] = []
    if ds_type == "prompt+response":
        for r in records:
            p = str(r.get(prompt_field, "")).strip()
            a = str(r.get(response_field, "")).strip()
            if p or a:
                texts.append(p + "\n" + a)
    else:
        for r in records:
            t = str(r.get(text_field, "")).strip()
            if t:
                texts.append(t)
    items = [{"text": t} for t in texts]
    return Dataset.from_list(items)

@st.cache_resource(show_spinner=False)
def _load_base_model_and_tokenizer(model_id: str):
    device_map = "auto" if torch.cuda.is_available() else None
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map)
    return mdl, tok

def _start_finetune(base_model_id: str, records: List[Dict], ds_type: str, prompt_field: str, response_field: str, text_field: str,
                    lora_r: int, lora_alpha: int, lora_dropout: float, batch_size: int, lr: float, epochs: int, max_seq_length: int,
                    adapter_output_dir: str):
    if not FT_AVAILABLE:
        st.error("Fine-tuning stack not available.")
        return None
    if not records:
        st.error("No dataset records loaded.")
        return None

    with st.spinner("Loading base model and tokenizer..."):
        model, tokenizer = _load_base_model_and_tokenizer(base_model_id)

    with st.spinner("Preparing dataset..."):
        ds = _prepare_sft_dataset(records, ds_type, prompt_field, response_field, text_field)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=None  # Let PEFT pick defaults; for LLaMA it will patch attention proj modules
    )

    args = TrainingArguments(
        output_dir=adapter_output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        num_train_epochs=epochs,
        logging_steps=10,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[]
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        peft_config=lora_cfg,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
        args=args,
    )

    with st.spinner("Training LoRA adapter..."):
        trainer.train()

    os.makedirs(adapter_output_dir, exist_ok=True)
    trainer.model.save_pretrained(adapter_output_dir)
    tokenizer.save_pretrained(adapter_output_dir)

    st.success(f"Adapter saved to: {adapter_output_dir}")
    return adapter_output_dir

@st.cache_resource(show_spinner=False)
def _load_adapter_for_inference(base_model_id: str, adapter_path: str):
    model, tokenizer = _load_base_model_and_tokenizer(base_model_id)
    # Load PEFT adapter weights
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer

# --- 7. Inference helpers (HF) ---
def hf_generate(model, tokenizer, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7, top_p: float = 0.9) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device if hasattr(model, "device") else device)
    attn = inputs.get("attention_mask")
    if attn is not None:
        attn = attn.to(model.device if hasattr(model, "device") else device)
    gen_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attn,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    out = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    # Try to return only the completion after the prompt
    try:
        return out[len(prompt):].strip()
    except Exception:
        return out.strip()

# --- 8. UI Actions: Train/Load ---
if do_train and FT_AVAILABLE:
    recs = _read_dataset_file(dataset_file)
    out_dir = _start_finetune(
        base_model_id=BASE_MODEL_ID,
        records=recs,
        ds_type=ds_type,
        prompt_field=prompt_field,
        response_field=response_field,
        text_field=text_field,
        lora_r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        batch_size=int(batch_size),
        lr=float(lr),
        epochs=int(epochs),
        max_seq_length=int(max_seq_length),
        adapter_output_dir=adapter_dir,
    )
    if out_dir:
        st.session_state["adapter_dir"] = out_dir

if do_load and FT_AVAILABLE and load_adapter_path:
    with st.spinner("Loading adapter for inference..."):
        try:
            hf_model, hf_tokenizer = _load_adapter_for_inference(base_for_load, load_adapter_path)
            st.session_state["hf_model"] = hf_model
            st.session_state["hf_tokenizer"] = hf_tokenizer
            st.session_state["adapter_dir"] = load_adapter_path
            st.success("Adapter loaded for inference.")
        except Exception as e:
            st.error(f"Failed to load adapter: {e}")

# --- 9. Model choice for answers ---
hf_ready = FT_AVAILABLE and st.session_state.get("hf_model") is not None and st.session_state.get("hf_tokenizer") is not None
use_model = st.sidebar.radio(
    "Use model for answers",
    ["Ollama (llama3.2)", "HuggingFace (Fine-tuned)"] ,
    index=1 if hf_ready else 0
)

# --- 10. Chat display ---
for msg in st.session_state.messages:
    st.chat_message(msg.type).write(msg.content)

# --- 11. Handle User Input ---
if prompt := st.chat_input("Ask about EMSI knowledge..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        hf_ready = FT_AVAILABLE and st.session_state.get("hf_model") is not None and st.session_state.get("hf_tokenizer") is not None
        if use_model == "HuggingFace (Fine-tuned)" and hf_ready:
            model = st.session_state.get("hf_model")
            tokenizer = st.session_state.get("hf_tokenizer")
            retrieved_docs = retriever.invoke(prompt)
            context = "\n\n".join(doc.page_content for doc in retrieved_docs)
            composed = RAG_TEMPLATE.format(context=context, question=prompt)
            with st.spinner("Generating with fine-tuned model..."):
                full_response = hf_generate(model, tokenizer, composed)
            st.markdown(full_response)
        else:
            full_response = ""
            placeholder = st.empty()
            for chunk in rag_chain.stream(prompt):
                full_response += chunk
                placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)

    st.session_state.messages.append(AIMessage(content=full_response))
