# Import necessary libraries for RAG implementation : 
import os
import json
import tempfile
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

# Load environment variables from .env file : 
load_dotenv()

# Configuration: Define paths for vector storage and conversation history : 
VECTOR_STORE_PATH = "vector_store"
HISTORY_FILE = os.path.join(VECTOR_STORE_PATH, "conversation_history.json")

# Setup: Ensure vector store directory exists
os.makedirs(VECTOR_STORE_PATH, exist_ok=True)

# Embeddings: Initialize sentence transformer for converting text to vectors (free model) : 
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

def process_files(files, chunk_size=1000, chunk_overlap=100):
    """
    Process uploaded files and store them in vector database
    Args:
        files: List of uploaded files (PDF, CSV, TXT)
        chunk_size: Size of text chunks for processing
        chunk_overlap: Overlap between consecutive chunks
    """
    docs = []
    
    # Document Loading: Process each uploaded file based on its type : 
    for file in files:
        file_ext = os.path.splitext(file.name)[-1].lower()
        
        # Create temporary file to save uploaded content : 
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        
        # Load documents using appropriate loader based on file extension : 
        if file_ext == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif file_ext == ".csv":
            loader = CSVLoader(tmp_path)
        elif file_ext == ".txt":
            loader = TextLoader(tmp_path)
        else:
            continue  # Skip unsupported file types!!
        
        docs.extend(loader.load())

    # Text Chunking: Split documents into smaller chunks for better retrieval : 
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    # Vector Storage: Convert chunks to embeddings and store in Chroma database : 
    Chroma.from_documents(chunks, embeddings, persist_directory=VECTOR_STORE_PATH)

def ask_question(query, k=3):
    """
    Answer questions using RAG (Retrieval-Augmented Generation)
    Args:
        query: User's question
        k: Number of relevant documents to retrieve
    Returns:
        answer: Generated response from LLM
        sources: Metadata of source documents used
    """
    # Vector Retrieval: Load the vector database and create retriever : 
    vectordb = Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    
    # LLM Setup: Initialize Groq's fast LLM for answer generation : 
    llm = ChatGroq(
        model="llama-3.1-8b-instant",  # Fast and efficient model!!
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0  
    )

    # RAG Chain: Create retrieval-based question answering chain : 
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    result = qa({"query": query})

    # Extract Results: Get answer and source documents : 
    answer = result["result"]
    sources = result.get("source_documents", [])

    # History Logging: Save conversation for future reference : 
    log_result(query, answer, sources)

    return answer, [doc.metadata for doc in sources]

def log_result(query, answer, sources):
    """
    Save conversation history to JSON file
    Args:
        query: User's question
        answer: LLM's response
        sources: Source documents used for the answer
    """
    # Create History Entry: Structure the conversation data : 
    entry = {
        "query": query,
        "answer": answer,
        "sources": [doc.metadata for doc in sources]
    }

    # Load Existing History: Read previous conversations if file exists : 
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
    else:
        history = []

    # Update and Save: Add new entry and write back to file : 
    history.append(entry)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

def load_conversation_history():
    """
    Load conversation history from JSON file
    Returns:
        List of previous conversations or empty list if no history exists
    """
    # History Retrieval: Load and return conversation history : 
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []