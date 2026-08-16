import streamlit as st
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# --- BACKEND FUNCTIONS ---
def get_pdf_text(pdf_docs):
    """Extracts text from uploaded PDF files safely."""
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        except Exception as e:
            st.error(f"Error reading file: {e}")
    return text

def get_text_chunks(text):
    """Splits text into chunks for the database."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    """Converts chunks to vectors and saves them."""
    if not text_chunks:
        raise ValueError("No text could be extracted from the uploaded file. Please check the file format.")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    """Sets up the Gemini AI model and the prompt instructions."""
    # Using the fast Gemini 1.5 Flash model for conversational generation
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.3)
    
    prompt_template = """
    You are a helpful AI assistant. 
    First, try to answer the user's question in detail based on the provided document context. 
    If the context does not contain the necessary information to answer the query, use your own general knowledge to provide the best possible helpful answer.
    
    Context: {context}
    Question: {input}
    
    Answer:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    return create_stuff_documents_chain(llm, prompt)

def get_response(user_input):
    """Retrieves context from FAISS and generates an answer."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # Load the local vector database
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vector_store.as_retriever()
    
    # Create the RAG pipeline
    document_chain = get_conversational_chain()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    # Get the answer
    response = retrieval_chain.invoke({"input": user_input})
    return response["answer"]

# --- FRONTEND UI ---
st.set_page_config(page_title="IntelliAssist AI", page_icon="🤖", layout="wide")
st.title("🤖 IntelliAssist AI: Smart Document Assistant")

with st.sidebar:
    st.header("📂 Upload Your Documents")
    uploaded_files = st.file_uploader("Upload PDF files", type=['pdf'], accept_multiple_files=True)
    
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing your documents..."):
                raw_text = get_pdf_text(uploaded_files)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("Documents processed and vector database created!")
        else:
            st.error("Please upload a file first.")

st.header("Chat with your Data")

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Chat Input Area
if prompt := st.chat_input("Ask a question or request a summary of your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate and display AI Response
    with st.chat_message("assistant"):
        if os.path.exists("faiss_index"):
            with st.spinner("Thinking..."):
                reply = get_response(prompt)
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            st.warning("Please upload and process a document in the sidebar first!")