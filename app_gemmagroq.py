"""
Streamlit UI for Gemma Groq PDF Q&A System
A beautiful, interactive interface for document question-answering with Gemma via Groq API
"""

import streamlit as st
import os
from dotenv import load_dotenv
import tempfile
import json
from datetime import datetime
from pathlib import Path

# Import the PDF Chat system
from gemmagroqpdf import GemmaGroqPDFChat

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="📚 Gemma Groq PDF Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        color: white;
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        display: flex;
        gap: 10px;
    }
    
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
    }
    
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    
    /* Document card styling */
    .doc-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        border: 1px solid #e0e0e0;
    }
    
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
        margin-right: 10px;
    }
    
    .status-success {
        background-color: #4caf50;
        color: white;
    }
    
    .status-info {
        background-color: #2196f3;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'pdf_chat' not in st.session_state:
    st.session_state.pdf_chat = None
    st.session_state.initialized = False

if 'chat_messages' not in st.session_state:
    st.session_state.chat_messages = []

if 'documents_loaded' not in st.session_state:
    st.session_state.documents_loaded = []

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/300x100?text=Gemma+Groq+PDF", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings & Configuration")
    
    # Model selection
    model_options = {
        "Gemma 7B (Fast & Efficient)": "gemma-7b-it",
        "Gemma 9B (Balanced)": "gemma-9b-it",
        "Gemma 27B (Most Capable)": "gemma2-27b-it",
        "Llama 3.1 8B (Instant)": "llama-3.1-8b-instant",
        "Llama 3.1 70B (Powerful)": "llama-3.1-70b-versatile",
    }
    
    selected_model = st.selectbox(
        "🤖 Select Model",
        options=list(model_options.keys()),
        help="Choose the LLM model for responses"
    )
    
    # Embedding model selection
    embedding_options = {
        "MiniLM L6 (Fast)": "all-MiniLM-L6-v2",
        "MiniLM L12 (Balanced)": "all-MiniLM-L12-v2",
        "MPNET Base (Accurate)": "all-mpnet-base-v2",
    }
    
    selected_embedding = st.selectbox(
        "🔍 Embedding Model",
        options=list(embedding_options.keys()),
        help="Choose the model for semantic search"
    )
    
    # Advanced settings
    with st.expander("🔧 Advanced Settings"):
        chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap", min_value=50, max_value=500, value=200, step=50)
        temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
    
    # Initialize button
    if st.button("🚀 Initialize System", use_container_width=True):
        with st.spinner("Initializing Gemma Groq PDF Chat..."):
            try:
                st.session_state.pdf_chat = GemmaGroqPDFChat(
                    model_name=model_options[selected_model],
                    embedding_model_name=embedding_options[selected_embedding],
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                st.session_state.initialized = True
                st.success("✅ System initialized successfully!")
                st.balloons()
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Make sure GROQ_API_KEY is set in your .env file")
    
    st.markdown("---")
    st.markdown("### 📄 Document Management")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files"
    )
    
    if uploaded_files and st.session_state.initialized:
        if st.button("📤 Process Documents", use_container_width=True):
            with st.spinner("Processing documents..."):
                for uploaded_file in uploaded_files:
                    try:
                        # Save to temporary file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(uploaded_file.getbuffer())
                            tmp_path = tmp_file.name
                        
                        # Add document
                        doc_id = st.session_state.pdf_chat.add_document(
                            tmp_path,
                            doc_name=uploaded_file.name
                        )
                        st.session_state.documents_loaded.append(uploaded_file.name)
                        st.success(f"✅ Added: {uploaded_file.name}")
                        
                        # Cleanup
                        os.unlink(tmp_path)
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
    
    # Show loaded documents
    if st.session_state.documents_loaded:
        st.markdown("#### 📚 Loaded Documents")
        for idx, doc in enumerate(st.session_state.documents_loaded):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"✓ {doc}")
            with col2:
                if st.button("✕", key=f"remove_doc_{idx}"):
                    st.session_state.documents_loaded.pop(idx)
                    st.rerun()
    
    # Document info
    if st.session_state.initialized and st.session_state.pdf_chat:
        with st.expander("📊 System Info"):
            info = st.session_state.pdf_chat.get_document_info()
            st.json(info)
    
    # Chat history export
    if st.session_state.chat_messages:
        if st.button("💾 Export Chat History", use_container_width=True):
            history_json = json.dumps(st.session_state.chat_messages, indent=2)
            st.download_button(
                label="📥 Download JSON",
                data=history_json,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    # Reset button
    if st.button("🔄 Reset All", use_container_width=True):
        if st.session_state.pdf_chat:
            st.session_state.pdf_chat.reset()
        st.session_state.chat_messages = []
        st.session_state.documents_loaded = []
        st.success("✅ System reset!")
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    **Gemma Groq PDF Q&A**
    
    An intelligent document search and question-answering system powered by:
    - 🤖 Gemma models via Groq API
    - 🔍 Semantic search with FAISS
    - 📚 PDF document processing
    
    **Features:**
    - Multi-document support
    - Real-time streaming responses
    - Chat history management
    - Context retrieval tracking
    """)

# Main content area
if not st.session_state.initialized:
    st.markdown("""
    <div class="header-container">
        <h1>📚 Gemma Groq PDF Q&A System</h1>
        <p>An intelligent document question-answering system powered by Gemma and Groq API</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🚀 Quick Start
        1. Configure settings in sidebar
        2. Click "Initialize System"
        3. Upload PDF documents
        4. Start asking questions!
        """)
    
    with col2:
        st.markdown("""
        ### ✨ Features
        - **RAG Architecture**: Context-aware answers
        - **Multi-Doc**: Search across multiple PDFs
        - **Streaming**: Real-time responses
        - **History**: Track your conversations
        """)
    
    with col3:
        st.markdown("""
        ### 🔑 Requirements
        - GROQ_API_KEY in .env
        - PDF documents to analyze
        - Internet connection for API calls
        """)
    
    st.info("👈 Click 'Initialize System' in the sidebar to get started!")

else:
    st.markdown("""
    <div class="header-container">
        <h1>💬 Chat with Your Documents</h1>
        <p>Ask questions about your uploaded PDF documents</p>
    </div>
    """, unsafe_allow_html=True)
    
    if not st.session_state.documents_loaded:
        st.warning("📌 No documents loaded yet. Please upload and process PDF files in the sidebar.")
    else:
        # Chat interface
        st.markdown("### 🗨️ Conversation")
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_messages:
                if message["role"] == "user":
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <div><strong>👤 You:</strong></div>
                        <div>{message['content']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message assistant-message">
                        <div><strong>🤖 Assistant:</strong></div>
                        <div>{message['content']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show metadata if available
                    if "retrieved_chunks" in message:
                        with st.expander(f"📖 Context ({message['retrieved_chunks']} chunks retrieved)"):
                            scores_text = ", ".join([f"{score:.3f}" for score in message.get('relevance_scores', [])])
                            st.caption(f"Relevance scores: {scores_text}")
        
        # Input area
        st.markdown("---")
        col1, col2 = st.columns([0.9, 0.1])
        
        with col1:
            user_input = st.text_input(
                "Ask a question about your documents:",
                placeholder="What are the main points discussed?",
                label_visibility="collapsed"
            )
        
        with col2:
            send_button = st.button("📤 Send", use_container_width=True)
        
        if send_button and user_input:
            with st.spinner("🤔 Thinking..."):
                try:
                    # Get response
                    response = st.session_state.pdf_chat.ask(user_input, stream=False)
                    
                    # Add to chat history
                    st.session_state.chat_messages.append({
                        "role": "user",
                        "content": user_input,
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.now().isoformat(),
                        "retrieved_chunks": 5,
                    })
                    
                    st.success("✅ Response generated!")
                    st.rerun()
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("💡 Check that your GROQ_API_KEY is valid and you have internet connection")
        
        # Quick question suggestions
        st.markdown("---")
        st.markdown("### 💡 Suggested Questions")
        
        suggestions = [
            "What are the main topics discussed?",
            "Summarize the key findings",
            "What are the conclusions?",
            "What data or statistics are mentioned?"
        ]
        
        cols = st.columns(2)
        for idx, suggestion in enumerate(suggestions):
            with cols[idx % 2]:
                if st.button(suggestion, use_container_width=True):
                    st.session_state.user_input = suggestion
                    st.rerun()
        
        # Statistics
        st.markdown("---")
        st.markdown("### 📊 Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("💬 Messages", len(st.session_state.chat_messages))
        
        with col2:
            st.metric("📄 Documents", len(st.session_state.documents_loaded))
        
        with col3:
            info = st.session_state.pdf_chat.get_document_info()
            st.metric("🔀 Chunks", info["total_chunks"])
        
        with col4:
            st.metric("🔄 Questions Asked", len([m for m in st.session_state.chat_messages if m["role"] == "user"]))

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
    <p>Powered by Gemma, Groq API, and Streamlit | 2026</p>
</div>
""", unsafe_allow_html=True)
