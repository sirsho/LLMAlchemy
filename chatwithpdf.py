from dotenv import load_dotenv
load_dotenv()

import os
import tempfile
import uuid
from typing import List, Optional

import streamlit as st
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
import PyPDF2
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


class PDFChatWithGemini:
    def __init__(self, model_name: Optional[str] = None, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("GOOGLE_API_KEY is required to use the PDF chat.")

        genai.configure(api_key=self.api_key)
        self.available_models = list(genai.list_models())
        self.model_name = model_name or self._pick_default_model()
        self.llm = genai.GenerativeModel(self.model_name)

        self.documents = []
        self.chat_history: List[dict] = []
        self.embeddings_index = None
        self.embeddings_model = SentenceTransformer(self.embedding_model_name)

    def _pick_default_model(self) -> str:
        supported = [
            m for m in self.available_models
            if any(method in ("generateContent", "generate_content") for method in m.supported_generation_methods)
        ]
        if not supported:
            raise RuntimeError(
                "No available Gemini model supports generate_content/generateContent. "
                "Check your API version and run genai.list_models() to choose a supported model."
            )

        preferred = [
            "models/gemini-flash-latest",
            "models/gemini-2.5-flash",
            "models/gemini-pro-latest",
            "models/gemini-2.5-pro",
            "models/gemini-2.0-flash",
        ]
        for name in preferred:
            for model in supported:
                if model.name == name:
                    return name
        # Avoid models that might hit limits quickly
        avoided = ["models/gemini-3.1-pro", "models/gemini-3-pro-preview"]
        for model in supported:
            if model.name not in avoided:
                return model.name
        return supported[0].name

    def _load_pdf(self, uploaded_file) -> List[dict]:
        """Extract text from an uploaded PDF file."""
        temp_name = f"{uuid.uuid4()}.pdf"
        temp_path = os.path.join(tempfile.gettempdir(), temp_name)
        
        with open(temp_path, "wb") as buffer:
            buffer.write(uploaded_file.getbuffer())

        texts = []
        try:
            with open(temp_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        texts.append({
                            "content": text,
                            "source": f"{uploaded_file.name} (Page {page_num + 1})"
                        })
        finally:
            try:
                os.remove(temp_path)
            except:
                pass
        
        return texts

    def add_documents(self, uploaded_files: List[object]) -> int:
        """Add and index documents from uploaded PDF files."""
        new_docs = []
        for uploaded_file in uploaded_files:
            pages = self._load_pdf(uploaded_file)
            new_docs.extend(pages)

        if not new_docs:
            return 0

        self.documents.extend(new_docs)
        self._build_index()
        return len(new_docs)

    def _build_index(self) -> None:
        """Build FAISS index from documents."""
        if not self.documents:
            raise RuntimeError("No PDF documents available for indexing.")

        # Extract content and generate embeddings
        texts = [doc["content"] for doc in self.documents]
        embeddings = self.embeddings_model.encode(texts)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.embeddings_index = faiss.IndexFlatL2(dimension)
        self.embeddings_index.add(np.array(embeddings).astype(np.float32))

    def _retrieve_relevant_docs(self, query: str, k: int = 4) -> List[dict]:
        """Retrieve the most relevant documents for a query."""
        if self.embeddings_index is None:
            return []
        
        query_embedding = self.embeddings_model.encode([query])
        distances, indices = self.embeddings_index.search(
            np.array(query_embedding).astype(np.float32), k
        )
        
        relevant_docs = []
        for idx in indices[0]:
            if idx < len(self.documents):
                relevant_docs.append(self.documents[idx])
        
        return relevant_docs

    def ask(self, query: str) -> dict:
        """Ask a question about the uploaded PDFs."""
        if not self.documents:
            raise RuntimeError("PDF documents are not indexed yet. Upload files first.")

        try:
            # Retrieve relevant documents
            relevant_docs = self._retrieve_relevant_docs(query, k=4)
            
            if not relevant_docs:
                answer = "I couldn't find relevant information in the uploaded documents."
                self.chat_history.append({"question": query, "answer": answer, "sources": []})
                return {"answer": answer, "sources": []}
            
            # Build context from relevant documents
            context = "\n\n---\n\n".join([
                f"Source: {doc['source']}\n\n{doc['content'][:500]}"
                for doc in relevant_docs
            ])
            
            # Create prompt for Gemini
            prompt = f"""You are a helpful assistant that answers questions based on the provided documents.

Here are relevant excerpts from the documents:

{context}

User question: {query}

Please answer the question based on the provided document excerpts. If the answer is not found in the documents, say so."""
            
            # Get response from Gemini
            response = self.llm.generate_content(prompt)
            answer = getattr(response, "text", str(response))
            
            self.chat_history.append({
                "question": query,
                "answer": answer,
                "sources": relevant_docs
            })
            
            return {"answer": answer, "sources": relevant_docs}
        
        except ResourceExhausted:
            error_msg = (
                "Quota exceeded. Please wait, check your Gemini plan, or try again later."
            )
            self.chat_history.append({"question": query, "answer": error_msg, "sources": []})
            return {"answer": error_msg, "sources": []}
        except Exception as e:
            error_msg = f"Error processing your question: {str(e)}"
            self.chat_history.append({"question": query, "answer": error_msg, "sources": []})
            return {"answer": error_msg, "sources": []}

    def clear_history(self) -> None:
        """Clear chat history."""
        self.chat_history = []

    def clear_documents(self) -> None:
        """Clear all documents and reset the index."""
        self.documents = []
        self.embeddings_index = None
        self.clear_history()

    def get_history(self) -> List[dict]:
        """Get chat history."""
        return self.chat_history

    def get_document_count(self) -> int:
        """Get number of document pages loaded."""
        return len(self.documents)


PAGE_STYLE = """
<style>
    .pdf-chat-header {background: linear-gradient(135deg, #1F2937 0%, #111827 100%); padding: 26px 24px; border-radius: 24px; color: white;}
    .pdf-chat-title {font-size: 38px; font-weight: 800; margin: 0;}
    .pdf-chat-subtitle {color: #CAD5E1; margin: 8px 0 0; font-size: 16px;}
    .pdf-card {background: rgba(255,255,255,0.06); border: 1px solid rgba(148,163,184,0.18); border-radius: 22px; padding: 20px;}
    .pdf-tag {display: inline-block; background: rgba(59,130,246,0.15); color: #BFDBFE; padding: 6px 12px; border-radius: 999px; font-size: 12px; margin-right: 8px;}
    .message-user {background: #2563EB; color: white; border-radius: 20px 20px 4px 20px; padding: 16px; margin-bottom: 12px; max-width: 80%; margin-left: auto;}
    .message-assistant {background: #F8FAFC; color: #0F172A; border-radius: 20px 20px 20px 4px; padding: 16px; margin-bottom: 12px; max-width: 80%;}
    .message-source {background: #E2E8F0; color: #334155; border-radius: 16px; padding: 12px; margin-top: 8px; font-size: 13px;}
    .source-title {font-weight: 700; margin-bottom: 6px;}
</style>
"""


def render_history(chat_history: List[dict]) -> None:
    """Render chat history with sources."""
    for turn in chat_history:
        st.markdown(f"<div class='message-user'>{turn['question']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='message-assistant'>{turn['answer']}</div>", unsafe_allow_html=True)
        if turn["sources"]:
            with st.expander(f"Show {len(turn['sources'])} source(s)"):
                for source in turn["sources"]:
                    source_name = source.get("source", "source")
                    content = source.get("content", "")[:250].replace("\n", " ")
                    st.markdown(
                        f"<div class='message-source'><div class='source-title'>{source_name}</div>{content}...</div>",
                        unsafe_allow_html=True,
                    )


def app() -> None:
    st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)

    if "pdf_chat" not in st.session_state:
        st.session_state.pdf_chat = PDFChatWithGemini()

    pdf_chat: PDFChatWithGemini = st.session_state.pdf_chat

    st.markdown(
        "<div class='pdf-chat-header'><h1 class='pdf-chat-title'>Chat with PDF</h1>"
        "<p class='pdf-chat-subtitle'>Upload multiple PDF files and ask Gemini anything about the documents.</p></div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Upload & Control")
        pdf_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        
        if st.button("Upload and process PDFs"):
            if pdf_files:
                with st.spinner("Processing PDFs..."):
                    count = pdf_chat.add_documents(pdf_files)
                    st.success(f"Processed {count} PDF page(s) into the index.")
            else:
                st.warning("Please select at least one PDF file.")
        
        if st.button("Clear all documents"):
            pdf_chat.clear_documents()
            st.session_state.pop("last_answer", None)
            st.session_state.pop("last_sources", None)
            st.success("Document index cleared.")
        
        st.markdown("---")
        st.write("**Current model:**")
        st.write(f"`{pdf_chat.model_name}`")
        st.write(f"**Loaded pages:** {pdf_chat.get_document_count()}")
        st.write(
            "Upload PDFs, click 'Upload and process PDFs', then ask questions about them. "
            "The system will retrieve relevant excerpts and use Gemini to answer."
        )

    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Ask your documents")
        if pdf_chat.get_document_count() == 0:
            st.info("📁 Upload and process at least one PDF to start chatting.")
        else:
            st.success(f"✅ {pdf_chat.get_document_count()} page(s) loaded and indexed.")
        
        query = st.text_area("Enter your question", height=120, placeholder="What is this document about?")
        
        if st.button("Ask Gemini", type="primary"):
            if not query.strip():
                st.warning("Please type a question before submitting.")
            elif pdf_chat.get_document_count() == 0:
                st.warning("Please upload and process PDFs first.")
            else:
                with st.spinner("Thinking..."):
                    result = pdf_chat.ask(query.strip())
                    st.session_state.last_answer = result["answer"]
                    st.session_state.last_sources = result["sources"]

        if "last_answer" in st.session_state:
            st.markdown("### Response")
            st.markdown(f"{st.session_state.last_answer}")
            if st.session_state.last_sources:
                st.markdown("#### Referenced sources")
                for src in st.session_state.last_sources:
                    source_name = src.get("source", "source")
                    snippet = src.get("content", "")[:200].replace("\n", " ")
                    st.markdown(f"- **{source_name}**: {snippet}...")

    with col2:
        st.subheader("Chat history")
        if pdf_chat.chat_history:
            render_history(pdf_chat.chat_history)
        else:
            st.info("No chat history yet. Ask a question after processing PDFs.")


if __name__ == "__main__":
    app()
