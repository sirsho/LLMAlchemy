"""
End-to-End Document Q&A using Google Gemma and Groq API
This module provides a comprehensive solution for question-answering on PDF documents
using Google Gemma models via Groq API with RAG (Retrieval-Augmented Generation).
"""

from dotenv import load_dotenv
load_dotenv()

import os
import tempfile
import uuid
from typing import List, Optional, Tuple
import json
from datetime import datetime

from groq import Groq
import PyPDF2
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


class GemmaGroqPDFChat:
    """
    A RAG-based document Q&A system using Google Gemma models via Groq API.
    
    Features:
    - PDF document processing and text extraction
    - Semantic search using sentence embeddings
    - Context-aware question answering with chat history
    - Multi-document support
    - Streaming responses for real-time interaction
    """
    
    GROQ_MODELS = {
        "Gemma 7B (Fast & Efficient)": "gemma-7b-it",
        "Gemma 9B (Balanced)": "gemma-9b-it",
        "Gemma 27B (Most Capable)": "gemma2-27b-it",
        "Llama 3.1 8B (Instant)": "llama-3.1-8b-instant",
        "Llama 3.1 70B (Powerful)": "llama-3.1-70b-versatile",
        "default": "gemma2-27b-it"
    }
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize the Gemma Groq PDF Chat system.
        
        Args:
            model_name: Groq model to use (default: Mixtral 8x7B)
            embedding_model_name: Model for semantic embeddings
            chunk_size: Number of characters per document chunk
            chunk_overlap: Overlap between chunks for context preservation
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model_name = embedding_model_name
        
        # Initialize Groq client
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is required.")
        
        self.client = Groq(api_key=self.api_key)
        self.model_name = model_name or self.GROQ_MODELS["default"]
        
        # Initialize embeddings model
        self.embeddings_model = SentenceTransformer(self.embedding_model_name)
        
        # Storage for documents and metadata
        self.documents = []
        self.document_chunks: List[str] = []
        self.chunk_embeddings: Optional[np.ndarray] = None
        self.embeddings_index: Optional[faiss.IndexFlatL2] = None
        self.chat_history: List[dict] = []
        self.document_metadata: dict = {}
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text from the PDF
        """
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    text += f"\n--- Page {page_num + 1} ---\n"
                    text += page.extract_text()
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            raise
        
        return text
    
    def chunk_text(self, text: str, doc_id: str) -> List[str]:
        """
        Split text into overlapping chunks for better retrieval.
        
        Args:
            text: Text to chunk
            doc_id: Document identifier
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        
        return chunks
    
    def add_document(self, pdf_path: str, doc_name: Optional[str] = None) -> str:
        """
        Add a PDF document to the knowledge base.
        
        Args:
            pdf_path: Path to the PDF file
            doc_name: Optional name for the document
            
        Returns:
            Document ID
        """
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)
        doc_id = doc_name or f"doc_{uuid.uuid4().hex[:8]}"
        
        # Store document info
        self.documents.append(text)
        self.document_metadata[doc_id] = {
            "name": doc_name or os.path.basename(pdf_path),
            "path": pdf_path,
            "added_at": datetime.now().isoformat(),
            "text_length": len(text)
        }
        
        # Create chunks and build embeddings index
        chunks = self.chunk_text(text, doc_id)
        self.document_chunks.extend(chunks)
        
        self._build_embeddings_index()
        
        print(f"✓ Document '{doc_id}' added successfully ({len(chunks)} chunks)")
        return doc_id
    
    def _build_embeddings_index(self) -> None:
        """Build or rebuild the FAISS index with current document chunks."""
        if not self.document_chunks:
            print("No chunks available for indexing")
            return
        
        try:
            embeddings = self.embeddings_model.encode(
                self.document_chunks,
                show_progress_bar=False
            )
            self.chunk_embeddings = embeddings
            
            # Create or update FAISS index
            dimension = embeddings.shape[1]
            self.embeddings_index = faiss.IndexFlatL2(dimension)
            self.embeddings_index.add(embeddings.astype(np.float32))
            
            print(f"✓ Embeddings index built with {len(self.document_chunks)} chunks")
        except Exception as e:
            print(f"Error building embeddings index: {e}")
            raise
    
    def retrieve_context(self, query: str, top_k: int = 5) -> Tuple[List[str], List[float]]:
        """
        Retrieve relevant document chunks for a query.
        
        Args:
            query: User query
            top_k: Number of top chunks to retrieve
            
        Returns:
            Tuple of (retrieved_chunks, similarity_scores)
        """
        if self.embeddings_index is None or len(self.document_chunks) == 0:
            raise RuntimeError("No documents loaded. Add documents first using add_document()")
        
        # Encode query
        query_embedding = self.embeddings_model.encode([query])[0]
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Search in index
        distances, indices = self.embeddings_index.search(query_embedding, top_k)
        
        retrieved_chunks = [self.document_chunks[idx] for idx in indices[0]]
        similarity_scores = distances[0].tolist()
        
        return retrieved_chunks, similarity_scores
    
    def _format_context(self, chunks: List[str]) -> str:
        """Format retrieved chunks into a context string."""
        context = "\n\n---\n\n".join(chunks)
        return f"CONTEXT:\n{context}"
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build the RAG prompt with context and query."""
        system_prompt = """You are a helpful AI assistant specialized in answering questions about documents.
Use the provided context to answer questions accurately and concisely.
If the answer is not in the context, say "I don't have enough information in the provided documents to answer this question."
Always be factual and cite relevant information from the context when possible."""
        
        prompt = f"""{system_prompt}

{context}

QUESTION: {query}

ANSWER:"""
        
        return prompt
    
    def ask(self, query: str, stream: bool = False) -> str:
        """
        Ask a question about the documents.
        
        Args:
            query: The question to ask
            stream: Whether to stream the response
            
        Returns:
            The answer from Gemma model
        """
        # Retrieve relevant context
        retrieved_chunks, scores = self.retrieve_context(query)
        context = self._format_context(retrieved_chunks)
        
        # Build prompt
        prompt = self._build_prompt(query, context)
        
        # Add to chat history
        self.chat_history.append({
            "role": "user",
            "content": query,
            "timestamp": datetime.now().isoformat()
        })
        
        # Get response from Groq
        try:
            if stream:
                # Streaming response
                response_text = ""
                print("\nAssistant: ", end="", flush=True)
                
                stream_response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=1024,
                    stream=True
                )
                
                for chunk in stream_response:
                    if chunk.choices[0].delta.content:
                        text = chunk.choices[0].delta.content
                        response_text += text
                        print(text, end="", flush=True)
                
                print()  # New line after streaming
            else:
                # Non-streaming response
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=1024,
                    stream=False
                )
                response_text = response.choices[0].message.content
            
            # Add to chat history
            self.chat_history.append({
                "role": "assistant",
                "content": response_text,
                "timestamp": datetime.now().isoformat(),
                "retrieved_chunks": len(retrieved_chunks),
                "relevance_scores": scores
            })
            
            return response_text
            
        except Exception as e:
            print(f"Error getting response from Groq: {e}")
            raise
    
    def chat(self, query: str, stream: bool = True) -> str:
        """
        Interactive chat interface (alias for ask with streaming).
        
        Args:
            query: User input
            stream: Whether to stream the response
            
        Returns:
            Assistant response
        """
        return self.ask(query, stream=stream)
    
    def get_chat_history(self) -> List[dict]:
        """Get the complete chat history."""
        return self.chat_history
    
    def clear_chat_history(self) -> None:
        """Clear the chat history."""
        self.chat_history = []
    
    def get_document_info(self) -> dict:
        """Get information about loaded documents."""
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.document_chunks),
            "documents": self.document_metadata,
            "embedding_model": self.embedding_model_name,
            "groq_model": self.model_name
        }
    
    def export_chat_history(self, filepath: str) -> None:
        """Export chat history to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.chat_history, f, indent=2)
        print(f"✓ Chat history exported to {filepath}")
    
    def reset(self) -> None:
        """Reset all documents and chat history."""
        self.documents = []
        self.document_chunks = []
        self.chunk_embeddings = None
        self.embeddings_index = None
        self.chat_history = []
        self.document_metadata = {}
        print("✓ System reset complete")


def main():
    """
    Example usage of the Gemma Groq PDF Chat system.
    """
    print("=" * 60)
    print("Gemma Groq PDF Q&A System")
    print("=" * 60)
    
    try:
        # Initialize the system
        pdf_chat = GemmaGroqPDFChat()
        print("✓ System initialized successfully")
        print(f"✓ Using model: {pdf_chat.model_name}")
        print()
        
        # Example: Add documents (replace with your PDF paths)
        print("To use this system:")
        print("1. Create an instance: pdf_chat = GemmaGroqPDFChat()")
        print("2. Add documents: pdf_chat.add_document('path/to/document.pdf')")
        print("3. Ask questions: pdf_chat.ask('Your question here')")
        print()
        print("Example:")
        print("  pdf_chat = GemmaGroqPDFChat()")
        print("  pdf_chat.add_document('research_paper.pdf')")
        print("  answer = pdf_chat.ask('What are the main findings?')")
        print()
        print("For more info, check document details:")
        info = pdf_chat.get_document_info()
        print(json.dumps(info, indent=2))
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
