"""
Simple RAG System using Ollama and FAISS
This system ingests a text document and answers questions based on its content.
"""

import os
from typing import List
from dotenv import load_dotenv
import ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

# Load environment variables
load_dotenv()


class SimpleRAG:
    def __init__(
        self, 
        ollama_model: str = None, 
        embedding_model: str = None,
        ollama_host: str = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
        faiss_index_path: str = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            ollama_model: The Ollama model to use for generation (defaults to env variable)
            embedding_model: The Ollama embedding model to use (defaults to env variable)
            ollama_host: The Ollama server host (defaults to env variable)
            chunk_size: Size of text chunks (defaults to env variable)
            chunk_overlap: Overlap between chunks (defaults to env variable)
            faiss_index_path: Path to save FAISS index (defaults to env variable)
        """
        # Load from environment variables with fallback defaults
        self.ollama_model = ollama_model or os.getenv("OLLAMA_GENERATION_MODEL", "gemma3:4b")
        self.embedding_model = embedding_model or os.getenv("OLLAMA_EMBEDDING_MODEL", "dengcao/Qwen3-Embedding-4B:Q8_0")
        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.faiss_index_path = faiss_index_path or os.getenv("FAISS_INDEX_PATH", "faiss_index")
        self.vectorstore = None
        
        # Get chunk configuration
        chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", "500"))
        chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", "50"))
        
        # Initialize embeddings model from Ollama
        print(f"Loading embedding model: {self.embedding_model}")
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.ollama_host
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        print(f"RAG system initialized")
        print(f"  - Generation model: {self.ollama_model}")
        print(f"  - Embedding model: {self.embedding_model}")
        print(f"  - Ollama host: {self.ollama_host}")
        print(f"  - Chunk size: {chunk_size}, Overlap: {chunk_overlap}")
    
    def load_existing_index(self) -> bool:
        """
        Try to load an existing FAISS index.
        
        Returns:
            True if index was loaded successfully, False otherwise
        """
        try:
            if os.path.exists(self.faiss_index_path):
                print(f"\nFound existing FAISS index at: {self.faiss_index_path}")
                self.vectorstore = FAISS.load_local(
                    self.faiss_index_path, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print("✓ Loaded existing FAISS index successfully")
                return True
        except Exception as e:
            print(f"⚠ Could not load existing index: {e}")
        return False
    
    def ingest_document(self, file_path: str, force_rebuild: bool = False):
        """
        Ingest a text document into the vector store.
        
        Args:
            file_path: Path to the text file to ingest
            force_rebuild: If True, rebuild index even if it exists
        """
        # Try to load existing index first
        if not force_rebuild and self.load_existing_index():
            print(f"Using existing index. To rebuild, delete '{self.faiss_index_path}' or use force_rebuild=True")
            return
        
        print(f"\nIngesting document: {file_path}")
        
        # Read the document
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Split into chunks
        chunks = self.text_splitter.split_text(text)
        print(f"Split document into {len(chunks)} chunks")
        
        # Create Document objects
        documents = [Document(page_content=chunk) for chunk in chunks]
        
        # Create vector store
        print("Creating FAISS vector store...")
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Save the vector store
        self.vectorstore.save_local(self.faiss_index_path)
        print(f"Document ingestion complete! Index saved to: {self.faiss_index_path}")
    
    def retrieve_context(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieve relevant context from the vector store.
        
        Args:
            query: The user's question
            k: Number of relevant chunks to retrieve
            
        Returns:
            List of relevant text chunks
        """
        if self.vectorstore is None:
            raise ValueError("No document has been ingested yet!")
        
        # Perform similarity search
        docs = self.vectorstore.similarity_search(query, k=k)
        contexts = [doc.page_content for doc in docs]
        
        return contexts
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """
        Generate an answer using Ollama based on the retrieved context.
        
        Args:
            query: The user's question
            context: List of relevant text chunks
            
        Returns:
            Generated answer
        """
        # Combine context
        combined_context = "\n\n".join(context)
        
        # Create prompt
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say "I don't have enough information to answer that question."

Context:
{combined_context}

Question: {query}

Answer:"""
        
        # Generate response using Ollama
        try:
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt
            )
            return response['response']
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def query(self, question: str, k: int = 3, verbose: bool = True) -> str:
        """
        Complete RAG pipeline: retrieve context and generate answer.
        
        Args:
            question: The user's question
            k: Number of relevant chunks to retrieve
            verbose: Whether to print retrieved context
            
        Returns:
            Generated answer
        """
        print(f"\nQuestion: {question}")
        
        # Retrieve context
        print(f"Retrieving top {k} relevant chunks...")
        context = self.retrieve_context(question, k=k)
        
        if verbose:
            print("\n--- Retrieved Context ---")
            for i, ctx in enumerate(context, 1):
                print(f"\nChunk {i}:")
                print(ctx[:200] + "..." if len(ctx) > 200 else ctx)
            print("\n--- End Context ---\n")
        
        # Generate answer
        print("Generating answer...")
        answer = self.generate_answer(question, context)
        
        return answer


def main():
    """
    Main function to demonstrate the RAG system.
    """
    print("=" * 60)
    print("Simple RAG System with Ollama")
    print("=" * 60)
    
    # Initialize RAG system (loads configuration from .env file)
    rag = SimpleRAG()
    
    # Ingest document
    document_path = os.getenv("DOCUMENT_PATH", "sample_document.txt")
    if not os.path.exists(document_path):
        print(f"Error: {document_path} not found!")
        return
    
    rag.ingest_document(document_path)
    
    # Example queries
    questions = [
        "What is Artificial Intelligence?",
        "When was the field of AI founded?",
        "What are some applications of AI in healthcare?",
        "What is the difference between Machine Learning and Deep Learning?",
    ]
    
    print("\n" + "=" * 60)
    print("Running Example Queries")
    print("=" * 60)
    
    # Get retrieval K from environment
    k = int(os.getenv("RETRIEVAL_K", "3"))
    
    for question in questions:
        answer = rag.query(question, k=k, verbose=False)
        print(f"\nQ: {question}")
        print(f"A: {answer}")
        print("-" * 60)
    
    # Interactive mode
    print("\n" + "=" * 60)
    print("Interactive Mode (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        user_question = input("\nYour question: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not user_question:
            continue
        
        answer = rag.query(user_question, k=k, verbose=False)
        print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
