# Simple RAG System with Ollama

A lightweight Retrieval-Augmented Generation (RAG) system using local LLMs via Ollama, FAISS for vector storage, and environment-based configuration.

## Features

- 🤖 **Local LLM** - Uses Ollama for both generation and embeddings (no API keys needed)
- 💾 **FAISS Vector Store** - Fast similarity search with persistent storage
- ⚙️ **Environment Config** - Easy setup via `.env` file
- 🔍 **Smart Caching** - Automatically loads existing index (10-20× faster on subsequent runs)
- 📝 **Interactive Mode** - Ask questions in real-time

## Quick Start

### 1. Prerequisites

```bash
# Install Ollama from https://ollama.ai
# Pull required models
ollama pull gemma3:4b
ollama pull dengcao/Qwen3-Embedding-4B:Q8_0
```

### 2. Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env
# Edit .env with your preferred settings

# Run the system
python rag_system.py
```

## Configuration

All settings are in the `.env` file:

```env
# Ollama Configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_GENERATION_MODEL=gemma3:4b
OLLAMA_EMBEDDING_MODEL=dengcao/Qwen3-Embedding-4B:Q8_0

# Document Configuration
DOCUMENT_PATH=sample_document.txt

# RAG Configuration
CHUNK_SIZE=500              # Size of text chunks
CHUNK_OVERLAP=50            # Overlap between chunks
RETRIEVAL_K=3               # Number of chunks to retrieve

# Storage
FAISS_INDEX_PATH=faiss_index
FORCE_REBUILD=false         # Set to true to rebuild index
```

### Configuration Tips

**For better accuracy:**
- Increase `CHUNK_SIZE` (800-1000)
- Increase `RETRIEVAL_K` (5-8)
- Increase `CHUNK_OVERLAP` (100-150)

**For faster performance:**
- Decrease `CHUNK_SIZE` (300-500)
- Decrease `RETRIEVAL_K` (2-3)
- Decrease `CHUNK_OVERLAP` (30-50)

## Usage

### Basic Usage

```python
python rag_system.py
```

The system will:
1. Load configuration from `.env`
2. Check for existing FAISS index (loads if available)
3. If no index exists, ingest the document
4. Run example queries
5. Enter interactive mode

### Using Your Own Document

1. Add your `.txt` file to the project folder
2. Update `.env`:
   ```env
   DOCUMENT_PATH=your_document.txt
   ```
3. Delete the old index: `Remove-Item -Recurse faiss_index`
4. Run: `python rag_system.py`

### Using Different Models

```env
# Update in .env
OLLAMA_GENERATION_MODEL=llama3
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

Make sure to pull the models first:
```bash
ollama pull llama3
ollama pull nomic-embed-text
```

## How It Works

1. **Document Ingestion**: Reads text file and splits into chunks
2. **Embedding Creation**: Converts chunks to vectors using Ollama embedding model
3. **Vector Storage**: Stores embeddings in FAISS for fast retrieval
4. **Query Processing**: 
   - Embeds user question
   - Retrieves similar chunks from FAISS
   - Sends context + question to Ollama LLM
   - Returns generated answer

## Project Structure

```
RAG Workshop/
├── rag_system.py          # Main application
├── sample_document.txt    # Example document
├── requirements.txt       # Python dependencies
├── .env                   # Your configuration
├── .env.example          # Configuration template
├── .gitignore            # Git ignore rules
├── README.md             # This file
└── faiss_index/          # Vector database (auto-generated)
```

## Dependencies

- `langchain` - RAG framework
- `langchain-community` - Community integrations
- `faiss-cpu` - Vector similarity search
- `ollama` - Python client for Ollama
- `python-dotenv` - Environment variable management

## Model Specifications

### Default Models

**Gemma3:4b (Generation)**
- Context: 131,072 tokens (~98K words)
- Parameters: 4.3B
- Quantization: Q4_0_M

**Qwen3-Embedding-4B (Embeddings)**
- Embedding dimensions: 2,560
- Context: 40,960 tokens
- Quantization: Q8_0

These models are powerful enough to handle:
- Large chunks (800-1200 characters)
- Multiple retrievals (5-10 chunks)
- Complex documents

## Troubleshooting

### Ollama Connection Error
```bash
# Check Ollama is running
ollama list

# Test connection
ollama run gemma3:4b "Hello"
```

### Slow Performance
- First run is slower (building index)
- Subsequent runs are fast (loading cached index)
- Delete `faiss_index/` to rebuild

### Memory Issues
- Models need ~8-10 GB RAM total
- Reduce `RETRIEVAL_K` to lower memory usage
- Use smaller models if needed

### Poor Answer Quality
- Increase `RETRIEVAL_K` for more context
- Increase `CHUNK_OVERLAP` for better continuity
- Try larger `CHUNK_SIZE` for more context per chunk
- Ensure document is relevant to your questions

## Examples

Based on the sample AI document:

```
Q: What is Artificial Intelligence?
A: Artificial Intelligence (AI) is a branch of computer science that aims 
   to create machines capable of intelligent behavior...

Q: When was AI founded?
A: The field of AI was founded in 1956 at a conference at Dartmouth College.

Q: What are applications of AI in healthcare?
A: Diagnosis assistance, drug discovery, and personalized medicine.
```

## Advanced Usage

### Force Rebuild Index

```bash
# Option 1: Delete index folder
Remove-Item -Recurse faiss_index

# Option 2: Set in .env
FORCE_REBUILD=true
```

### Custom Chunk Settings

For technical documents:
```env
CHUNK_SIZE=800
CHUNK_OVERLAP=100
RETRIEVAL_K=5
```

For narrative text:
```env
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RETRIEVAL_K=3
```

## Performance

- **First run**: ~5-10 seconds (building index)
- **Subsequent runs**: ~0.5-1 second (loading cache)
- **Query time**: 2-5 seconds per question
- **Memory usage**: 8-16 GB RAM recommended

## License

This is an educational project. Feel free to modify and use as needed.

## Notes

- All processing is 100% local (no internet required after setup)
- No API keys or subscriptions needed
- Complete privacy - your documents never leave your machine
- Zero ongoing costs

---

**Need help?** Check your `.env` configuration and ensure Ollama is running with the required models installed.
