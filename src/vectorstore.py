import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

try:
    from .text_splitter import chunks
except ImportError:
    from text_splitter import chunks

EMBEDDING_MODEL = "nomic-embed-text-v2-moe:latest"
COLLECTION_NAME = "pif_rag"

llm_embedd = OllamaEmbeddings(model=EMBEDDING_MODEL)
current_path = os.path.dirname(os.path.abspath(__file__))
dir = os.path.join(current_path, "../VectorDB")
vectordb = Chroma.from_documents(
    chunks,
    llm_embedd,
    persist_directory=dir,
    collection_name=COLLECTION_NAME,
)
