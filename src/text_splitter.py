from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from .pdf_processong import documents
except ImportError:
    from pdf_processong import documents


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
