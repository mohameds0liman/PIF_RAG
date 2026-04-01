import os
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


EMBEDDING_MODEL = "nomic-embed-text-v2-moe:latest"
CHAT_MODEL = "llama3.1:8b"
COLLECTION_NAME = "pif_rag"

llm_embedd = OllamaEmbeddings(model=EMBEDDING_MODEL)
llm = ChatOllama(model=CHAT_MODEL, temperature=0)

current_path = os.path.dirname(os.path.abspath(__file__))
dir = os.path.join(current_path, "../VectorDB")
# Load the vector DB from the folder
vectordb = Chroma(
    persist_directory=dir,
    embedding_function=llm_embedd,
    collection_name=COLLECTION_NAME,
)

# Create a retriever
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

qna_template = """Answer the next question using the provided context.
If the answer is not contained in the context, say 'NO ANSWER IS AVAILABLE'.
Respond to casual conversations such as greetings or other similar exchanges.
### Context:
{context}

### Question:
{question}

### Answer:
"""

qna_prompt = PromptTemplate(template=qna_template, input_variables=["context", "question"])


chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | qna_prompt
    | llm
    | StrOutputParser()
)


def get_answer(question):
    try:
        return chain.invoke(question)
    except Exception as exc:
        if "Collection expecting embedding with dimension" in str(exc):
            raise RuntimeError(
                "Embedding mismatch between current model and VectorDB. "
                "Run `python src/vectorstore.py` to rebuild the index."
            ) from exc
        raise
