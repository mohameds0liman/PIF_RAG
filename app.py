import streamlit as st


st.set_page_config(page_title="PIF RAG Chatbot", layout="centered")
st.title("PIF RAG Chatbot")
st.caption("Ask questions about the PIF Annual Report.")


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello. Ask me anything about the PIF annual report.",
        }
    ]

if "rag_answer_fn" not in st.session_state:
    st.session_state.rag_answer_fn = None


def load_answer_function():
    from src.rag_pipeline import get_answer

    return get_answer


if st.button("Clear Chat"):
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Chat reset. Ask a new question.",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Type your question here...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                if st.session_state.rag_answer_fn is None:
                    st.session_state.rag_answer_fn = load_answer_function()

                answer = st.session_state.rag_answer_fn(question)
                if not answer:
                    answer = "No answer was returned."
            except Exception as exc:
                answer = (
                    "I could not get an answer from the RAG pipeline.\n\n"
                    "Please check that Ollama is running and required models are available.\n"
                    "Also rebuild the index if embeddings changed: `python src/vectorstore.py`.\n\n"
                    f"Error details: `{exc}`"
                )

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
