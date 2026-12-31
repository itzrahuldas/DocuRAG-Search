"""Chat with a PDF. Run: streamlit run app.py"""

import logging

import streamlit as st

from src import models
from src.chain import ask_question
from src.ingestion import UnreadablePdf, process_uploaded_pdf
from src.search import DocumentIndex


def load_document(uploaded_file) -> None:
    """Build the index of this session. Nothing is written to disk, and no other session can reach it."""
    try:
        with st.spinner("Reading the PDF..."):
            chunks = process_uploaded_pdf(uploaded_file.getvalue(), uploaded_file.name)
            models.load_search_models()
            index = DocumentIndex(chunks)
    except (UnreadablePdf, models.SearchModelMissing) as error:
        st.error(str(error))
        index = None
    st.session_state.index = index
    st.session_state.file_id = uploaded_file.file_id
    st.session_state.messages = []


def without_pictures(text: str) -> str:
    """Switch off Markdown pictures and links with a hidden target. A plain address stays a link, shown in full.

    A browser loads a picture on its own. Text hidden in a PDF could make the model write a picture address
    that carries parts of the chat to a stranger.
    """
    return text.replace("[", "\\[")


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(without_pictures(message["content"]))
        if message.get("sources"):
            pages = ", ".join(map(str, message["pages"]))
            st.caption(f"Source: page {pages}" if message["cited"] else f"The answer names no page. Searched: page {pages}")
            with st.expander("Show the passages"):
                for source in message["sources"]:
                    st.markdown(f"**Page {source.metadata['page']}**")
                    st.text(source.page_content)


def main() -> None:
    st.set_page_config(page_title="DocuRAG-Search", page_icon="📄")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("index", None)
    st.session_state.setdefault("file_id", None)

    st.title("Chat with your PDF")
    if problem := models.setup_problem():
        st.error(problem)

    with st.sidebar:
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], help="At most 50 MB, with real text (not a scan)")
        if uploaded_file and uploaded_file.file_id != st.session_state.file_id:
            load_document(uploaded_file)
        elif not uploaded_file and st.session_state.file_id:
            st.session_state.update(index=None, file_id=None, messages=[])
        st.caption("Your document stays in this session's memory. It is gone when you close the page.")
        where = "runs on this computer" if models.provider() == "ollama" else "runs at Groq"
        st.caption(f"Model: {models.chat_model_name()}, {where}. Search: {models.search_mode()}.")

    if not st.session_state.index:
        st.info("Upload a PDF in the sidebar to start.")
        return

    for message in st.session_state.messages:
        show(message)

    question = st.chat_input("Ask something about the document")
    if question:
        asked = {"role": "user", "content": question}
        show(asked)
        try:
            with st.spinner("Searching and answering..."):
                result = ask_question(st.session_state.index, question, st.session_state.messages)
        except Exception as error:  # the chat must survive a failed call, for example a rate limit
            logging.getLogger("docurag").exception("The question failed")
            st.error(models.explain(error))
            return
        answered = {"role": "assistant", "content": result["answer"]}
        answered |= {name: result[name] for name in ("sources", "pages", "cited")}
        show(answered)
        st.session_state.messages += [asked, answered]


main()
