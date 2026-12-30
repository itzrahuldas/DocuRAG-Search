"""From an uploaded PDF to chunks of text that remember their page."""

import io

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError


class UnreadablePdf(ValueError):
    pass


def process_uploaded_pdf(data: bytes, filename: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """Split a PDF into chunks. A chunk never crosses a page, so its page number is always right."""
    try:
        texts = [page.extract_text() for page in PdfReader(io.BytesIO(data)).pages]
    except (PyPdfError, ValueError, KeyError, TypeError) as error:
        raise UnreadablePdf(f"{filename} is not a readable PDF, or it needs a password.") from error

    pages = [
        Document(page_content=text, metadata={"source": filename, "page": number})
        for number, text in enumerate(texts, start=1)
        if text.strip()
    ]
    if not pages:
        raise UnreadablePdf(f"{filename} has no text. A scanned PDF needs text recognition (OCR) first.")
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_documents(pages)
