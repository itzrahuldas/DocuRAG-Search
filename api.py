"""The same question answering as an HTTP API. Run: uvicorn api:app

Documents live in memory only: at most MAX_DOCUMENTS, the oldest is dropped first. There is no login. An ID
is a random number that nobody can guess, but anyone who reaches the server can upload and spend your Groq
quota. Keep it on your own computer, or put a login in front of it. Answers are plain text from a language
model: don't show them as HTML or Markdown without removing links and pictures.
"""

import logging
import uuid
from collections import OrderedDict
from threading import Lock
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from groq import GroqError
from pydantic import BaseModel, Field, StringConstraints

from src import models
from src.chain import ask_question
from src.ingestion import UnreadablePdf, process_uploaded_pdf
from src.search import DocumentIndex

MAX_DOCUMENTS = 20
MAX_BYTES = 50 * 1024 * 1024

app = FastAPI(title="DocuRAG-Search", description="Upload a PDF, ask questions, get answers with page numbers.")
documents: OrderedDict[str, DocumentIndex] = OrderedDict()
lock = Lock()


@app.middleware("http")
async def refuse_large_uploads(request: Request, call_next):
    """Look at the announced size first. Otherwise the whole file is read before anyone can say no."""
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "Send a Content-Length."}, 411)
        if int(size) > MAX_BYTES + 10_000:  # the form around the file needs a few bytes too
            return JSONResponse({"detail": "The file is larger than 50 MB."}, 413)
    return await call_next(request)


class Document(BaseModel):
    document_id: str
    name: str
    pages_with_text: int
    chunks: int


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)]
    history: list[Message] = Field(default=[], max_length=50, description="Earlier messages of this conversation")


class Source(BaseModel):
    page: int
    text: str


class Answer(BaseModel):
    answer: str
    pages: list[int]
    cited: bool = Field(description="True if the answer itself names these pages, false if they were only searched")
    sources: list[Source]


def chat_model():
    try:
        return models.get_chat_model()
    except models.MissingKey as error:
        raise HTTPException(503, str(error)) from error


def find_document(document_id: str) -> DocumentIndex:
    with lock:
        index = documents.get(document_id)
    if index is None:
        raise HTTPException(404, "Unknown document. It may have been dropped. Upload it again.")
    return index


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", status_code=201)
def upload(file: UploadFile) -> Document:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 50 MB.")
    name = file.filename or "document.pdf"
    try:
        chunks = process_uploaded_pdf(data, name)
    except UnreadablePdf as error:
        raise HTTPException(422, str(error)) from error
    try:
        models.load_search_models()
    except models.SearchModelMissing as error:
        raise HTTPException(503, str(error)) from error
    index = DocumentIndex(chunks)
    document_id = uuid.uuid4().hex
    with lock:
        documents[document_id] = index
        while len(documents) > MAX_DOCUMENTS:
            documents.popitem(last=False)
    pages = len({chunk.metadata["page"] for chunk in chunks})
    return Document(document_id=document_id, name=name, pages_with_text=pages, chunks=len(chunks))


@app.post("/documents/{document_id}/questions")
def ask(
    question: Question,
    index: Annotated[DocumentIndex, Depends(find_document)],
    model: Annotated[object, Depends(chat_model)],
) -> Answer:
    history = [message.model_dump() for message in question.history]
    try:
        result = ask_question(index, question.question, history, model=model)
    except (GroqError, models.NoAnswer) as error:
        logging.getLogger("docurag").exception("The question failed")
        raise HTTPException(502, models.explain(error)) from error
    sources = [Source(page=source.metadata["page"], text=source.page_content) for source in result["sources"]]
    return Answer(answer=result["answer"], pages=result["pages"], cited=result["cited"], sources=sources)


@app.delete("/documents/{document_id}", status_code=204)
def delete(document_id: str) -> None:
    with lock:
        if documents.pop(document_id, None) is None:
            raise HTTPException(404, "Unknown document.")
