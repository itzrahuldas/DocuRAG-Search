import io

import pytest
from conftest import PAGES, make_pdf
from pypdf import PdfWriter

from src import ingestion
from src.ingestion import UnreadablePdf, process_uploaded_pdf


def encrypted(data: bytes, password: str, algorithm: str) -> bytes:
    writer = PdfWriter(clone_from=io.BytesIO(data))
    writer.encrypt(password, "owner-password", algorithm=algorithm)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_chunks_carry_the_page_number_a_reader_sees(handbook):
    chunks = process_uploaded_pdf(handbook, "handbook.pdf")
    assert [chunk.metadata for chunk in chunks] == [{"source": "handbook.pdf", "page": page} for page in (1, 2, 3)]
    assert "24 days" in chunks[0].page_content


def test_an_empty_page_still_counts():
    """A cover without text must not move all page numbers by one."""
    chunks = process_uploaded_pdf(make_pdf(["", PAGES[0], "", PAGES[1]]), "handbook.pdf")
    assert [chunk.metadata["page"] for chunk in chunks] == [2, 4]


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-128", "AES-256"])
def test_encrypted_files(handbook, algorithm):
    """Many official PDFs open without a password but forbid changes. They must work."""
    assert len(process_uploaded_pdf(encrypted(handbook, "", algorithm), "locked.pdf")) == 3
    with pytest.raises(UnreadablePdf, match="password"):
        process_uploaded_pdf(encrypted(handbook, "secret", algorithm), "locked.pdf")


def test_text_that_would_break_the_models_is_cleaned(handbook, monkeypatch):
    class Page:
        def extract_text(self):
            return "Half an emoji \ud83d and a zero \x00 byte"

    monkeypatch.setattr(ingestion, "PdfReader", lambda stream: type("Reader", (), {"pages": [Page()]}))
    text = process_uploaded_pdf(handbook, "x.pdf")[0].page_content
    assert text.encode("utf-8") and "\x00" not in text


def test_a_problem_inside_the_pdf_library_is_not_a_crash(handbook, monkeypatch):
    def fail(stream):
        raise NotImplementedError("unknown filter")

    monkeypatch.setattr(ingestion, "PdfReader", fail)
    with pytest.raises(UnreadablePdf):
        process_uploaded_pdf(handbook, "x.pdf")


def test_too_many_pages_are_refused(handbook, monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_PAGES", 2)
    with pytest.raises(UnreadablePdf, match="more than 2 pages"):
        process_uploaded_pdf(handbook, "x.pdf")


def test_neighbouring_chunks_overlap():
    text = " ".join(f"word{number}" for number in range(400))
    first, second, *_ = process_uploaded_pdf(make_pdf([text]), "x.pdf")
    assert first.page_content.split()[-1] in second.page_content.split()


def test_a_long_page_becomes_several_chunks_of_the_same_page():
    chunks = process_uploaded_pdf(make_pdf(["A sentence about cats. " * 100, PAGES[0]]), "cats.pdf")
    assert [chunk.metadata["page"] for chunk in chunks][-1] == 2
    assert [chunk.metadata["page"] for chunk in chunks].count(1) > 1


@pytest.mark.parametrize(
    ("data", "reason"),
    [(b"not a pdf", "not a readable PDF"), (make_pdf([""]), "no text"), (make_pdf([". . . !"]), "no text")],
)
def test_a_file_without_text_gets_a_clear_message(data, reason):
    with pytest.raises(UnreadablePdf, match=reason):
        process_uploaded_pdf(data, "scan.pdf")
