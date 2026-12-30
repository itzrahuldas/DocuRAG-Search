import pytest
from conftest import PAGES, make_pdf

from src.ingestion import UnreadablePdf, process_uploaded_pdf


def test_chunks_carry_the_page_number_a_reader_sees(handbook):
    chunks = process_uploaded_pdf(handbook, "handbook.pdf")
    assert [chunk.metadata for chunk in chunks] == [{"source": "handbook.pdf", "page": page} for page in (1, 2, 3)]
    assert "24 days" in chunks[0].page_content


def test_a_long_page_becomes_several_chunks_of_the_same_page():
    chunks = process_uploaded_pdf(make_pdf(["A sentence about cats. " * 100, PAGES[0]]), "cats.pdf")
    assert [chunk.metadata["page"] for chunk in chunks][-1] == 2
    assert [chunk.metadata["page"] for chunk in chunks].count(1) > 1


@pytest.mark.parametrize(("data", "reason"), [(b"not a pdf", "not a readable PDF"), (make_pdf([""]), "no text")])
def test_a_file_without_text_gets_a_clear_message(data, reason):
    with pytest.raises(UnreadablePdf, match=reason):
        process_uploaded_pdf(data, "scan.pdf")
