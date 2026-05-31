from tests.eval.corpus import tail_review_line

DOC = (
    'Professor X — Computer Science — teaching style\n'
    'Tags: tough · funny\n\n'
    'Student reviews:\n'
    + "\n".join(f'"review number {i} with enough words to be a query"' for i in range(40))
)


def test_tail_review_line_comes_from_after_the_offset():
    line = tail_review_line(DOC, min_char_offset=1200)
    assert line is not None
    assert line.startswith('"')
    assert DOC.index(line) >= 1200


def test_tail_review_line_none_when_doc_too_short():
    assert tail_review_line('"only one short review"', min_char_offset=1200) is None
