from tests.eval.corpus import review_lines_from_doc

DOC = (
    'Professor X — Computer Science — teaching style\n'
    'Tags: tough · funny\n\n'
    'Student reviews:\n'
    + "\n".join(f'"review number {i} with enough words to count as a real review line"'
                for i in range(5))
)


def test_extracts_only_quoted_review_lines():
    lines = review_lines_from_doc(DOC)
    assert len(lines) == 5
    assert all(ln.startswith('"') for ln in lines)
    # header / tags lines are excluded
    assert not any("teaching style" in ln or ln.startswith("Tags") for ln in lines)


def test_ignores_short_or_unquoted_lines():
    doc = 'Course: Something (X 1A03)\n"x"\n"a genuinely long enough quoted review line here"'
    lines = review_lines_from_doc(doc)
    assert lines == ['"a genuinely long enough quoted review line here"']
