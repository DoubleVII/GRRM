import pytest


@pytest.fixture(autouse=True)
def search_evidence_tokenizer(request, monkeypatch):
    """Keep HTTP rollout tests independent of model downloads and GPU services."""
    if "search_post_edit" not in request.node.path.name:
        return
    from inference import search_post_edit

    from tests.test_search_post_edit_evidence import ByteTokenizer

    monkeypatch.setattr(search_post_edit, "load_evidence_tokenizer", lambda path: ByteTokenizer())
