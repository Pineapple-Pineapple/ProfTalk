import pathlib

import pandas as pd
import pytest
import yaml

# Anchor all data paths to the repo root so the suite runs from any CWD.
_ROOT = pathlib.Path(__file__).resolve().parent.parent

_GATED = {
    "retrieval": "--run-retrieval",
    "intent": "--run-intent",
    "smoke": "--run-smoke",
    "handlers": "--run-handlers",
}


def pytest_addoption(parser):
    parser.addoption("--run-retrieval", action="store_true", default=False,
                     help="run the retrieval-quality eval (loads Chroma)")
    parser.addoption("--run-intent", action="store_true", default=False,
                     help="run the intent-classifier eval (calls the API, costs money)")
    parser.addoption("--run-smoke", action="store_true", default=False,
                     help="run end-to-end smoke tests against a live server")
    parser.addoption("--run-handlers", action="store_true", default=False,
                     help="run query()/handler routing coverage (loads Chroma + real data, "
                          "Anthropic calls mocked out, no cost)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        for marker, flag in _GATED.items():
            if marker in item.keywords and not config.getoption(flag):
                item.add_marker(pytest.mark.skip(reason=f"needs {flag}"))


@pytest.fixture(scope="session")
def settings():
    return yaml.safe_load((_ROOT / "settings.yaml").read_text()) or {}


@pytest.fixture(scope="session")
def artifacts_dir(settings):
    return _ROOT / settings["artifacts_dir"]


@pytest.fixture(scope="session")
def professors(artifacts_dir):
    return pd.read_csv(artifacts_dir / "professors.csv")


@pytest.fixture(scope="session")
def reviews(artifacts_dir):
    return pd.read_csv(artifacts_dir / "reviews.csv")


@pytest.fixture(scope="session")
def courses(artifacts_dir):
    return pd.read_csv(artifacts_dir / "courses.csv")


@pytest.fixture(scope="session")
def chroma(settings):
    """Real vector store, loaded once. No Anthropic client, so no API key needed."""
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(
        model_name=settings.get("embedding_model", "sentence-transformers/all-mpnet-base-v2"),
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(persist_directory=str(_ROOT / settings["vector_db_dir"]), embedding_function=emb)
