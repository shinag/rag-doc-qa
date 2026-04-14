"""
test_retriever.py
Basic unit tests for the retriever module.
"""

import pytest
from unittest.mock import MagicMock, patch


def test_retrieve_with_sources_returns_list():
    from src.retriever import retrieve_with_sources

    mock_doc = MagicMock()
    mock_doc.page_content = "This is a test chunk about refund policy."
    mock_doc.metadata = {"source": "policy.txt"}

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [mock_doc]

    results = retrieve_with_sources(mock_retriever, "What is the refund policy?")

    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0]["source"] == "policy.txt"
    assert "refund" in results[0]["content"]


def test_retrieve_with_sources_handles_missing_metadata():
    from src.retriever import retrieve_with_sources

    mock_doc = MagicMock()
    mock_doc.page_content = "Some content."
    mock_doc.metadata = {}

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [mock_doc]

    results = retrieve_with_sources(mock_retriever, "test query")
    assert results[0]["source"] == "unknown"
