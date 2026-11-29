"""Web backend: search and page contents, opt-in selection, cost, unread pages, errors (never raises)."""

from __future__ import annotations

import pytest

from conftest import FakeResponse, web_provider

REQUEST_ID = "dc260284-883c-44be-b61b-ef82a3486a50"

SEARCH = {
    "request_id": REQUEST_ID,
    "cost": 0.0084,
    "results": [
        {"url": "https://example.com/flux-2", "title": "FLUX.2", "published_at": "2025-11-25T15:11:07+00:00",
         "excerpts": ["FLUX.2 is designed for real-world creative workflows.", "  ", "Multi-reference support."]},
        {"url": "https://example.org/models", "title": "Models"},
        {"url": "https://unreachable.example/page", "status": "unknown", "reason": "fetch_failed"},
    ],
}

CONTENTS = {
    "request_id": REQUEST_ID,
    "cost": 0.0012,
    "results": [
        {"url": "https://example.com/", "status": "ok", "title": "Example", "text": "Hello from the page."},
        {"url": "https://example.com/missing", "status": "not_found"},
        {"url": "https://unreachable.example/page", "status": "unknown", "reason": "fetch_failed"},
    ],
}
URLS = ["https://example.com/", "https://example.com/missing", "https://unreachable.example/page"]


@pytest.fixture
def provider():
    return web_provider.DeapiWebProvider()


@pytest.fixture
def selected(config):
    config({"web": {"backend": "deapi"}})


# ---------------------------------------------------------------------------- selection


@pytest.mark.parametrize("key", ["backend", "search_backend", "extract_backend"])
def test_available_only_once_selected(http, provider, config, key, monkeypatch):
    # A key set for the other backends must not make deAPI the web backend Hermes picks on its own.
    assert provider.is_available() is False
    config({"web": {key: "deapi"}})
    assert provider.is_available() is True
    config({"web": {key: "exa"}})
    assert provider.is_available() is False
    config({"web": {key: "deapi"}})
    monkeypatch.delenv("DEAPI_API_KEY")
    assert provider.is_available() is False
    assert http.calls == []


def test_capabilities_and_setup(provider):
    assert provider.name == "deapi" and provider.display_name == "deAPI"
    assert provider.supports_search() and provider.supports_extract()
    assert provider.is_keyless_available() is False
    schema = provider.get_setup_schema()
    assert schema["badge"] == "paid" and [e["key"] for e in schema["env_vars"]] == ["DEAPI_API_KEY"]


# ---------------------------------------------------------------------------- search


def test_search_in_one_call_with_excerpts_and_cost(http, provider, selected):
    http.add("POST", "/web/search", FakeResponse(200, SEARCH))
    result = provider.search("FLUX.2 release", limit=10)
    assert result == {
        "success": True,
        "data": {"web": [
            {"url": "https://example.com/flux-2", "title": "FLUX.2", "position": 1,
             "description": "FLUX.2 is designed for real-world creative workflows. … Multi-reference support."},
            {"url": "https://example.org/models", "title": "Models", "description": "", "position": 2},
            {"url": "https://unreachable.example/page", "title": "", "position": 3,
             "description": "deAPI could not read the page (status: unknown, reason: fetch_failed)"},
        ]},
        "cost_usd": 0.0084,
        "request_id": REQUEST_ID,
    }
    (post,) = http.posts()
    assert post["json"] == {"query": "FLUX.2 release", "limit": 10, "include": {"excerpts": True}}
    assert post["data"] is None and post["files"] is None
    assert post["headers"]["Accept"] == "application/json"


@pytest.mark.parametrize("mode, sent", [("quick", "quick"), ("Balanced", "balanced"), ("deep", None)])
def test_search_mode_from_config(http, provider, config, mode, sent):
    config({"web": {"backend": "deapi", "deapi": {"mode": mode}}})
    http.add("POST", "/web/search", FakeResponse(200, SEARCH))
    provider.search("q")
    assert http.posts()[0]["json"].get("mode") == sent


# ---------------------------------------------------------------------------- extract


def test_extract_keeps_order_and_names_unread_pages(http, provider, selected):
    http.add("POST", "/web/contents", FakeResponse(200, CONTENTS))
    entries = provider.extract(URLS, format="markdown")
    assert entries == [
        {"url": "https://example.com/", "title": "Example", "content": "Hello from the page.",
         "raw_content": "Hello from the page.", "metadata": {"sourceURL": "https://example.com/", "title": "Example"}},
        {"url": "https://example.com/missing", "title": "", "content": "",
         "error": "deAPI could not read the page (status: not_found)",
         "metadata": {"sourceURL": "https://example.com/missing"}},
        {"url": "https://unreachable.example/page", "title": "", "content": "",
         "error": "deAPI could not read the page (status: unknown, reason: fetch_failed)",
         "metadata": {"sourceURL": "https://unreachable.example/page"}},
    ]
    assert http.posts()[0]["json"] == {"urls": URLS, "text": True}


def test_extract_maps_by_position_when_deapi_rewrites_a_url(http, provider, selected):
    rewritten = {**CONTENTS, "results": [{"url": "https://example.com", "status": "ok", "title": "E", "text": "x"}]}
    http.add("POST", "/web/contents", FakeResponse(200, rewritten))
    (entry,) = provider.extract(["https://example.com/"])
    # Hermes files the page under the URL it asked for.
    assert entry["metadata"]["sourceURL"] == "https://example.com/" and entry["content"] == "x"


def test_extract_reports_a_url_without_an_answer(http, provider, selected):
    partial = {**CONTENTS, "results": [CONTENTS["results"][0]]}
    http.add("POST", "/web/contents", FakeResponse(200, partial))
    entries = provider.extract(["https://example.com/", "https://example.net/"])
    assert entries[1] == {"url": "https://example.net/", "title": "", "content": "",
                          "error": "deAPI returned no result for this URL."}


def test_extract_passes_a_character_cap(http, provider, selected):
    http.add("POST", "/web/contents", FakeResponse(200, CONTENTS))
    provider.extract(URLS, max_chars=5000)
    assert http.posts()[0]["json"]["text"] == {"max_length": 5000}


# ---------------------------------------------------------------------------- errors


def test_no_access_is_a_limited_availability_message(http, provider, selected):
    http.add("POST", "/web/search", FakeResponse(404, {"message": "Not Found"}))
    http.add("POST", "/web/contents", FakeResponse(404, {"message": "Not Found"}))
    result = provider.search("q")
    assert result["success"] is False
    assert "not available for this account" in result["error"] and "limited availability" in result["error"]
    entries = provider.extract(URLS)
    assert [e["url"] for e in entries] == URLS
    assert all("not available for this account" in e["error"] for e in entries)


LIMIT_REFUSED = "The limit field must not be greater than 25."


def test_a_refused_limit_is_retried_once_without_it(http, provider, selected, caplog):
    http.add("POST", "/web/search",
             FakeResponse(422, {"message": LIMIT_REFUSED, "errors": {"limit": [LIMIT_REFUSED]}}),
             FakeResponse(200, SEARCH))
    with caplog.at_level("INFO"):
        result = provider.search("q", limit=50)
    assert result["success"] is True and len(result["data"]["web"]) == 3
    first, second = http.posts()
    assert first["json"]["limit"] == 50
    assert second["json"] == {"query": "q", "include": {"excerpts": True}}
    assert "retrying once without limit" in caplog.text


def test_the_limit_retry_happens_only_once(http, provider, selected):
    refused = FakeResponse(422, {"message": LIMIT_REFUSED, "errors": {"limit": [LIMIT_REFUSED]}})
    http.add("POST", "/web/search", refused, refused, FakeResponse(200, SEARCH))
    result = provider.search("q", limit=50)
    assert result["success"] is False and LIMIT_REFUSED in result["error"]
    assert len(http.posts()) == 2


def test_other_validation_errors_are_passed_through(http, provider, selected):
    message = "The query field must not be greater than 2000 characters."
    http.add("POST", "/web/search", FakeResponse(422, {"message": message, "errors": {"query": [message]}}))
    result = provider.search("q" * 3000, limit=50)
    assert result["success"] is False and message in result["error"]
    assert len(http.posts()) == 1  # a refusal that is not about the limit is not retried


def test_a_failed_call_is_reported_with_its_code_and_not_retried(http, provider, selected):
    http.add("POST", "/web/search",
             FakeResponse(503, {"message": "The service is at capacity. Please retry shortly.", "code": "capacity"}))
    result = provider.search("q")
    assert result["success"] is False
    assert "capacity" in result["error"] and "at capacity" in result["error"]
    # deAPI documents a 5xx here as failed and not charged: no "may have been accepted" warning.
    assert "may have been accepted" not in result["error"]
    assert len(http.posts()) == 1


def test_only_a_plain_429_is_retried(http, provider, selected):
    http.add("POST", "/web/search", FakeResponse(429, {"message": "Too Many Requests"}, headers={"Retry-After": "1"}),
             FakeResponse(200, SEARCH))
    assert provider.search("q")["success"] is True
    assert len(http.posts()) == 2


def test_a_dropped_connection_is_not_retried(http, provider, selected):
    import requests

    http.add("POST", "/web/contents", requests.ConnectionError("reset"))
    entries = provider.extract(URLS)
    assert all("may have been accepted" in e["error"] for e in entries)
    assert len(http.posts()) == 1


def test_missing_key_and_unexpected_errors_never_raise(http, provider, selected, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(web_provider.client, "post_json", boom)
    assert provider.search("q")["success"] is False
    assert all(e["error"] for e in provider.extract(URLS))
    monkeypatch.delenv("DEAPI_API_KEY")
    assert "DEAPI_API_KEY" in provider.search("q")["error"]
    assert "DEAPI_API_KEY" in provider.extract(URLS)[0]["error"]
