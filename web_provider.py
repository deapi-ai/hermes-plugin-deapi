"""deAPI web backend for Hermes's ``web_search`` and ``web_extract`` tools.

``web_search`` → ``POST /api/v2/web/search`` and ``web_extract`` → ``POST /api/v2/web/contents``.
Both are synchronous: the results are in the response, with no job to poll.

Opt-in: the backend is used only when ``web.backend`` (or ``web.search_backend`` /
``web.extract_backend``) is ``deapi``. Hermes picks a lone available web provider on its own when
nothing is configured, and a ``DEAPI_API_KEY`` set for images or speech must not turn every web
search into a paid deAPI call, so :meth:`DeapiWebProvider.is_available` stays False until deAPI is
selected.

Web search is in limited availability; accounts without access get a 404, which comes back as a
plain "not available for this account" error. Limits and prices are deAPI's: none is checked or
quoted here, and deAPI's own refusal (422) is passed through, except a refused result count, which
is dropped for one more (uncharged) try.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.web_search_provider import WebSearchProvider

from . import client, settings

logger = logging.getLogger(__name__)

PROVIDER = "deapi"
SEARCH_PATH = "/web/search"
CONTENTS_PATH = "/web/contents"
AVAILABILITY = "Web search is in limited availability; accounts without access get a 404."
_SELECT_KEYS = ("backend", "search_backend", "extract_backend")
_MODES = ("quick", "balanced")


def selected() -> bool:
    """True when config.yaml routes a web capability to deAPI."""
    web = settings.load_section("web")
    return any(str(web.get(key) or "").strip().lower() == PROVIDER for key in _SELECT_KEYS)


def _error_text(exc: client.DeapiError) -> str:
    if exc.status == 404:
        return f"deAPI web search is not available for this account. {AVAILABILITY}"
    return str(exc)


def _not_read(page: dict[str, Any]) -> Optional[str]:
    """Why deAPI could not read a page (``status`` other than ``ok``, plus ``reason`` when given)."""
    status = page.get("status")
    if not status or status == "ok":
        return None
    reason = page.get("reason")
    return f"deAPI could not read the page (status: {status}{f', reason: {reason}' if reason else ''})"


def _log_cost(kind: str, body: dict[str, Any], pages: int) -> None:
    logger.info("deAPI web %s: %d page(s), request %s, cost %s USD", kind, pages,
                body.get("request_id"), body.get("cost"))


class DeapiWebProvider(WebSearchProvider):
    """deAPI web search and page contents."""

    @property
    def name(self) -> str:
        return PROVIDER

    @property
    def display_name(self) -> str:
        return "deAPI"

    def is_available(self) -> bool:
        return bool(client.api_key()) and selected()

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return True

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "deAPI", "badge": "paid",
            "tag": "Web search and page contents on api.deapi.ai (limited availability)",
            "env_vars": [{"key": client.KEY_ENV, "prompt": "deAPI API key", "url": client.KEY_URL}],
        }

    # ------------------------------------------------------------------ search

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Ranked links with the passages most relevant to the query as descriptions (excerpts
        come with the search at no extra charge). The response also carries ``cost_usd`` and
        ``request_id`` of the deAPI call."""
        key = client.api_key()
        if not key:
            return {"success": False, "error": f"{client.KEY_ENV} not set. Add your deAPI API key to Hermes "
                                               f"(keys at {client.KEY_URL})."}
        body: dict[str, Any] = {"query": query, "limit": limit, "include": {"excerpts": True}}
        mode = settings.configured_text("web", "mode")
        if mode and mode.lower() in _MODES:
            body["mode"] = mode.lower()
        try:
            try:
                answer = client.post_json(key, SEARCH_PATH, body, label="web search")
            except client.DeapiError as exc:
                # Hermes rounds the requested count up (10/20/50/100), which can pass deAPI's own cap.
                # A refused call is not charged: ask once more for deAPI's default number of results.
                if exc.status != 422 or "limit" not in exc.fields:
                    raise
                logger.info("deAPI web search refused limit=%s (%s); retrying once without limit", limit, exc)
                without_limit = {k: v for k, v in body.items() if k != "limit"}
                answer = client.post_json(key, SEARCH_PATH, without_limit, label="web search")
        except client.DeapiError as exc:
            return {"success": False, "error": _error_text(exc)}
        except Exception as exc:  # the dispatcher expects an envelope, never an exception
            logger.debug("deAPI web search failed", exc_info=True)
            return {"success": False, "error": f"deAPI web search failed ({type(exc).__name__})."}

        pages = [p for p in answer.get("results") or [] if isinstance(p, dict) and p.get("url")]
        _log_cost("search", answer, len(pages))
        hits = []
        for position, page in enumerate(pages, start=1):
            excerpts = page.get("excerpts")
            description = " … ".join(str(x).strip() for x in excerpts if str(x).strip()) \
                if isinstance(excerpts, list) else ""
            hits.append({"url": str(page["url"]), "title": str(page.get("title") or ""),
                         "description": description or (_not_read(page) or ""), "position": position})
        result: dict[str, Any] = {"success": True, "data": {"web": hits}}
        if answer.get("cost") is not None:
            result["cost_usd"] = answer["cost"]
        if answer.get("request_id"):
            result["request_id"] = answer["request_id"]
        return result

    # ------------------------------------------------------------------ extract

    def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        """Each page's text, in the order of ``urls``. A page deAPI could not read (not charged)
        comes back with ``error`` naming its ``status`` and, when deAPI gives one, its ``reason``."""
        def failed(error: str) -> list[dict[str, Any]]:
            return [{"url": u, "title": "", "content": "", "error": error} for u in urls]

        key = client.api_key()
        if not key:
            return failed(f"{client.KEY_ENV} not set. Add your deAPI API key to Hermes (keys at {client.KEY_URL}).")
        max_chars = kwargs.get("max_chars")
        text: Any = {"max_length": max_chars} if isinstance(max_chars, int) and max_chars > 0 else True
        body: dict[str, Any] = {"urls": list(urls), "text": text}
        try:
            answer = client.post_json(key, CONTENTS_PATH, body, label="web contents")
        except client.DeapiError as exc:
            return failed(_error_text(exc))
        except Exception as exc:
            logger.debug("deAPI web contents failed", exc_info=True)
            return failed(f"deAPI web contents failed ({type(exc).__name__}).")

        pages = [p for p in answer.get("results") or [] if isinstance(p, dict)]
        _log_cost("contents", answer, len(pages))
        # deAPI answers in the order of ``urls``; ``sourceURL`` keeps the URL Hermes asked for, which
        # is how Hermes files the page in its cache even when deAPI reports it differently.
        if len(pages) == len(urls):
            pairs: list[tuple[str, Optional[dict[str, Any]]]] = list(zip(urls, pages, strict=True))
        else:
            by_url = {str(p.get("url") or ""): p for p in pages}
            pairs = [(u, by_url.get(u)) for u in urls]
        entries = []
        for requested, page in pairs:
            if page is None:
                entries.append({"url": requested, "title": "", "content": "",
                                "error": "deAPI returned no result for this URL."})
                continue
            url = str(page.get("url") or requested)
            title = str(page.get("title") or "")
            problem = _not_read(page)
            if problem:
                entries.append({"url": url, "title": title, "content": "", "error": problem,
                                "metadata": {"sourceURL": requested}})
                continue
            content = str(page.get("text") or "")
            entries.append({"url": url, "title": title, "content": content, "raw_content": content,
                            "metadata": {"sourceURL": requested, "title": title}})
        return entries
