"""LOCAL PATCH: cost-first search fallback walk for ``web_search``.

Upstream's one-shot keyless rescue (``tools/web_tools_rescue.py``) only covers a call that FAILED. A backend can
also succeed with zero results (a SearXNG instance whose engines are all CAPTCHA-suspended answers
``success: true`` with an empty list), and the empty answer then reaches the agent as if nothing existed. This walk
covers both cases, free tiers before paid ones (``agent.web_search_registry._FALLBACK_PREFERENCE``).

Logs under the origin (tools.web_tools) logger, like the rescue module.
"""

import logging
from typing import Any

logger = logging.getLogger("tools.web_tools")


def _hits(response: dict[str, Any]) -> list:
    data = response.get("data")
    return (data.get("web") or []) if isinstance(data, dict) else []


def _walk_may_use(provider) -> bool:
    """May the walk call *provider*? Never the billed Nous gateway (upstream's ``_managed_search_fallback`` owns that
    hop, managed search only), and the anonymous keyless ring only when ``web.keyless_rescue`` allows it."""
    from plugins.web._common import BaseWebSearchProvider
    from tools.web_tools_rescue import _keyless_rescue_enabled, _ring_vendor_keyless
    if provider.name == "firecrawl":
        from plugins.web.firecrawl.provider import is_managed_route
        if is_managed_route("search"):
            return False
    if isinstance(provider, BaseWebSearchProvider) and provider.KEYLESS and _ring_vendor_keyless(provider.name):
        return _keyless_rescue_enabled()
    return True


def search_with_fallback_walk(primary, query: str, limit: int, response: dict[str, Any]) -> dict[str, Any]:
    """*response* unchanged when *primary* produced hits, else the first fallback provider's non-empty answer. When
    no fallback has one, the primary's own response stands, so the agent sees the original outcome."""
    failed = not response.get("success", True)
    if not failed and _hits(response):
        return response
    from agent import web_search_registry as registry
    if failed:
        logger.warning("Web search provider '%s' failed ('%s'), trying fallback providers",
                       primary.name, response.get("error", "unknown error"))
    else:
        logger.warning("Web search provider '%s' returned no results, trying fallback providers", primary.name)
    for name in registry._FALLBACK_PREFERENCE:
        if name == primary.name:
            continue
        fallback = registry.get_provider(name)
        if not fallback or not fallback.supports_search() or not _walk_may_use(fallback):
            continue
        logger.info("Web search fallback: trying '%s'", name)
        try:
            candidate = fallback.search(query, limit)
        except Exception as exc:  # providers raise pre-flight errors by design (e.g. firecrawl unconfigured)
            logger.warning("Web search fallback '%s' raised: %s", name, exc, exc_info=True)
            continue
        if not candidate.get("success", True):
            logger.warning("Web search fallback '%s' also failed: %s", name, candidate.get("error", "?"))
            continue
        if not _hits(candidate):
            logger.info("Web search fallback '%s' also returned no results", name)
            continue
        logger.info("Web search fallback '%s' succeeded", name)
        return candidate
    return response
