"""LOCAL PATCH: ``/update`` always asks before it runs.

``hermes update`` pulls new code and restarts the gateway, interrupting every active session on the host, and
upstream starts it the moment the command arrives. This puts upstream's slash-confirm prompt in front of upstream's
own handler. There is no config opt-out: any non-cancel answer runs the update once and saves nothing, so the next
``/update`` asks again. Wired through ``GatewayBusySessionMixin._COMMAND_HANDLER_ALIASES``.

English text on purpose: a local patch adds no keys to the locale catalogs.
"""

from __future__ import annotations

from typing import Optional

PROMPT = (
    "⚠️ **Confirm /update**\n\n"
    "This pulls the latest Hermes code and **restarts the gateway** — every active session on this host is "
    "interrupted while it reconnects.\n\n"
    "Choose:\n• **Approve Once** — update now\n• **Cancel** — do not update\n\n"
    "_Text fallback: reply `/approve` or `/cancel`._"
)
CANCELLED = "🟡 /update cancelled. Hermes was not updated."


async def confirm_then_update(runner, event) -> Optional[str]:
    """Prompt; upstream's ``_handle_update_command`` (all of its own checks included) runs on approval."""
    async def _on_confirm(choice: str):
        if choice == "cancel":
            return CANCELLED
        return await runner._handle_update_command(event)

    return await runner._request_slash_confirm(
        event=event, command="update", title="/update", message=PROMPT, handler=_on_confirm)
