"""An environment-only deployment: every variable is read and keeps its meaning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from email.utils import parsedate_to_datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_email_server.adapters.mutations import LocalMutationBackend
from mcp_email_server.application.mutations import (
    AppendMutationOutcome,
    MutationProviderError,
    SaveDraftCommand,
    SendCommand,
)
from mcp_email_server.application.replies import ReplyOriginal
from mcp_email_server.application.senders import SenderPolicyDeniedError
from mcp_email_server.config import Settings
from tests.test_mutation_application import _services

DEPLOYED = {
    "MCP_EMAIL_SERVER_ACCOUNT_NAME": "mail",
    "MCP_EMAIL_SERVER_EMAIL_ADDRESS": "mail@a.test",
    "MCP_EMAIL_SERVER_FULL_NAME": "Mail User",
    "MCP_EMAIL_SERVER_DRAFT_IDENTITY_KEY": "id4",
    "MCP_EMAIL_SERVER_IMAP_HOST": "imap.a.test",
    "MCP_EMAIL_SERVER_IMAP_PORT": "993",
    "MCP_EMAIL_SERVER_PASSWORD": "fixture",
    "MCP_EMAIL_SERVER_ALLOWED_MUTATIONS": "draft,organize",
    "MCP_EMAIL_SERVER_ENABLE_ATTACHMENT_CONTENT": "true",
    "MCP_EMAIL_SERVER_ALLOWED_RECIPIENTS": "*",
    "MCP_EMAIL_SERVER_ALLOWED_FROM_ADDRESSES": "*@a.test,*@b.test",
    "MCP_EMAIL_SERVER_DERIVE_REPLY_FROM": "true",
    "MCP_EMAIL_SERVER_REPLY_ATTRIBUTION": "Am {date:%d.%m.%y} um {date:%H:%M} schrieb {name}:",
    "MCP_EMAIL_SERVER_REQUIRE_QUOTED_REPLIES": "true",
}
TRANSPORT = {
    "MCP_HOST": "0.0.0.0",  # noqa: S104 - the container binds all interfaces
    "MCP_PORT": "9557",
    "MCP_ALLOWED_HOSTS": "mail-mcp",
    "MCP_ALLOWED_ORIGINS": "http://mail-mcp",
}
DATE = "Sun, 25 Oct 2026 08:21:00 +0000"


@pytest.fixture
def deployed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # No config file at all: legacy mode with the environment account only.
    monkeypatch.setitem(Settings.model_config, "toml_file", tmp_path / "absent.toml")
    for name in [
        name for name in os.environ if name.startswith("MCP_EMAIL_SERVER_") and name != "MCP_EMAIL_SERVER_CONFIG_PATH"
    ]:
        monkeypatch.delenv(name)
    for name, value in DEPLOYED.items():
        monkeypatch.setenv(name, value)


def test_environment_account_and_policy_are_parsed(deployed: None) -> None:
    settings = Settings()
    assert [account.account_name for account in settings.emails] == ["mail"]
    account = settings.emails[0]
    assert (account.email_address, account.full_name) == ("mail@a.test", "Mail User")
    assert (account.incoming.host, account.incoming.port) == ("imap.a.test", 993)
    assert account.outgoing is None
    assert account.can_send is False
    assert [entry.address for entry in account.allowed_from_addresses] == ["*@a.test", "*@b.test"]
    assert account.derive_reply_from is True
    assert account.draft_identity_key == "id4"
    assert settings.allowed_mutations == ["draft", "organize"]
    assert settings.allowed_recipients == ["*"]
    assert settings.enable_attachment_content is True


def test_mutation_authority_honours_the_environment(deployed: None) -> None:
    snapshot = LocalMutationBackend().resolve("mail", expected_mode="legacy")
    assert snapshot.allowed_mutations == ("draft", "organize")
    assert snapshot.can_send is False
    assert snapshot.derive_reply_from is True
    assert snapshot.draft_identity_key == "id4"
    assert snapshot.allowed_recipients == ("*",)
    # The comma-separated list holds globs; a match takes the account's display name.
    assert snapshot.sender("info@b.test") == ("Mail User", "info@b.test")
    assert snapshot.sender(None) == ("Mail User", "mail@a.test")
    with pytest.raises(SenderPolicyDeniedError):
        snapshot.sender("info@c.test")


def _provider(original: ReplyOriginal | None) -> MagicMock:
    provider = MagicMock()
    provider.find_drafts_mailbox = AsyncMock(return_value="Drafts")
    provider.find_reply_original = AsyncMock(return_value=original)
    provider.save_to_mailbox = AsyncMock(return_value=AppendMutationOutcome("succeeded", "id", mailbox="Drafts"))
    return provider


@pytest.mark.asyncio
async def test_reply_draft_is_derived_and_quoted_with_the_configured_attribution(deployed: None) -> None:
    snapshot = LocalMutationBackend().resolve("mail", expected_mode="legacy")
    original = ReplyOriginal(sender="Bob <bob@x.test>", date=DATE, body="Hallo", identity="info@b.test")
    provider = _provider(original)
    services, _, _, _ = _services(account=snapshot, provider=provider)
    await services.save_draft.execute(SaveDraftCommand("mail", ("bob@x.test",), "Re: x", "Danke", in_reply_to="<a@b>"))
    append, account = provider.save_to_mailbox.await_args.args
    local = parsedate_to_datetime(DATE).astimezone()
    assert append.from_address == "info@b.test"
    assert append.body == f"Danke\n\nAm {local:%d.%m.%y} um {local:%H:%M} schrieb Bob:\n> Hallo\n"
    assert account.draft_identity_key == "id4"


@pytest.mark.asyncio
async def test_required_quotes_refuse_a_reply_whose_original_is_missing(deployed: None) -> None:
    snapshot = LocalMutationBackend().resolve("mail", expected_mode="legacy")
    provider = _provider(None)
    services, _, _, _ = _services(account=snapshot, provider=provider)
    with pytest.raises(ValueError, match="requires replies to quote the original"):
        await services.save_draft.execute(SaveDraftCommand("mail", (), "Re: x", "Danke", in_reply_to="<a@b>"))
    provider.save_to_mailbox.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_stays_refused(deployed: None) -> None:
    snapshot = LocalMutationBackend().resolve("mail", expected_mode="legacy")
    services, _, _, _ = _services(account=snapshot, provider=_provider(None))
    with pytest.raises((PermissionError, MutationProviderError)):
        await services.send.execute(SendCommand("mail", ("bob@x.test",), "Hi", "Body"))


_STREAMABLE_HTTP_PROBE = """
import json
from mcp_email_server.app import mcp
from mcp_email_server.cli import app

transports = []
mcp.run = lambda transport: transports.append(transport)
try:
    app(["streamable-http"])
except SystemExit as exc:
    code = exc.code
security = mcp.settings.transport_security
print(json.dumps({
    "code": code,
    "transports": transports,
    "host": mcp.settings.host,
    "port": mcp.settings.port,
    "protection": security.enable_dns_rebinding_protection,
    "hosts": security.allowed_hosts,
    "origins": security.allowed_origins,
}))
"""


def test_streamable_http_command_takes_host_port_and_allowlists_from_the_environment(tmp_path: Path) -> None:
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("MCP_EMAIL_SERVER_", "MCP_HOST", "MCP_PORT", "MCP_ALLOWED_"))
    }
    env |= DEPLOYED | TRANSPORT
    env["MCP_EMAIL_SERVER_CONFIG_PATH"] = str(tmp_path / "absent" / "config.toml")
    result = subprocess.run(  # noqa: S603 - fixed probe script, test interpreter
        [sys.executable, "-c", _STREAMABLE_HTTP_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    assert probe["code"] in (0, None)
    assert probe["transports"] == ["streamable-http"]
    assert (probe["host"], probe["port"]) == ("0.0.0.0", 9557)  # noqa: S104
    assert probe["protection"] is True
    assert probe["hosts"] == ["mail-mcp", "mail-mcp:*"]
    assert probe["origins"] == ["http://mail-mcp", "http://mail-mcp:*"]
