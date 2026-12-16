from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mcp_email_server import managed as managed_module
from mcp_email_server.application.mutations import (
    AppendMutationOutcome,
    MutationProviderAccess,
    SaveDraftCommand,
    SaveToMailboxCommand,
    SendCommand,
)
from mcp_email_server.application.replies import ReplyOriginal
from mcp_email_server.application.senders import SENDER_ENTRIES, SenderPolicyDeniedError
from mcp_email_server.config import EmailSettings
from mcp_email_server.emails.classic import EmailClient
from mcp_email_server.managed import ManagedCatalog
from tests.test_managed_catalog import FakeSecretStore, _harden_private_test_file, _private_directory, _server
from tests.test_mutation_application import _account, _services
from tests.test_mutation_provider_outcomes import _imap

IDENTITIES = SENDER_ENTRIES.validate_python(["*@alias.test", {"address": "*@other.test", "full_name": "Other Name"}])


def test_env_account_reads_derive_reply_from(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_EMAIL_SERVER_EMAIL_ADDRESS", "mail@example.test")
    monkeypatch.setenv("MCP_EMAIL_SERVER_PASSWORD", "secret")
    monkeypatch.setenv("MCP_EMAIL_SERVER_IMAP_HOST", "imap.example.test")
    account = EmailSettings.from_env()
    assert account is not None
    assert account.derive_reply_from is False
    monkeypatch.setenv("MCP_EMAIL_SERVER_DERIVE_REPLY_FROM", "true")
    account = EmailSettings.from_env()
    assert account is not None
    assert account.derive_reply_from is True


def _original(identity: str | None) -> ReplyOriginal:
    return ReplyOriginal(sender="x@example.test", date="", body="original", identity=identity)


def _draft_services(identity: str | None = "Lu@Alias.test", **account_changes: object) -> tuple[object, MagicMock]:
    provider = MagicMock()
    provider.save_to_mailbox = AsyncMock(return_value=AppendMutationOutcome("succeeded", "draft-id", mailbox="Drafts"))
    provider.find_reply_original = AsyncMock(return_value=_original(identity))
    account = _account(**{
        "drafts_mailbox": "Drafts",
        "allowed_from_addresses": IDENTITIES,
        "derive_reply_from": True,
        **account_changes,
    })
    services, _, _, _ = _services(account=account, provider=provider)
    return services, provider


@pytest.mark.asyncio
async def test_reply_draft_derives_from_replied_to_message() -> None:
    services, provider = _draft_services()
    await services.save_draft.execute(SaveDraftCommand("primary", (), "Re: x", "body", in_reply_to="<a@b>"))
    assert provider.find_reply_original.await_args.args[0] == "<a@b>"
    append = provider.save_to_mailbox.await_args.args[0]
    assert append.from_address == "Lu@Alias.test"
    # Upstream's identity rule: the matched entry (none set here) or the account names the sender.
    assert provider.save_to_mailbox.await_args.args[1].sender(append.from_address) == ("Primary", "Lu@Alias.test")


@pytest.mark.asyncio
async def test_derived_from_takes_the_display_name_of_the_matched_identity() -> None:
    services, provider = _draft_services(identity="x@other.test")
    await services.save_draft.execute(SaveDraftCommand("primary", (), "Re: x", "body", in_reply_to="<a@b>"))
    append = provider.save_to_mailbox.await_args.args[0]
    assert provider.save_to_mailbox.await_args.args[1].sender(append.from_address) == ("Other Name", "x@other.test")


@pytest.mark.asyncio
async def test_explicit_from_address_wins_over_derivation() -> None:
    services, provider = _draft_services()
    await services.save_draft.execute(
        SaveDraftCommand("primary", (), "subject", "body", in_reply_to="<a@b>", from_address="info@alias.test")
    )
    # The original is still looked up for the quote, but its identity is not used.
    provider.find_reply_original.assert_awaited_once()
    assert provider.save_to_mailbox.await_args.args[0].from_address == "info@alias.test"


@pytest.mark.asyncio
async def test_reply_draft_keeps_account_from_when_nothing_matches() -> None:
    services, provider = _draft_services(identity=None)
    await services.save_draft.execute(SaveDraftCommand("primary", (), "Re: x", "body", in_reply_to="<a@b>"))
    assert provider.save_to_mailbox.await_args.args[0].from_address is None


@pytest.mark.asyncio
async def test_failed_lookup_fails_the_reply() -> None:
    services, provider = _draft_services()
    provider.find_reply_original.side_effect = RuntimeError("imap down")
    with pytest.raises(RuntimeError, match="imap down"):
        await services.save_draft.execute(SaveDraftCommand("primary", (), "Re: x", "body", in_reply_to="<a@b>"))
    provider.save_to_mailbox.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("in_reply_to", "allowed", "derive"),
    [(None, IDENTITIES, True), ("<a@b>", (), True), ("<a@b>", IDENTITIES, False)],
    ids=["not-a-reply", "no-identities", "derivation-off"],
)
async def test_no_derived_from_without_reply_identities_or_opt_in(
    in_reply_to: str | None, allowed: tuple[object, ...], derive: bool
) -> None:
    services, provider = _draft_services(allowed_from_addresses=allowed, derive_reply_from=derive)
    await services.save_draft.execute(SaveDraftCommand("primary", (), "subject", "body", in_reply_to=in_reply_to))
    # A reply still looks the original up to quote it; only the From stays the account's.
    assert provider.find_reply_original.await_count == (in_reply_to is not None)
    assert provider.save_to_mailbox.await_args.args[0].from_address is None


@pytest.mark.asyncio
async def test_draft_rechecks_derived_identity_against_fresh_authority() -> None:
    provider = MagicMock()
    provider.save_to_mailbox = AsyncMock()
    provider.find_reply_original = AsyncMock(return_value=_original("lu@alias.test"))
    account = _account(drafts_mailbox="Drafts", allowed_from_addresses=IDENTITIES, derive_reply_from=True)
    services, _, factory, _ = _services(account=account, provider=provider)
    factory.open.side_effect = [
        MutationProviderAccess(account, provider),
        MutationProviderAccess(replace(account, allowed_from_addresses=()), provider),
    ]
    with pytest.raises(SenderPolicyDeniedError):
        await services.save_draft.execute(SaveDraftCommand("primary", (), "Re: x", "body", in_reply_to="<a@b>"))
    provider.save_to_mailbox.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_send_derives_from_through_incoming_lookup() -> None:
    provider = MagicMock()
    provider.find_reply_original = AsyncMock(return_value=_original("lu@alias.test"))
    provider.send = AsyncMock(side_effect=RuntimeError("stop after capture"))
    account = _account(allowed_from_addresses=IDENTITIES, derive_reply_from=True)
    services, _, factory, _ = _services(account=account, provider=provider)
    with pytest.raises(RuntimeError, match="stop after capture"):
        await services.send.execute(
            SendCommand("primary", ("recipient@example.test",), "Re: x", "body", in_reply_to="<a@b>")
        )
    purposes = [call.kwargs["purpose"] for call in factory.open.call_args_list]
    assert purposes == ["incoming", "outgoing"]
    assert provider.send.await_args.args[0].from_address == "lu@alias.test"


@pytest.mark.asyncio
async def test_save_to_mailbox_never_derives_reply_identity() -> None:
    services, provider = _draft_services()
    await services.save_to_mailbox.execute(
        SaveToMailboxCommand("primary", ("recipient@example.test",), "Re: x", "body", in_reply_to="<a@b>")
    )
    provider.find_reply_original.assert_not_awaited()
    assert provider.save_to_mailbox.await_args.args[0].from_address is None


def _client(email_server) -> EmailClient:
    return EmailClient(email_server, sender_name="Account Name", sender_address="mail@example.test")


def _headers_fetch(uid: str, headers: str, item: str = "BODY[HEADER]") -> tuple[str, list[object]]:
    raw = headers.replace("\n", "\r\n").encode()
    return ("OK", [f"{uid} FETCH (UID {uid} {item} {{{len(raw)}}}".encode(), bytearray(raw), b")"])


def _reply_imap(search: dict[str, list[bytes]], fetches: dict[str, str]) -> AsyncMock:
    imap = _imap()
    imap.list.return_value = (
        "OK",
        [b'(\\HasNoChildren) "/" "Archive"', b'(\\Noselect) "/" "Parent"', b'(\\HasNoChildren) "/" "INBOX"'],
    )
    selected: list[str] = []

    async def select(mailbox: str) -> tuple[str, list[bytes]]:
        selected.append(mailbox.strip('"'))
        return ("OK", [])

    async def uid_search(*criteria: str, charset: object = None) -> tuple[str, list[bytes]]:
        return ("OK", search.get(selected[-1], [b""]))

    async def uid(command: str, uid_value: str, item: str) -> tuple[str, list[object]]:
        # The header check comes first; the whole message is fetched only for the match.
        return _headers_fetch(uid_value, fetches[uid_value], "BODY[]" if "BODY.PEEK[]" in item else "BODY[HEADER]")

    imap.select.side_effect = select
    imap.uid_search = AsyncMock(side_effect=uid_search)
    imap.uid.side_effect = uid
    imap.selected = selected
    return imap


async def _identity(client: EmailClient, imap: AsyncMock, in_reply_to: str, senders: list[str] | None = None):
    with patch.object(client, "_connect_imap", AsyncMock(return_value=imap)):
        original = await client.find_reply_original(in_reply_to, IDENTITIES, senders)
    return None if original is None else original.identity


@pytest.mark.asyncio
async def test_reply_identity_prefers_to_and_returns_a_bare_address(email_server) -> None:
    imap = _reply_imap(
        {"INBOX": [b"7"]},
        {
            "7": "Message-ID: <a@b>\nFrom: x@example.test\nTo: Customer <c@example.test>, Lu <LU@alias.test>\n"
            "X-Original-To: mail@example.test\n\n"
        },
    )
    assert await _identity(_client(email_server), imap, "<a@b>") == "LU@alias.test"
    assert imap.selected == ["INBOX"]


@pytest.mark.asyncio
async def test_reply_identity_searches_other_mailboxes_and_requires_exact_message_id(email_server) -> None:
    imap = _reply_imap(
        {"INBOX": [b"3"], "Archive": [b"9"]},
        {
            "3": "Message-ID: <a@b.longer>\nTo: lu@alias.test\n\n",
            "9": "Message-ID: <a@b>\nTo: info@other.test\n\n",
        },
    )
    assert await _identity(_client(email_server), imap, "<a@b>") == "info@other.test"
    assert imap.selected == ["INBOX", "Archive"]


@pytest.mark.asyncio
async def test_reply_identity_respects_read_sender_allowlist(email_server) -> None:
    imap = _reply_imap({"INBOX": [b"7"]}, {"7": "Message-ID: <a@b>\nFrom: blocked@example.test\nTo: lu@alias.test\n\n"})
    assert await _identity(_client(email_server), imap, "<a@b>", ["friend@example.test"]) is None


@pytest.mark.asyncio
async def test_reply_identity_uses_first_hop_envelope_recipient_only(email_server) -> None:
    forwarded = (
        "X-Original-To: relay@alias.test\nDelivered-To: mail@example.test\n"
        "X-Original-To: mail@foreign.test\nDelivered-To: mail@foreign.test\n"
        "To: mail@foreign.test\nMessage-ID: <a@b>\n\n"
    )
    bcc = "X-Original-To: bcc@other.test\nDelivered-To: mail@example.test\nTo: list@example.test\nMessage-ID: <c@d>\n\n"
    client = _client(email_server)
    assert await _identity(client, _reply_imap({"INBOX": [b"7"]}, {"7": forwarded}), "<a@b>") is None
    assert await _identity(client, _reply_imap({"INBOX": [b"8"]}, {"8": bcc}), "<c@d>") == "bcc@other.test"


@pytest.mark.asyncio
@pytest.mark.parametrize("in_reply_to", ["parent@example.test", "<parent@example.test>"])
async def test_reply_identity_accepts_bare_and_bracketed_message_ids(email_server, in_reply_to: str) -> None:
    imap = _reply_imap({"INBOX": [b"7"]}, {"7": "Message-ID: <parent@example.test>\nTo: lu@alias.test\n\n"})
    assert await _identity(_client(email_server), imap, in_reply_to) == "lu@alias.test"


@pytest.mark.asyncio
async def test_reply_identity_supports_internationalized_mailbox(email_server) -> None:
    imap = _reply_imap({"INBOX": [b"7"]}, {"7": "Message-ID: <a@b>\nTo: User <用户@alias.test>\n\n"})
    assert await _identity(_client(email_server), imap, "<a@b>") == "用户@alias.test"


@pytest.mark.asyncio
async def test_reply_identity_ignores_foreign_and_primary_only_recipients(email_server) -> None:
    imap = _reply_imap({"INBOX": [b"7"]}, {"7": "Message-ID: <a@b>\nTo: someone@example.test, mail@example.test\n\n"})
    assert await _identity(_client(email_server), imap, "<a@b>") is None


@pytest.mark.parametrize("source_version", [8, 9])
def test_catalog_migrates_and_stores_derive_reply_from(tmp_path, source_version: int) -> None:
    parent = _private_directory(tmp_path / "managed-old")
    path = parent / "catalog.sqlite3"
    path.touch(mode=0o600)
    _harden_private_test_file(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(managed_module._MIGRATION_SCHEMAS[source_version])
        connection.execute("INSERT INTO schema_metadata(singleton, version) VALUES (1, ?)", (source_version,))
        connection.execute(
            """INSERT INTO catalog(
                   id, revision, enable_attachment_download, enable_attachment_content,
                   allowed_recipients_json, allowed_senders_json, report_blocked_mutations
               ) VALUES ('local', 3, 0, 0, '[]', '[]', 0)"""
        )
        connection.commit()
    catalog = ManagedCatalog(path, secret_store=FakeSecretStore())
    catalog.add_account(
        name="main",
        full_name="Main",
        email_address="mail@example.test",
        incoming=_server(),
        outgoing=None,
        allowed_from_addresses=IDENTITIES,
        derive_reply_from=True,
    )
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT version FROM schema_metadata").fetchone()[0] == managed_module.SCHEMA_VERSION
    catalog.set_secret("main", "incoming", "secret")
    details = catalog.show_account("main")
    assert details.derive_reply_from is True
    assert catalog.load_account("main", roles=("incoming",)).derive_reply_from is True
    assert catalog.load_settings().emails[0].derive_reply_from is True

    catalog.update_account("main", expected_revision=details.revision, derive_reply_from=False)
    assert catalog.show_account("main").derive_reply_from is False


def test_cli_sets_shows_and_updates_derive_reply_from(monkeypatch, tmp_path, fake_keyring) -> None:
    from typer.testing import CliRunner

    from mcp_email_server.cli import app
    from tests.test_managed_cli import _base_account_args, _json_document

    parent = _private_directory(tmp_path / "derive-cli")
    monkeypatch.setenv("MCP_EMAIL_SERVER_CONFIG_PATH", str(parent / "config.toml"))
    runner = CliRunner()
    assert runner.invoke(app, ["config", "init", "--database", str(parent / "catalog.db")]).exit_code == 0
    added = runner.invoke(
        app, [*_base_account_args(), "--allowed-from-address", "*@work.test", "--derive-reply-from"], input="x\n"
    )
    assert added.exit_code == 0, added.output
    shown = _json_document(runner.invoke(app, ["account", "show", "alice", "--json"]))["data"]
    assert shown["derive_reply_from"] is True
    text = runner.invoke(app, ["account", "show", "alice"])
    assert "derive_reply_from=true" in text.output
    updated = runner.invoke(
        app,
        ["account", "update", "alice", "--expected-revision", str(shown["revision"]), "--no-derive-reply-from"],
    )
    assert updated.exit_code == 0, updated.output
    assert (
        _json_document(runner.invoke(app, ["account", "show", "alice", "--json"]))["data"]["derive_reply_from"] is False
    )


def test_legacy_import_carries_derive_reply_from(monkeypatch, tmp_path, fake_keyring) -> None:
    from typer.testing import CliRunner

    from mcp_email_server.cli import app

    parent = _private_directory(tmp_path / "derive-import")
    config_path = parent / "config.toml"
    database = parent / "catalog.sqlite3"
    config_path.write_text(
        """credential_storage = "plaintext"

[[emails]]
account_name = "stored"
full_name = "Stored User"
email_address = "stored@example.test"
allowed_from_addresses = ["*@alias.test"]
derive_reply_from = true

[emails.incoming]
user_name = "stored@example.test"
password = "stored-secret"
host = "imap.stored.example.test"
port = 993
"""
    )
    config_path.chmod(0o600)
    monkeypatch.setenv("MCP_EMAIL_SERVER_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MCP_EMAIL_SERVER_ACCOUNT_NAME", "environment-only")
    monkeypatch.setenv("MCP_EMAIL_SERVER_EMAIL_ADDRESS", "environment@example.test")
    monkeypatch.setenv("MCP_EMAIL_SERVER_PASSWORD", "environment-secret")
    monkeypatch.setenv("MCP_EMAIL_SERVER_IMAP_HOST", "imap.environment.example.test")
    monkeypatch.setenv("MCP_EMAIL_SERVER_DERIVE_REPLY_FROM", "true")
    runner = CliRunner()
    assert runner.invoke(app, ["config", "init", "--database", str(database)]).exit_code == 0
    preview = runner.invoke(app, ["config", "import-legacy"])
    assert preview.exit_code == 0, preview.output
    assert preview.output.count("derive_reply_from=true") == 2
    applied = runner.invoke(app, ["config", "import-legacy", "--apply"], input="IMPORT\n")
    assert applied.exit_code == 0, applied.output
    catalog = ManagedCatalog(database)
    assert catalog.show_account("stored").derive_reply_from is True
    assert catalog.show_account("environment-only").derive_reply_from is True
    repeated = runner.invoke(app, ["config", "import-legacy"])
    assert "account=stored action=unchanged" in repeated.output


@pytest.mark.parametrize(("sent", "expected"), [({}, None), ({"derive_reply_from": True}, True)])
def test_web_ui_update_keeps_derive_reply_from_unless_sent(sent: dict[str, object], expected: bool | None) -> None:
    from mcp_email_server.web_ui.models import UpdateAccountRequest

    request = UpdateAccountRequest.model_validate({
        "expected_bootstrap_revision": 0,
        "expected_catalog": "catalog",
        "expected_revision": 1,
        "name": "alice",
        "full_name": "Alice",
        "email_address": "alice@example.test",
        "save_to_sent": True,
        "incoming": {
            "host": "imap.example.test",
            "port": 993,
            "use_ssl": True,
            "start_ssl": False,
            "verify_ssl": True,
            "user_name": "alice@example.test",
        },
        "outgoing": None,
        **sent,
    })
    assert request.command("alice", had_outgoing=False).derive_reply_from is expected
