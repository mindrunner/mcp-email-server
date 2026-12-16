from __future__ import annotations

import sqlite3
from contextlib import closing
from email.mime.text import MIMEText
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_email_server import managed as managed_module
from mcp_email_server.adapters.mutations import ClassicMutationProvider
from mcp_email_server.application.mutations import (
    AppendMutationOutcome,
    DraftAppendCommand,
    SaveToMailboxCommand,
    validate_draft_identity_key,
)
from mcp_email_server.config import EmailSettings
from mcp_email_server.managed import ManagedCatalog
from tests.test_managed_catalog import FakeSecretStore, _catalog, _harden_private_test_file, _private_directory, _server
from tests.test_mutation_application import _account


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "draft", "expected"), [("id4", True, "id4"), ("id4", False, None), (None, True, None)])
async def test_draft_append_writes_identity_key_only_for_drafts(
    email_settings, key: str | None, draft: bool, expected: str | None
) -> None:
    message = MIMEText("body")
    handler = MagicMock()
    handler.email_settings = email_settings
    handler.incoming_client.compose_message = MagicMock(return_value=message)
    handler.incoming_client.append_to_mailbox_with_outcome = AsyncMock(
        return_value=AppendMutationOutcome("succeeded", "id", mailbox="Drafts")
    )
    command_type = DraftAppendCommand if draft else SaveToMailboxCommand
    command = command_type("primary", (), "Subject", "Body", mailbox="Drafts", flags=(r"\Draft",))
    await ClassicMutationProvider(handler).save_to_mailbox(command, _account(draft_identity_key=key))
    assert message["X-Identity-Key"] == expected


@pytest.mark.parametrize("key", ["", "id 4", "id4\r\nBcc: x@evil.test", "x" * 65, "ïd4"])
def test_draft_identity_key_rejects_header_unsafe_values(key: str) -> None:
    with pytest.raises(ValueError, match="draft_identity_key"):
        validate_draft_identity_key(key)


def test_env_account_carries_draft_identity_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_EMAIL_SERVER_EMAIL_ADDRESS", "mail@example.test")
    monkeypatch.setenv("MCP_EMAIL_SERVER_PASSWORD", "secret")
    monkeypatch.setenv("MCP_EMAIL_SERVER_IMAP_HOST", "imap.example.test")
    monkeypatch.setenv("MCP_EMAIL_SERVER_DRAFT_IDENTITY_KEY", "id4")
    account = EmailSettings.from_env()
    assert account is not None
    assert account.draft_identity_key == "id4"


def test_legacy_settings_reject_invalid_draft_identity_key(email_settings) -> None:
    data = email_settings.model_dump()
    data["draft_identity_key"] = "id4"
    assert EmailSettings.model_validate(data).draft_identity_key == "id4"
    data["draft_identity_key"] = "bad key"
    with pytest.raises(ValueError, match="draft_identity_key"):
        EmailSettings.model_validate(data)


def test_managed_account_stores_and_updates_draft_identity_key(tmp_path) -> None:
    catalog = _catalog(tmp_path, FakeSecretStore())
    catalog.add_account(
        name="main",
        full_name="Main",
        email_address="mail@example.test",
        incoming=_server(),
        outgoing=None,
        draft_identity_key="id4",
    )
    catalog.set_secret("main", "incoming", "secret")
    assert catalog.show_account("main").draft_identity_key == "id4"
    assert catalog.load_account("main", roles=("incoming",)).draft_identity_key == "id4"
    assert catalog.load_settings().emails[0].draft_identity_key == "id4"

    revision = catalog.show_account("main").revision
    catalog.update_account("main", expected_revision=revision, derive_reply_from=True)
    assert catalog.show_account("main").draft_identity_key == "id4"
    catalog.update_account(
        "main", expected_revision=revision + 1, draft_identity_key=None, update_draft_identity_key=True
    )
    assert catalog.show_account("main").draft_identity_key is None
    with pytest.raises(ValueError, match="draft_identity_key"):
        catalog.update_account(
            "main", expected_revision=revision + 2, draft_identity_key="bad key", update_draft_identity_key=True
        )


@pytest.mark.parametrize("source_version", [9, 10])
def test_catalog_migrates_to_unset_draft_identity_key(tmp_path, source_version: int) -> None:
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
        name="main", full_name="Main", email_address="mail@example.test", incoming=_server(), outgoing=None
    )
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT version FROM schema_metadata").fetchone()[0] == managed_module.SCHEMA_VERSION
    assert catalog.show_account("main").draft_identity_key is None


def test_cli_sets_shows_and_clears_draft_identity_key(monkeypatch, tmp_path, fake_keyring) -> None:
    from typer.testing import CliRunner

    from mcp_email_server.cli import app
    from tests.test_managed_cli import _base_account_args, _json_document

    parent = _private_directory(tmp_path / "draft-key-cli")
    monkeypatch.setenv("MCP_EMAIL_SERVER_CONFIG_PATH", str(parent / "config.toml"))
    runner = CliRunner()
    assert runner.invoke(app, ["config", "init", "--database", str(parent / "catalog.db")]).exit_code == 0
    added = runner.invoke(app, [*_base_account_args(), "--draft-identity-key", "id4"], input="x\n")
    assert added.exit_code == 0, added.output
    shown = _json_document(runner.invoke(app, ["account", "show", "alice", "--json"]))["data"]
    assert shown["draft_identity_key"] == "id4"
    assert "draft_identity_key=id4" in runner.invoke(app, ["account", "show", "alice"]).output
    update = ["account", "update", "alice", "--expected-revision", str(shown["revision"])]
    assert runner.invoke(app, [*update, "--draft-identity-key", ""]).exit_code == 0
    assert (
        _json_document(runner.invoke(app, ["account", "show", "alice", "--json"]))["data"]["draft_identity_key"] is None
    )


def test_legacy_import_carries_draft_identity_key(monkeypatch, tmp_path, fake_keyring) -> None:
    from typer.testing import CliRunner

    from mcp_email_server.cli import app

    parent = _private_directory(tmp_path / "draft-key-import")
    config_path = parent / "config.toml"
    database = parent / "catalog.sqlite3"
    config_path.write_text(
        """credential_storage = "plaintext"

[[emails]]
account_name = "stored"
full_name = "Stored User"
email_address = "stored@example.test"
draft_identity_key = "id7"

[emails.incoming]
user_name = "stored@example.test"
password = "stored-secret"
host = "imap.stored.example.test"
port = 993
"""
    )
    config_path.chmod(0o600)
    monkeypatch.setenv("MCP_EMAIL_SERVER_CONFIG_PATH", str(config_path))
    runner = CliRunner()
    assert runner.invoke(app, ["config", "init", "--database", str(database)]).exit_code == 0
    preview = runner.invoke(app, ["config", "import-legacy"])
    assert "draft_identity_key=id7" in preview.output
    applied = runner.invoke(app, ["config", "import-legacy", "--apply"], input="IMPORT\n")
    assert applied.exit_code == 0, applied.output
    assert ManagedCatalog(database).show_account("stored").draft_identity_key == "id7"


@pytest.mark.parametrize(
    ("sent", "expected", "update"),
    [({}, None, False), ({"draft_identity_key": "id4"}, "id4", True), ({"draft_identity_key": ""}, None, True)],
)
def test_web_ui_update_changes_draft_identity_key_only_when_sent(
    sent: dict[str, object], expected: str | None, update: bool
) -> None:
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
    command = request.command("alice", had_outgoing=False)
    assert (command.draft_identity_key, command.update_draft_identity_key) == (expected, update)
