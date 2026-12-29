"""Organizer grants are private, independent of HTTP and revocable."""

import sqlite3

import pytest

from .external_api_support import bearer
from .test_external_api_routes import _make_api, _patch_request, _request

ORIGIN = "host:FriendMessage:alice"


async def _create(api, **options):
    body = {
        "mode": "atom_events",
        "name": "organizer",
        "allowed_scopes": [ORIGIN],
        "allowed_personas": ["tea"],
        "write_limit_per_min": 1,
        **options,
    }
    with _patch_request(_request(json_body=body)):
        return await api.external_create_key()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"allowed_scopes": None},
        {"allowed_scopes": [ORIGIN, ORIGIN]},
        {"allowed_scopes": ["host:GroupMessage:alice"]},
        {"allowed_scopes": ["host:FriendMessage:"]},
        {"allowed_scopes": ["host:FriendMessage:*"]},
        {"allowed_scopes": ["host:FriendMessage:alice:bob"]},
        {"allowed_personas": []},
        {"allowed_personas": ["tea", "coffee"]},
        {"allowed_personas": [None]},
        {"allowed_personas": ["tea，coffee"]},
        {"allowed_personas": ["*"]},
        {"scopes": ["plugin:atom-events", "read"]},
        {"scopes": ["plugin:replace"]},
        {"mode": "organize", "scopes": ["read"]},
        {"mode": "replace", "scopes": ["write"]},
        {"mode": "plugin", "scopes": ["plugin:atom-events"]},
        {"mode": "read", "scopes": ["plugin:atom-events"]},
        {"mode": "write", "scopes": ["plugin:read"]},
        {"mode": "read", "scopes": ["plugin:atom-events", "read"]},
        {"mode": "write", "scopes": "plugin:atom-events"},
        {"mode": "write", "scopes": ["write", " Plugin:Replace "]},
    ],
)
async def test_reject_unbound_or_mixed_grants(tmp_path, options):
    api, plugin = _make_api(tmp_path)
    plugin.context.service = object()
    assert (await _create(api, **options))["code"] == "invalid_request"
    assert await api.external_handler.get_service().list_keys() == []


@pytest.mark.asyncio
async def test_organizer_grant_lifecycle(tmp_path):
    api, plugin = _make_api(tmp_path, enabled=False)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None  # use the store's own SQLite reader
    http, http_token = await service.create_key("http", scopes=["write"])
    data = (await _create(api, scopes=["plugin:atom-events"], rate_limit_per_min=1))[
        "data"
    ]
    grant = data["token"]
    key = data["key"]
    assert key["scopes"] == ["plugin:atom-events"]
    assert key["mode"] == "atom_events"
    with _patch_request(_request()):
        assert (await api.external_list_keys())["data"]["keys"] == [key]
        assert (await api.external_revoke_key(str(http.id)))["code"] == "not_found"

    _, reader = await service.create_key("reader", scopes=["plugin:read"])
    for token in (reader, http_token):
        with pytest.raises(PermissionError):
            await service.authorize_organizer(token, write=True)
    with pytest.raises(PermissionError):
        await service.authorize_plugin(grant)
    plugin.config_manager.get_section("external_api")["enabled"] = True
    for action in ("health", "write"):
        assert (
            await service.dispatch(action, headers=bearer(grant))
        ).status_code == 403
    plugin.config_manager.get_section("external_api")["enabled"] = False

    record = await service.authorize_organizer(grant, write=False)
    assert record.allowed_scopes == [ORIGIN] and record.allowed_personas == ["tea"]
    with pytest.raises(PermissionError, match="rate limit"):
        await service.authorize_organizer(grant, write=False)
    assert (await service.authorize_organizer(grant, write=True)).id == key["id"]
    with pytest.raises(PermissionError, match="rate limit"):
        await service.authorize_organizer(grant, write=True)
    with _patch_request(_request(json_body={"id": key["id"]})):
        revoked = await api.external_revoke_key_post()
    assert revoked["data"]["key"]["revoked_at"] is not None
    with pytest.raises(PermissionError, match="revoked"):
        await service.authorize_organizer(grant, write=False)


@pytest.mark.asyncio
async def test_readers_and_http_keys_cannot_be_mixed_with_private_grants(tmp_path):
    api, _ = _make_api(tmp_path)
    assert (await _create(api))["status"] == "error"  # no plugin service
    service = api.external_handler.get_service()
    for scope in (
        "plugin:read",
        "plugin:organize",
        "plugin:replace",
        "plugin:atom-events",
    ):
        with pytest.raises(ValueError):
            await service.create_key("mixed", scopes=[scope, "write"])
    assert await service.list_keys() == []


@pytest.mark.asyncio
async def test_plugin_and_background_remain_read_only(tmp_path):
    api, plugin = _make_api(tmp_path, enabled=False)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None
    for mode in ("plugin", "background"):
        data = (await _create(api, name=mode, mode=mode))["data"]
        record = await service.authorize_plugin(data["token"])
        assert record.scopes == ["plugin:read"]
        assert record.allowed_scopes == ([ORIGIN] if mode == "background" else None)
        with pytest.raises(PermissionError):
            await service.authorize_organizer(data["token"], write=False)


@pytest.mark.asyncio
async def test_old_and_malformed_persisted_grants_do_not_gain_access(tmp_path):
    api, plugin = _make_api(tmp_path)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None
    token = (await _create(api))["data"]["token"]
    db = sqlite3.connect(service.memory_engine.db_path)
    try:
        db.execute("UPDATE external_api_keys SET allowed_personas = '[123]'")
        db.commit()
        with pytest.raises(PermissionError, match="binding"):
            await service.authorize_organizer(token, write=False)
        for scopes in (
            '["plugin:organize"]',
            '["plugin:replace"]',
            '["plugin:atom-events","read","write"]',
            '["read"," Plugin:Replace "]',
            '["read",null]',
            '["plugin:atom-events"',
        ):
            db.execute(
                "UPDATE external_api_keys SET allowed_personas = ?, scopes = ?",
                ('["tea"]', scopes),
            )
            db.commit()
            with pytest.raises(PermissionError):
                await service.authorize_organizer(token, write=True)
            for action in ("recall", "write"):
                assert (
                    await service.dispatch(action, headers=bearer(token))
                ).status_code == 403
    finally:
        db.close()
