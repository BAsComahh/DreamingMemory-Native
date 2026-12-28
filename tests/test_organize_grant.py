"""Organizer grants are private, independent of HTTP and revocable."""

import sqlite3

import pytest

from .external_api_support import bearer
from .test_external_api_routes import _make_api, _patch_request, _request

ORIGIN = "host:FriendMessage:alice"


async def _create(api, **options):
    body = {
        "mode": "organize",
        "name": "organizer",
        "allowed_scopes": [ORIGIN],
        "allowed_personas": ["tea"],
        "write_limit_per_min": 1,
        **options,
    }
    with _patch_request(_request(json_body=body)):
        return await api.external_create_key()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["organize", "replace"])
@pytest.mark.parametrize(
    "options",
    [
        {"allowed_scopes": None},
        {"allowed_scopes": [ORIGIN, ORIGIN]},
        {"allowed_scopes": ["host:GroupMessage:alice"]},
        {"allowed_scopes": ["host:FriendMessage:"]},
        {"allowed_scopes": ["host:FriendMessage:*"]},
        {"allowed_personas": []},
        {"allowed_personas": ["tea", "coffee"]},
        {"allowed_personas": [None]},
        {"scopes": ["plugin:organize", "read"]},
        {"scopes": ["plugin:replace", "plugin:organize"]},
        {"scopes": ["plugin:replace", "write"]},
    ],
)
async def test_reject_unbound_or_mixed_grants(tmp_path, mode, options):
    api, plugin = _make_api(tmp_path, enabled=False)
    plugin.context.service = object()
    assert (await _create(api, mode=mode, **options))["code"] == "invalid_request"
    assert await api.external_handler.get_service().list_keys() == []


@pytest.mark.asyncio
async def test_organizer_grant_lifecycle(tmp_path):
    api, plugin = _make_api(tmp_path, enabled=False)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None  # use the store's own SQLite reader
    http, http_token = await service.create_key("http", scopes=["write"])
    data = (await _create(api))["data"]
    grant = data["token"]
    key = data["key"]
    assert key["scopes"] == ["plugin:organize"]
    assert key["mode"] == "organize"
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
    assert (await service.authorize_organizer(grant, write=True)).id == key["id"]
    with pytest.raises(PermissionError, match="rate limit"):
        await service.authorize_organizer(grant, write=True)
    with _patch_request(_request()):
        revoked = await api.external_revoke_key(str(key["id"]))
    assert revoked["data"]["key"]["revoked_at"] is not None
    with pytest.raises(PermissionError, match="revoked"):
        await service.authorize_organizer(grant, write=False)


@pytest.mark.asyncio
async def test_replace_requires_its_own_private_grant_and_quota(tmp_path):
    api, plugin = _make_api(tmp_path, enabled=False)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None
    old = (await _create(api))["data"]["token"]
    data = (await _create(api, mode="replace", name="replace"))["data"]
    token, key = data["token"], data["key"]
    assert key["mode"] == "replace" and key["scopes"] == ["plugin:replace"]
    with _patch_request(_request()):
        assert (await api.external_list_keys())["data"]["keys"][-1] == key
    _, reader = await service.create_key("reader", scopes=["plugin:read"])
    _, http = await service.create_key("http", scopes=["write"])
    for other in (old, reader, http):
        with pytest.raises(PermissionError):
            await service.authorize_organizer(other, write=True, replace=True)
    with pytest.raises(PermissionError):
        await service.authorize_organizer(token, write=False)
    with pytest.raises(PermissionError):
        await service.authorize_plugin(token)
    plugin.config_manager.get_section("external_api")["enabled"] = True
    for action in ("recall", "write"):
        assert (
            await service.dispatch(action, headers=bearer(token))
        ).status_code == 403
    plugin.config_manager.get_section("external_api")["enabled"] = False

    record = await service.authorize_organizer(token, write=True, replace=True)
    assert record.allowed_scopes == [ORIGIN] and record.allowed_personas == ["tea"]
    with pytest.raises(PermissionError, match="rate limit"):
        await service.authorize_organizer(token, write=True, replace=True)
    await service.authorize_organizer(token, write=False, replace=True)
    await service.authorize_organizer(old, write=True)
    with _patch_request(_request(json_body={"id": key["id"]})):
        revoked = await api.external_revoke_key_post()
    assert revoked["data"]["key"]["revoked_at"] is not None
    with pytest.raises(PermissionError, match="revoked"):
        await service.authorize_organizer(token, write=False, replace=True)


@pytest.mark.asyncio
async def test_replace_rejects_wrong_mode_and_malformed_persisted_grants(tmp_path):
    api, plugin = _make_api(tmp_path)
    plugin.context.service = object()
    service = api.external_handler.get_service()
    service.memory_engine.db_connection = None
    for mode, scopes in (
        ("organize", ["plugin:replace"]),
        ("replace", ["plugin:organize"]),
        ("read", ["read", "plugin:replace"]),
        ("plugin", ["plugin:replace"]),
        ("read", "plugin:replace"),
    ):
        response = await _create(api, mode=mode, scopes=scopes)
        assert response["code"] == "invalid_request"
    data = (await _create(api, mode="replace", scopes=["plugin:replace"]))["data"]
    token = data["token"]
    db = sqlite3.connect(service.memory_engine.db_path)
    try:
        db.execute("UPDATE external_api_keys SET allowed_personas = '[123]'")
        db.commit()
        with pytest.raises(PermissionError, match="binding"):
            await service.authorize_organizer(token, write=False, replace=True)
        db.execute(
            "UPDATE external_api_keys SET allowed_personas = ?, scopes = ?",
            ('["tea"]', '["plugin:replace","read","write"]'),
        )
        db.commit()
        with pytest.raises(PermissionError):
            await service.authorize_organizer(token, write=True, replace=True)
        for action in ("recall", "write"):
            assert (
                await service.dispatch(action, headers=bearer(token))
            ).status_code == 403
    finally:
        db.close()
