"""Server-rendered administration UI for the ASR gateway."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.datastructures import UploadFile as StarletteUploadFile

from asr_gateway.admin_routes import (
    MAX_AUDIT_PAGE_LIMIT,
    MAX_IMPORT_BYTES,
    _bool_value,
    _cancel_admin_job,
    _key_record_public,
    _model_states,
    _overview_payload,
    _parse_time_filter,
    _resolve_catalog_model_id,
    _serialize_admin_job,
)
from asr_gateway.admin_sessions import (
    SESSION_COOKIE_NAME,
    AdminSession,
    AdminSessionManager,
    resolve_client_ip,
    verify_csrf,
)
from asr_gateway.api_catalog import build_api_catalog
from asr_gateway.catalog import CatalogError, parse_import_toml
from asr_gateway.errors import ApiError
from asr_gateway.job_store import JobStatus
from asr_gateway.keys import DEFAULT_ROTATION_GRACE_SECONDS, KeyError_
from asr_gateway.request_context import (
    get_audit_service,
    get_catalog_service,
    get_job_manager,
    get_job_store,
    get_key_service,
    get_recent_errors,
    get_registry,
    get_request_store,
    get_settings,
)
from asr_gateway.request_store import RequestStatus, serialize_request

_TEMPLATE_DIR = Path(__file__).with_name("templates")
_STATIC_DIR = Path(__file__).with_name("static")

_TEMPLATES = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)
_TEMPLATES.globals["len"] = len


def _format_timestamp(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        moment = datetime.fromtimestamp(float(value), UTC)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return "—"
        try:
            if raw.isdigit():
                moment = datetime.fromtimestamp(float(raw), UTC)
            else:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                moment = parsed.astimezone(UTC)
        except ValueError:
            return raw
    else:
        return str(value)
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC")


_TEMPLATES.filters["ts"] = _format_timestamp

ADMIN_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def install_admin_security_middleware(app: FastAPI) -> None:
    """Apply strict security headers to admin UI and admin API responses."""

    @app.middleware("http")
    async def admin_security(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response: Response = await call_next(request)
        path = request.url.path
        if path == "/admin" or path.startswith("/admin/") or path.startswith("/v1/admin"):
            response.headers.setdefault("Content-Security-Policy", ADMIN_CSP)
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault("Referrer-Policy", "no-referrer")
            response.headers.setdefault(
                "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
            )
            response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        return response


def _render(
    request: Request,
    template_name: str,
    context: dict[str, Any],
    *,
    status_code: int = 200,
) -> HTMLResponse:
    session: AdminSession | None = getattr(request.state, "admin_session", None)
    flashes = session.pop_flashes() if session is not None else []
    base_context: dict[str, Any] = {
        "request": request,
        "session": session,
        "csrf_token": session.csrf_token if session is not None else "",
        "flashes": flashes,
    }
    base_context.update(context)
    return HTMLResponse(
        _TEMPLATES.get_template(template_name).render(base_context),
        status_code=status_code,
    )


def _redirect(url: str, *, status_code: int = 303) -> RedirectResponse:
    return RedirectResponse(url, status_code=status_code)


def _require_ui_session(request: Request) -> AdminSession | Response:
    settings = get_settings(request)
    if not settings.admin_configured:
        raise ApiError(404, "The admin UI is not enabled.", code="not_found")
    manager: AdminSessionManager = request.app.state.admin_sessions
    session = manager.get_session(request.cookies.get(SESSION_COOKIE_NAME))
    if session is None:
        return _redirect("/admin/login")
    request.state.admin_session = session
    request.state.admin_session_id = session.session_id
    request.state.admin_actor = session.label
    request.state.api_key_label = session.label
    return session


def _require_csrf(session: AdminSession, form: Any) -> None:
    provided = form.get("_csrf")
    if not isinstance(provided, str) or not verify_csrf(session, provided):
        raise ApiError(
            403,
            "CSRF token validation failed. Reload the page and try again.",
            code="invalid_csrf",
        )


def _set_session_cookie(response: Response, request: Request, session: AdminSession) -> None:
    settings = get_settings(request)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session.session_id,
        max_age=int(settings.gateway.admin.session_absolute_seconds),
        path="/admin",
        secure=settings.gateway.admin.cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _clear_session_cookie(response: Response, request: Request) -> None:
    settings = get_settings(request)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/admin",
        secure=settings.gateway.admin.cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _ui_audit(
    request: Request,
    session: AdminSession | None,
    action: str,
    *,
    target: str | None = None,
    outcome: str = "success",
    detail: dict[str, Any] | None = None,
) -> None:
    get_audit_service(request).record(
        actor_label=session.label if session is not None else None,
        session_id=session.session_id if session is not None else None,
        action=action,
        target=target,
        outcome=outcome,
        detail=detail,
    )


def _flash(
    session: AdminSession | None, message: str, *, level: str = "info"
) -> None:
    if session is not None:
        session.add_flash(message, level=level)


def _form_text(form: Any, name: str) -> str | None:
    value = form.get(name)
    return value if isinstance(value, str) else None


def _parse_int_field(value: Any, default: int | None = None) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError:
            return stripped
    return value


def _parse_allowed_fields(form: Any) -> list[str] | None:
    if _bool_value(form.get("allow_all")):
        return None
    raw = form.get("allowed_models")
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _iso_or_none(value: float | None) -> str:
    if value is None:
        return ""
    return datetime.fromtimestamp(value, UTC).isoformat().replace("+00:00", "Z")


async def _read_ui_manifest(request: Request, form: Any) -> tuple[str, bool]:
    apply_toggles = _bool_value(form.get("apply_toggles"))
    upload = form.get("file")
    if isinstance(upload, StarletteUploadFile):
        raw = await upload.read(MAX_IMPORT_BYTES + 1)
        await upload.close()
        if len(raw) > MAX_IMPORT_BYTES:
            raise ApiError(
                413, "The uploaded model manifest is too large.", code="payload_too_large"
            )
        return raw.decode("utf-8", errors="replace"), apply_toggles
    text = form.get("toml")
    if isinstance(text, str) and text.strip():
        if len(text.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise ApiError(
                413, "The uploaded model manifest is too large.", code="payload_too_large"
            )
        return text, apply_toggles
    raise ApiError(
        422,
        "Upload a models TOML file or paste TOML text.",
        code="missing_manifest",
    )


def _keys_page_context(request: Request, *, new_key: str | None = None,
                       new_key_record: Any = None) -> dict[str, Any]:
    records = get_key_service(request).list()
    return {
        "keys": [_key_record_public(request, record) for record in records],
        "legacy_notice": get_audit_service(request).legacy_notice(),
        "new_key": new_key,
        "new_key_record": new_key_record,
    }


def register_admin_ui(app: Any) -> None:
    ui = APIRouter(prefix="/admin", include_in_schema=False)
    app.mount("/admin/static", StaticFiles(directory=str(_STATIC_DIR)), name="admin-static")

    @ui.get("/login")
    async def login_page(request: Request) -> Response:
        settings = get_settings(request)
        if not settings.admin_configured:
            raise ApiError(404, "The admin UI is not enabled.", code="not_found")
        manager: AdminSessionManager = request.app.state.admin_sessions
        existing = manager.get_session(request.cookies.get(SESSION_COOKIE_NAME))
        if existing is not None:
            return _redirect("/admin")
        return _render(request, "login.html", {"error": None})

    @ui.post("/login")
    async def login_submit(request: Request) -> Response:
        settings = get_settings(request)
        if not settings.admin_configured:
            raise ApiError(404, "The admin UI is not enabled.", code="not_found")
        manager: AdminSessionManager = request.app.state.admin_sessions
        form = await request.form()
        key_value = form.get("key")
        client_ip = resolve_client_ip(request, settings.gateway.admin)
        retry_after = manager.login_retry_after(client_ip)
        if retry_after is not None:
            get_audit_service(request).record(
                actor_label=None,
                action="auth.login",
                target=client_ip,
                outcome="failure",
                detail={"reason": "rate_limited"},
            )
            rendered = _TEMPLATES.get_template("login.html").render(
                {
                    "request": request,
                    "session": None,
                    "csrf_token": "",
                    "flashes": [],
                    "error": "Too many failed login attempts. Try again later.",
                }
            )
            return HTMLResponse(
                rendered,
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
        principal = (
            settings.authenticate_admin(key_value)
            if isinstance(key_value, str) and key_value
            else None
        )
        if principal is None:
            manager.record_login_failure(client_ip)
            get_audit_service(request).record(
                actor_label=None,
                action="auth.login",
                target=client_ip,
                outcome="failure",
                detail={"reason": "invalid_credentials"},
            )
            return _render(
                request,
                "login.html",
                {"error": "Invalid admin key."},
                status_code=401,
            )
        manager.record_login_success(client_ip)
        session = manager.create_session(principal.label)
        get_audit_service(request).record(
            actor_label=principal.label,
            session_id=session.session_id,
            action="auth.login",
            target=client_ip,
            outcome="success",
        )
        response = _redirect("/admin")
        _set_session_cookie(response, request, session)
        return response

    @ui.post("/logout")
    async def logout(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        manager: AdminSessionManager = request.app.state.admin_sessions
        manager.delete_session(session.session_id)
        _ui_audit(request, session, "auth.logout", target=session.session_id)
        response = _redirect("/admin/login")
        _clear_session_cookie(response, request)
        return response

    @ui.post("/logout-all")
    async def logout_all(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        manager: AdminSessionManager = request.app.state.admin_sessions
        cleared = manager.logout_all()
        _ui_audit(
            request, session, "auth.logout_all", detail={"sessions_cleared": cleared}
        )
        response = _redirect("/admin/login")
        _clear_session_cookie(response, request)
        return response

    async def overview_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        overview = await _overview_payload(request)
        return _render(
            request,
            "overview.html",
            {
                "active": "overview",
                "overview": overview,
                "legacy_notice": overview["legacy_notice"],
            },
        )

    ui.add_api_route("", overview_page, methods=["GET"])
    ui.add_api_route("/", overview_page, methods=["GET"])

    @ui.get("/_overview")
    async def overview_fragment(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        overview = await _overview_payload(request)
        return _render(request, "_overview.html", {"overview": overview})

    # -- models -----------------------------------------------------------

    async def models_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        service = get_catalog_service(request)
        entries, _error = await _model_states(request)
        runtime_by_model = {entry["model_id"]: entry for entry in entries}
        return _render(
            request,
            "models.html",
            {
                "active": "models",
                "models": service.all_model_views(),
                "runtime_by_model": runtime_by_model,
                "discovery": service.discovery_state(),
                "generation": service.store.catalog_generation(),
            },
        )

    ui.add_api_route("/models", models_page, methods=["GET"])

    @ui.post("/models/rescan")
    async def rescan_models_ui(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        try:
            result = await get_catalog_service(request).rescan_models(
                actor_label=session.label,
                session_id=session.session_id,
                reason="rescan",
                audit=True,
            )
        except CatalogError as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/models")
        changes = result.get("changes", {})
        _flash(
            session,
            "Rescanned models directory: "
            f"{len(changes.get('added', []))} added, "
            f"{len(changes.get('updated', []))} updated, "
            f"{len(changes.get('removed', []))} removed.",
            level="success",
        )
        return _redirect("/admin/models")

    @ui.post("/models/import/preview")
    async def import_preview(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        try:
            toml_text, apply_toggles = await _read_ui_manifest(request, form)
            incoming = parse_import_toml(toml_text)
        except (ApiError, CatalogError) as exc:
            message = exc.message if hasattr(exc, "message") else str(exc)
            _flash(session, message, level="error")
            return _redirect("/admin/models")
        except Exception as exc:
            _flash(session, f"Could not parse manifest: {exc}", level="error")
            return _redirect("/admin/models")
        preview = get_catalog_service(request).preview_import(
            incoming, apply_toggles=apply_toggles
        )
        return _render(
            request,
            "import_preview.html",
            {
                "active": "models",
                "preview": preview.public_dict(),
                "toml_text": toml_text,
                "apply_toggles": apply_toggles,
            },
        )

    @ui.post("/models/import/apply")
    async def import_apply(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        try:
            toml_text, apply_toggles = await _read_ui_manifest(request, form)
            incoming = parse_import_toml(toml_text)
        except Exception as exc:
            message = exc.message if hasattr(exc, "message") else str(exc)
            _flash(
                session,
                f"Could not apply manifest: {message}",
                level="error",
            )
            return _redirect("/admin/models")
        try:
            result = await get_catalog_service(request).apply_import(
                incoming,
                apply_toggles=apply_toggles,
                actor_label=session.label,
                session_id=session.session_id,
            )
        except CatalogError as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/models")
        _flash(
            session,
            "Applied manifest import: "
            f"{len(result.get('added', []))} added, "
            f"{len(result.get('updated', []))} updated, "
            f"{len(result.get('removed_from_toml', []))} retained.",
            level="success",
        )
        return _redirect("/admin/models")

    async def model_action(request: Request, model_id: str, *, action: str) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        service = get_catalog_service(request)
        try:
            resolved = _resolve_catalog_model_id(request, model_id)
            request.state.model_id = resolved
            if action == "enable":
                await service.enable_model(
                    resolved,
                    actor_label=session.label,
                    session_id=session.session_id,
                )
                message = f"Enabled model {resolved}."
            elif action == "disable":
                await service.disable_model(
                    resolved,
                    force=False,
                    actor_label=session.label,
                    session_id=session.session_id,
                )
                message = f"Disabled model {resolved} after draining active work."
            else:
                result = await service.disable_model(
                    resolved,
                    force=True,
                    actor_label=session.label,
                    session_id=session.session_id,
                )
                message = (
                    f"Force-stopped model {resolved}; "
                    f"cancelled {result.get('cancelled_jobs', 0)} job(s)."
                )
        except (CatalogError, ApiError) as exc:
            message = exc.message if hasattr(exc, "message") else str(exc)
            _flash(session, message, level="error")
            return _redirect("/admin/models")
        _flash(session, message, level="success")
        return _redirect("/admin/models")

    @ui.post("/models/{model_id}/enable")
    async def enable_model_ui(model_id: str, request: Request) -> Response:
        return await model_action(request, model_id, action="enable")

    @ui.post("/models/{model_id}/disable")
    async def disable_model_ui(model_id: str, request: Request) -> Response:
        return await model_action(request, model_id, action="disable")

    @ui.post("/models/{model_id}/force-stop")
    async def force_stop_model_ui(model_id: str, request: Request) -> Response:
        return await model_action(request, model_id, action="force_stop")

    @ui.post("/models/{model_id}/remove")
    async def remove_model_ui(model_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        service = get_catalog_service(request)
        resolved = model_id
        for model in service.store.list_models():
            if model.id == model_id:
                resolved = model.id
                break
            aliases = model.definition.get("aliases") or []
            if model_id in aliases:
                resolved = model.id
                break
        request.state.model_id = resolved
        try:
            await service.remove_model(
                resolved,
                actor_label=session.label,
                session_id=session.session_id,
            )
        except CatalogError as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/models")
        _flash(session, f"Removed model {resolved} from the catalogue.", level="success")
        return _redirect("/admin/models")

    # -- API keys ---------------------------------------------------------

    @ui.get("/keys")
    async def keys_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        return _render(
            request,
            "keys.html",
            {"active": "keys", **_keys_page_context(request)},
        )

    @ui.post("/keys")
    async def create_key_ui(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        key_service = get_key_service(request)
        try:
            record, token = key_service.create(
                label=form.get("label"),
                allowed_models=_parse_allowed_fields(form),
                rate_limit_per_minute=_parse_int_field(form.get("rate_limit_per_minute")),
                expires_at=(_form_text(form, "expires_at") or "").strip() or None,
                actor_label=session.label,
            )
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/keys")
        _ui_audit(
            request,
            session,
            "keys.create",
            target=record.id,
            detail={
                "label": record.label,
                "allowed_models": record.allowed_models,
                "rate_limit_per_minute": record.rate_limit_per_minute,
                "expires_at": record.expires_at,
            },
        )
        return _render(
            request,
            "keys.html",
            {
                "active": "keys",
                **_keys_page_context(
                    request, new_key=token, new_key_record=record
                ),
            },
            status_code=201,
        )

    @ui.get("/keys/{key_id}")
    async def edit_key_page(key_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        try:
            record = get_key_service(request).get(key_id)
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/keys")
        public = _key_record_public(request, record)
        allowed_value = (
            "" if record.allowed_models is None else ", ".join(record.allowed_models)
        )
        return _render(
            request,
            "key_form.html",
            {
                "active": "keys",
                "key": public,
                "expires_value": _iso_or_none(record.expires_at),
                "allowed_value": allowed_value,
            },
        )

    @ui.post("/keys/{key_id}/edit")
    async def edit_key_submit(key_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        key_service = get_key_service(request)
        try:
            record = key_service.edit(
                key_id,
                label=form.get("label"),
                allowed_models=_parse_allowed_fields(form),
                rate_limit_per_minute=_parse_int_field(form.get("rate_limit_per_minute")),
                expires_at=(_form_text(form, "expires_at") or "").strip() or None,
                actor_label=session.label,
            )
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect(f"/admin/keys/{key_id}")
        _ui_audit(
            request,
            session,
            "keys.edit",
            target=key_id,
            detail={
                "label": record.label,
                "allowed_models": record.allowed_models,
                "rate_limit_per_minute": record.rate_limit_per_minute,
                "expires_at": record.expires_at,
            },
        )
        _flash(session, f"Updated key {record.label}.", level="success")
        return _redirect("/admin/keys")

    @ui.post("/keys/{key_id}/rotate")
    async def rotate_key_ui(key_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        grace = _parse_int_field(
            form.get("grace_seconds"), DEFAULT_ROTATION_GRACE_SECONDS
        )
        key_service = get_key_service(request)
        try:
            record, token = key_service.rotate(
                key_id, grace_seconds=grace, actor_label=session.label
            )
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/keys")
        _ui_audit(
            request,
            session,
            "keys.rotate",
            target=key_id,
            detail={
                "grace_seconds": grace,
                "grace_until": record.previous_valid_until,
                "previous_last4": record.previous_last4,
            },
        )
        return _render(
            request,
            "keys.html",
            {
                "active": "keys",
                **_keys_page_context(
                    request, new_key=token, new_key_record=record
                ),
            },
        )

    @ui.post("/keys/{key_id}/revoke-rotation")
    async def revoke_rotation_ui(key_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        try:
            get_key_service(request).revoke_rotation(key_id)
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/keys")
        _ui_audit(request, session, "keys.revoke_rotation", target=key_id)
        _flash(session, "Ended the rotation grace window.", level="success")
        return _redirect("/admin/keys")

    @ui.post("/keys/{key_id}/revoke")
    async def revoke_key_ui(key_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        cancel_jobs = _bool_value(form.get("cancel_jobs"))
        reason_raw = form.get("reason")
        reason = reason_raw if isinstance(reason_raw, str) and reason_raw.strip() else None
        key_service = get_key_service(request)
        try:
            key_service.revoke(key_id, actor_label=session.label, reason=reason)
        except KeyError_ as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/keys")
        cancelled = 0
        if cancel_jobs:
            cancelled = await get_catalog_service(request).cancel_jobs_for_key(key_id)
        _ui_audit(
            request,
            session,
            "keys.revoke",
            target=key_id,
            detail={
                "cancel_jobs": cancel_jobs,
                "cancelled_jobs": cancelled,
                "reason": reason,
            },
        )
        _flash(session, "Revoked API key.", level="success")
        return _redirect("/admin/keys")

    @ui.post("/keys/legacy-notice/ack")
    async def ack_legacy_notice_ui(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        get_audit_service(request).acknowledge_legacy_notice()
        _ui_audit(request, session, "keys.legacy_notice_ack")
        _flash(session, "Legacy key import notice acknowledged.", level="success")
        return _redirect("/admin/keys")

    # -- jobs -------------------------------------------------------------

    @ui.get("/jobs")
    async def jobs_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        store = get_job_store(request)
        status_raw = (request.query_params.get("status") or "").strip()
        model_raw = (request.query_params.get("model") or "").strip()
        owner_raw = (request.query_params.get("owner") or "").strip()
        limit_raw = _parse_int_field(request.query_params.get("limit"), 50)
        offset_raw = _parse_int_field(request.query_params.get("offset"), 0)
        limit = limit_raw if isinstance(limit_raw, int) and 1 <= limit_raw <= 100 else 50
        offset = offset_raw if isinstance(offset_raw, int) and offset_raw >= 0 else 0
        status_filter: JobStatus | None = None
        if status_raw:
            try:
                status_filter = JobStatus(status_raw.lower())
            except ValueError:
                _flash(session, f"Invalid job status {status_raw!r}.", level="error")
                return _redirect("/admin/jobs")
        model_filter: str | None = None
        if model_raw:
            resolved = get_registry(request).resolve(model_raw)
            model_filter = resolved.id if resolved is not None else model_raw
        records, total = store.list_jobs(
            owner=owner_raw or None,
            status=status_filter,
            model=model_filter,
            limit=limit,
            offset=offset,
        )
        counts = store.count_by_status(owner=owner_raw or None, model=model_filter)
        filters = {"status": status_raw, "model": model_raw, "owner": owner_raw}
        base_params = {k: v for k, v in filters.items() if v}
        base_params["limit"] = str(limit)
        prev_query = urlencode({**base_params, "offset": str(max(0, offset - limit))})
        next_query = urlencode({**base_params, "offset": str(offset + limit)})
        return _render(
            request,
            "jobs.html",
            {
                "active": "jobs",
                "jobs": [_serialize_admin_job(record) for record in records],
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(records) < total,
                "summary": {
                    "total": sum(counts.values()),
                    "by_status": counts,
                },
                "filters": filters,
                "prev_query": prev_query,
                "next_query": next_query,
            },
        )

    @ui.post("/jobs/{job_id}/cancel")
    async def cancel_job_ui(job_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        request.state.job_id = job_id
        try:
            await _cancel_admin_job(request, job_id)
        except ApiError as exc:
            _ui_audit(
                request,
                session,
                "jobs.cancel",
                target=job_id,
                outcome="failure",
                detail={"error": exc.code},
            )
            _flash(session, exc.message, level="error")
            return _redirect("/admin/jobs")
        _ui_audit(request, session, "jobs.cancel", target=job_id)
        _flash(session, f"Cancelled job {job_id}.", level="success")
        return _redirect("/admin/jobs")

    @ui.post("/jobs/{job_id}/delete")
    async def delete_job_ui(job_id: str, request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        form = await request.form()
        _require_csrf(session, form)
        request.state.job_id = job_id
        store = get_job_store(request)
        manager = get_job_manager(request)
        record = store.get_job(job_id)
        if record is None:
            _ui_audit(
                request,
                session,
                "jobs.delete",
                target=job_id,
                outcome="failure",
                detail={"error": "job_not_found"},
            )
            _flash(session, "The requested job does not exist.", level="error")
            return _redirect("/admin/jobs")
        await manager.abort_job(job_id)
        manager.discard_job_directory(job_id)
        store.delete_job(job_id)
        _ui_audit(
            request,
            session,
            "jobs.delete",
            target=job_id,
            detail={"status": record.status.value, "owner": record.owner},
        )
        _flash(session, f"Deleted job {job_id}.", level="success")
        return _redirect("/admin/jobs")

    # -- sync requests ----------------------------------------------------

    @ui.get("/requests")
    async def requests_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        store = get_request_store(request)
        status_raw = (request.query_params.get("status") or "").strip()
        model_raw = (request.query_params.get("model") or "").strip()
        owner_raw = (request.query_params.get("owner") or "").strip()
        search_raw = (request.query_params.get("search") or "").strip()
        limit_raw = _parse_int_field(request.query_params.get("limit"), 50)
        offset_raw = _parse_int_field(request.query_params.get("offset"), 0)
        limit = limit_raw if isinstance(limit_raw, int) and 1 <= limit_raw <= 100 else 50
        offset = offset_raw if isinstance(offset_raw, int) and offset_raw >= 0 else 0
        status_filter: RequestStatus | None = None
        if status_raw:
            try:
                status_filter = RequestStatus(status_raw.lower())
            except ValueError:
                _flash(session, f"Invalid request status {status_raw!r}.", level="error")
                return _redirect("/admin/requests")
        model_filter: str | None = None
        if model_raw:
            resolved = get_registry(request).resolve(model_raw)
            model_filter = resolved.id if resolved is not None else model_raw
        records, total = store.list_requests(
            owner=owner_raw or None,
            status=status_filter,
            model=model_filter,
            search=search_raw or None,
            limit=limit,
            offset=offset,
        )
        counts = store.count_by_status(owner=owner_raw or None, model=model_filter)
        filters = {
            "status": status_raw,
            "model": model_raw,
            "owner": owner_raw,
            "search": search_raw,
        }
        base_params = {k: v for k, v in filters.items() if v}
        base_params["limit"] = str(limit)
        prev_query = urlencode({**base_params, "offset": str(max(0, offset - limit))})
        next_query = urlencode({**base_params, "offset": str(offset + limit)})
        return _render(
            request,
            "requests.html",
            {
                "active": "requests",
                "requests": [serialize_request(record, admin=True) for record in records],
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(records) < total,
                "summary": {
                    "total": sum(counts.values()),
                    "by_status": counts,
                },
                "filters": filters,
                "prev_query": prev_query,
                "next_query": next_query,
            },
        )

    # -- errors -----------------------------------------------------------

    @ui.get("/errors")
    async def errors_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        store = get_recent_errors(request)
        entries = store.snapshot() if store is not None else []
        model_filter = (request.query_params.get("model") or "").strip()
        if model_filter:
            resolved = get_registry(request).resolve(model_filter)
            canonical = resolved.id if resolved is not None else model_filter
            entries = [e for e in entries if e.get("model_id") == canonical]
        return _render(
            request,
            "errors.html",
            {
                "active": "errors",
                "errors": entries[:100],
                "model_filter": model_filter,
            },
        )

    # -- audit ------------------------------------------------------------

    @ui.get("/audit")
    async def audit_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        q = request.query_params
        filters = {
            "action": (q.get("action") or "").strip(),
            "actor_label": (q.get("actor_label") or "").strip(),
            "target": (q.get("target") or "").strip(),
            "outcome": (q.get("outcome") or "").strip(),
            "since": (q.get("since") or "").strip(),
            "until": (q.get("until") or "").strip(),
        }
        limit_raw = _parse_int_field(q.get("limit"), 50)
        offset_raw = _parse_int_field(q.get("offset"), 0)
        limit = (
            limit_raw
            if isinstance(limit_raw, int) and 1 <= limit_raw <= MAX_AUDIT_PAGE_LIMIT
            else 50
        )
        offset = offset_raw if isinstance(offset_raw, int) and offset_raw >= 0 else 0
        try:
            since = _parse_time_filter(filters["since"] or None, name="since")
            until = _parse_time_filter(filters["until"] or None, name="until")
        except ApiError as exc:
            _flash(session, exc.message, level="error")
            return _redirect("/admin/audit")
        records, total = get_audit_service(request).list(
            action=filters["action"] or None,
            actor_label=filters["actor_label"] or None,
            target=filters["target"] or None,
            outcome=filters["outcome"] or None,
            since=since,
            until=until,
            limit=limit,
            offset=offset,
        )
        base_params = {k: v for k, v in filters.items() if v}
        base_params["limit"] = str(limit)
        prev_query = urlencode({**base_params, "offset": str(max(0, offset - limit))})
        next_query = urlencode({**base_params, "offset": str(offset + limit)})
        return _render(
            request,
            "audit.html",
            {
                "active": "audit",
                "entries": [record.public_dict() for record in records],
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(records) < total,
                "filters": filters,
                "prev_query": prev_query,
                "next_query": next_query,
            },
        )

    # -- API reference ----------------------------------------------------

    async def catalog_page(request: Request) -> Response:
        session = _require_ui_session(request)
        if isinstance(session, Response):
            return session
        service = get_catalog_service(request)
        catalog = build_api_catalog(
            base_url=str(request.base_url).rstrip("/"),
            model_data=service.all_model_views(),
            key_count=len(get_key_service(request).list()),
            public_docs_enabled=get_settings(request).gateway.expose_docs,
        )
        return _render(
            request,
            "catalog.html",
            {"active": "catalog", "catalog": catalog},
        )

    ui.add_api_route("/catalog", catalog_page, methods=["GET"])
    ui.add_api_route("/api-reference", catalog_page, methods=["GET"])

    app.include_router(ui)


__all__ = [
    "ADMIN_CSP",
    "install_admin_security_middleware",
    "register_admin_ui",
]
