"""Bundled speech fixtures and model/language metadata for target-host checks."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from asr_deploy.common import DeploymentError
from asr_gateway.languages import normalize_language

FIXTURE_MANIFEST_NAME = "manifest.json"
FIXTURE_PROVENANCE_NAME = "PROVENANCE.md"
FIXTURE_MANIFEST_VERSION = 1


class AcceptanceError(DeploymentError):
    """A smoke/load acceptance check could not be configured or completed."""


@dataclass(frozen=True)
class ModelTarget:
    """Enabled model metadata needed to select a fixture and request language."""

    id: str
    aliases: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()

    @property
    def references(self) -> tuple[str, ...]:
        return (self.id, *self.aliases)


@dataclass(frozen=True)
class Fixture:
    """A bundled speech fixture or a per-model override."""

    id: str
    path: Path
    languages: tuple[str, ...] = ()
    description: str = ""
    is_override: bool = False


@dataclass(frozen=True)
class FixtureOverride:
    """Parsed ``MODEL=PATH`` or ``MODEL=LANG:PATH`` fixture override."""

    reference: str
    path: Path
    language: str | None = None


@dataclass(frozen=True)
class SelectedFixture:
    """The model target, chosen fixture, and languages accepted in responses."""

    model: ModelTarget
    fixture: Fixture
    language_hint: str | None
    allowed_languages: frozenset[str]


def _parse_languages(value: object, *, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise AcceptanceError(f"{label} must be a list of language codes")
    result: list[str] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, str):
            raise AcceptanceError(f"{label}[{index}] must be a string")
        try:
            code = normalize_language(raw)
        except ValueError as exc:
            raise AcceptanceError(f"{label}[{index}]: {exc}") from None
        if code not in result:
            result.append(code)
    return tuple(result)


def _parse_aliases(value: object, *, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise AcceptanceError(f"{label} must be a list of strings")
    aliases: list[str] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, str) or not raw.strip():
            raise AcceptanceError(f"{label}[{index}] must be a non-empty string")
        alias = raw.strip()
        if alias not in aliases:
            aliases.append(alias)
    return tuple(aliases)


def _validate_unique_references(models: Sequence[ModelTarget], *, label: str) -> None:
    seen: dict[str, str] = {}
    for model in models:
        for reference in model.references:
            previous = seen.get(reference)
            if previous is not None:
                raise AcceptanceError(
                    f"{label} declares model reference {reference!r} for both "
                    f"{previous!r} and {model.id!r}"
                )
            seen[reference] = model.id


def parse_models_payload(payload: object) -> list[ModelTarget]:
    """Parse the public ``GET /v1/models`` response into enabled model targets."""

    if not isinstance(payload, dict):
        raise AcceptanceError("GET /v1/models returned a non-object JSON response")
    raw_models = payload.get("data")
    if not isinstance(raw_models, list):
        raise AcceptanceError("GET /v1/models response is missing its data list")
    models: list[ModelTarget] = []
    for index, raw in enumerate(raw_models):
        label = f"GET /v1/models data[{index}]"
        if not isinstance(raw, dict):
            raise AcceptanceError(f"{label} must be an object")
        model_id = raw.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise AcceptanceError(f"{label}.id must be a non-empty string")
        aliases = _parse_aliases(raw.get("aliases", []), label=f"{label}.aliases")
        languages = _parse_languages(
            raw.get("languages", []), label=f"{label}.languages"
        )
        models.append(
            ModelTarget(
                id=model_id.strip(),
                aliases=aliases,
                languages=languages,
            )
        )
    if not models:
        raise AcceptanceError("GET /v1/models returned no enabled models")
    _validate_unique_references(models, label="GET /v1/models response")
    return models


def load_model_manifest(path: Path) -> list[ModelTarget]:
    """Read enabled models from a TOML model manifest without touching snapshots."""

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise AcceptanceError(f"cannot read model manifest {path}: {exc}") from None
    try:
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        raise AcceptanceError(f"cannot parse model manifest {path}: invalid UTF-8") from None
    except tomllib.TOMLDecodeError as exc:
        raise AcceptanceError(f"cannot parse model manifest {path}: {exc}") from None
    raw_models = parsed.get("models")
    if not isinstance(raw_models, list):
        raise AcceptanceError(f"model manifest {path} must define [[models]] entries")
    models: list[ModelTarget] = []
    for index, raw in enumerate(raw_models):
        label = f"model manifest {path} models[{index}]"
        if not isinstance(raw, dict):
            raise AcceptanceError(f"{label} must be a table")
        model_id = raw.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise AcceptanceError(f"{label}.id must be a non-empty string")
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise AcceptanceError(f"{label}.enabled must be a boolean")
        if not enabled:
            continue
        aliases = _parse_aliases(raw.get("aliases", []), label=f"{label}.aliases")
        languages = _parse_languages(
            raw.get("languages", []), label=f"{label}.languages"
        )
        models.append(
            ModelTarget(
                id=model_id.strip(),
                aliases=aliases,
                languages=languages,
            )
        )
    if not models:
        raise AcceptanceError(f"model manifest {path} has no enabled models")
    _validate_unique_references(models, label=f"model manifest {path}")
    return models


def load_fixture_catalog(fixtures_dir: Path) -> list[Fixture]:
    """Load and validate the bundled fixture manifest next to the WAV files."""

    fixtures_dir = fixtures_dir.resolve()
    if not fixtures_dir.is_dir():
        raise AcceptanceError(f"fixture directory does not exist: {fixtures_dir}")
    manifest_path = fixtures_dir / FIXTURE_MANIFEST_NAME
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AcceptanceError(f"cannot read fixture manifest {manifest_path}: {exc}") from None
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AcceptanceError(f"cannot parse fixture manifest {manifest_path}: {exc}") from None
    if not isinstance(payload, dict):
        raise AcceptanceError(f"fixture manifest {manifest_path} root must be an object")
    if payload.get("version") != FIXTURE_MANIFEST_VERSION:
        raise AcceptanceError(
            f"unsupported fixture manifest version {payload.get('version')!r}; "
            f"expected {FIXTURE_MANIFEST_VERSION}"
        )
    raw_fixtures = payload.get("fixtures")
    if not isinstance(raw_fixtures, list) or not raw_fixtures:
        raise AcceptanceError(f"fixture manifest {manifest_path} must list fixtures")
    fixtures: list[Fixture] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_fixtures):
        label = f"fixture manifest {manifest_path} fixtures[{index}]"
        if not isinstance(raw, dict):
            raise AcceptanceError(f"{label} must be an object")
        fixture_id = raw.get("id")
        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise AcceptanceError(f"{label}.id must be a non-empty string")
        fixture_id = fixture_id.strip()
        if fixture_id in seen_ids:
            raise AcceptanceError(f"fixture manifest declares duplicate id {fixture_id!r}")
        seen_ids.add(fixture_id)
        relative = raw.get("file")
        if not isinstance(relative, str) or not relative.strip():
            raise AcceptanceError(f"{label}.file must be a non-empty relative path")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise AcceptanceError(f"{label}.file must stay inside the fixture directory")
        fixture_path = (fixtures_dir / relative_path).resolve()
        try:
            fixture_path.relative_to(fixtures_dir)
        except ValueError:
            raise AcceptanceError(
                f"{label}.file must stay inside the fixture directory"
            ) from None
        try:
            is_file = fixture_path.is_file()
            size = fixture_path.stat().st_size if is_file else 0
        except OSError as exc:
            raise AcceptanceError(f"cannot inspect fixture {fixture_path}: {exc}") from None
        if not is_file:
            raise AcceptanceError(f"fixture file is missing: {fixture_path}")
        if size <= 0:
            raise AcceptanceError(f"fixture file is empty: {fixture_path}")
        languages = _parse_languages(
            raw.get("languages"), label=f"{label}.languages"
        )
        if not languages:
            raise AcceptanceError(f"{label}.languages must not be empty")
        description = raw.get("description", "")
        if not isinstance(description, str):
            raise AcceptanceError(f"{label}.description must be a string")
        fixtures.append(
            Fixture(
                id=fixture_id,
                path=fixture_path,
                languages=languages,
                description=description,
            )
        )
    return fixtures


def select_models(
    models: Sequence[ModelTarget], requested: Sequence[str]
) -> list[ModelTarget]:
    """Apply an optional repeatable model filter, preserving manifest order."""

    if not models:
        raise AcceptanceError("no enabled models are available")
    if not requested:
        return list(models)
    by_reference: dict[str, ModelTarget] = {}
    for model in models:
        for reference in model.references:
            by_reference[reference] = model
    selected_ids: set[str] = set()
    for reference in requested:
        selected_model = by_reference.get(reference)
        if selected_model is None:
            available = ", ".join(model.id for model in models)
            raise AcceptanceError(
                f"model filter {reference!r} does not match any enabled model; "
                f"available models: {available}"
            )
        selected_ids.add(selected_model.id)
    selected = [model for model in models if model.id in selected_ids]
    if not selected:
        raise AcceptanceError("model filter selected no enabled models")
    return selected


def parse_fixture_override(spec: str) -> FixtureOverride:
    """Parse ``MODEL=PATH`` or ``MODEL=LANG:PATH`` and validate the audio file."""

    if "=" not in spec:
        raise AcceptanceError(
            f"invalid fixture override {spec!r}; use MODEL=PATH or MODEL=LANG:PATH"
        )
    reference, raw_value = spec.split("=", 1)
    reference = reference.strip()
    raw_value = raw_value.strip()
    if not reference or not raw_value:
        raise AcceptanceError(
            f"invalid fixture override {spec!r}; use MODEL=PATH or MODEL=LANG:PATH"
        )
    language: str | None = None
    path_value = raw_value
    if not raw_value.startswith(("/", "./", "../", "~")) and ":" in raw_value:
        prefix, remainder = raw_value.split(":", 1)
        if prefix and remainder:
            try:
                language = normalize_language(prefix)
            except ValueError:
                language = None
            else:
                path_value = remainder
    candidate = Path(path_value).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        resolved = candidate.resolve()
        is_file = resolved.is_file()
        size = resolved.stat().st_size if is_file else 0
    except OSError as exc:
        raise AcceptanceError(f"cannot inspect fixture override {candidate}: {exc}") from None
    if not is_file:
        raise AcceptanceError(f"fixture override file does not exist: {resolved}")
    if size <= 0:
        raise AcceptanceError(f"fixture override file is empty: {resolved}")
    return FixtureOverride(reference=reference, path=resolved, language=language)


def resolve_fixture_overrides(
    models: Sequence[ModelTarget], override_specs: Sequence[str]
) -> dict[str, Fixture]:
    """Resolve per-model fixture overrides against the selected models."""

    overrides: dict[str, Fixture] = {}
    available = ", ".join(model.id for model in models)
    for spec in override_specs:
        parsed = parse_fixture_override(spec)
        matches = [
            model for model in models if parsed.reference in model.references
        ]
        if not matches:
            raise AcceptanceError(
                f"fixture override {parsed.reference!r} does not match any selected "
                f"model; selected models: {available}"
            )
        if len(matches) > 1:
            raise AcceptanceError(
                f"fixture override {parsed.reference!r} is ambiguous across models: "
                + ", ".join(model.id for model in matches)
            )
        model = matches[0]
        if model.id in overrides:
            raise AcceptanceError(
                f"multiple fixture overrides provided for model {model.id!r}"
            )
        if (
            parsed.language is not None
            and model.languages
            and parsed.language not in model.languages
        ):
            declared = ", ".join(model.languages)
            raise AcceptanceError(
                f"fixture override for model {model.id!r} specifies language "
                f"{parsed.language!r}, not declared by the model ({declared})"
            )
        languages = (
            (parsed.language,)
            if parsed.language is not None
            else model.languages
        )
        overrides[model.id] = Fixture(
            id=f"override:{model.id}",
            path=parsed.path,
            languages=languages,
            description=f"per-model fixture override for {model.id}",
            is_override=True,
        )
    return overrides


def resolve_fixture_selections(
    models: Sequence[ModelTarget],
    fixtures: Sequence[Fixture],
    override_specs: Sequence[str] = (),
) -> list[SelectedFixture]:
    """Select one compatible fixture per model, applying per-model overrides."""

    if not models:
        raise AcceptanceError("no enabled models selected")
    if not fixtures:
        raise AcceptanceError("no speech fixtures are available")
    overrides = resolve_fixture_overrides(models, override_specs)
    selections: list[SelectedFixture] = []
    for model in models:
        override = overrides.get(model.id)
        if override is not None:
            language_hint: str | None
            if model.languages:
                language_hint = (
                    override.languages[0]
                    if override.languages
                    else model.languages[0]
                )
                allowed = (
                    frozenset(set(model.languages) & set(override.languages))
                    if override.languages
                    else frozenset(model.languages)
                )
            else:
                language_hint = (
                    override.languages[0] if override.languages else None
                )
                allowed = (
                    frozenset(override.languages)
                    if override.languages
                    else frozenset()
                )
            selections.append(
                SelectedFixture(
                    model=model,
                    fixture=override,
                    language_hint=language_hint,
                    allowed_languages=allowed,
                )
            )
            continue
        if not model.languages:
            raise AcceptanceError(
                f"model {model.id!r} declares no languages; pass --fixture "
                f"{model.id}=PATH (or {model.id}=LANG:PATH) to select a fixture"
            )
        chosen: Fixture | None = None
        matched: tuple[str, ...] = ()
        for fixture in fixtures:
            compatible = tuple(
                language
                for language in model.languages
                if language in fixture.languages
            )
            if compatible:
                chosen = fixture
                matched = compatible
                break
        if chosen is None:
            declared = ", ".join(model.languages)
            available = ", ".join(
                f"{fixture.id}({','.join(fixture.languages)})"
                for fixture in fixtures
            )
            raise AcceptanceError(
                f"model {model.id!r} declares languages [{declared}], but no bundled "
                f"fixture is compatible (available: {available}); pass --fixture "
                f"{model.id}=PATH or {model.id}=LANG:PATH"
            )
        selections.append(
            SelectedFixture(
                model=model,
                fixture=chosen,
                language_hint=matched[0],
                allowed_languages=frozenset(matched),
            )
        )
    return selections


__all__ = [
    "FIXTURE_MANIFEST_NAME",
    "FIXTURE_MANIFEST_VERSION",
    "FIXTURE_PROVENANCE_NAME",
    "AcceptanceError",
    "Fixture",
    "FixtureOverride",
    "ModelTarget",
    "SelectedFixture",
    "load_fixture_catalog",
    "load_model_manifest",
    "parse_fixture_override",
    "parse_models_payload",
    "resolve_fixture_overrides",
    "resolve_fixture_selections",
    "select_models",
]
