############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# configured_models.py: models that are named in a setting
#     instead of being reported by their server
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Models callers can ask for that have no row in ``models``.

Rows there come from what a server reports. Decision and extraction servers
report nothing, on purpose: it keeps chat requests away from them. Their models
are named in ``decisions.upstreams`` and ``extract.upstreams``. A speech server
can be set by its URL alone, and then nobody asks it for its models either.

Admin > Models lists these next to the others, so that they can be given a
requests-per-minute limit like any model, and so does /v1/models?type=all. Limits are kept and enforced by name
(core/rpm_limits.py), so nothing else is needed for that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

from backend.app.core.rpm_limits import real_model_name
from backend.app.core.telemetry.registry import normalize_server_url
from backend.app.db import crud
from backend.app.db.models import BackendEngine

# What a Kokoro server reports when it is registered. "kokoro" is also what a
# speech request without a model gets.
TTS_NAMES = ("kokoro", "tts-1", "tts-1-hd")


@dataclass(frozen=True)
class ConfiguredServer:
    """One server of such a model. ``backend`` is None when it is not
    registered, so its health is unknown. Never carries the server's key."""

    url: str
    backend: Optional[Any] = None


@dataclass(frozen=True)
class ConfiguredModel:
    name: str
    engine: str  # BackendEngine value: decision, extract, tts or stt
    servers: tuple[ConfiguredServer, ...]
    images: bool = False  # it reads images too


async def get_configured_models(
    db: Any, backends: Iterable[Any], reported: Iterable[str] = ()
) -> dict[str, ConfiguredModel]:
    """The configured models by name, without the ones a server reports."""
    from backend.app.services import decisions, extract

    backends = list(backends)
    seen = {name.casefold() for name in reported}
    models: dict[str, ConfiguredModel] = {}

    def add(name: str, engine: BackendEngine, servers: Iterable[ConfiguredServer], images: bool = False) -> None:
        servers = tuple(servers)
        if name and servers and name.casefold() not in seen:
            seen.add(name.casefold())
            models[name] = ConfiguredModel(name, engine.value, servers, images)

    # Only the servers are read, by parsers that skip bad entries: a mistake in
    # another of these settings must not take the models page down.
    for engine, key, parse in (
        (BackendEngine.DECISION, "decisions.upstreams", decisions._upstreams),
        (BackendEngine.EXTRACT, "extract.upstreams", extract._upstreams),
    ):
        registered = {normalize_server_url(b.url): b for b in backends if b.engine == engine}
        for name, upstream in parse(await crud.get_config_json(db, key, {})).items():
            add(name, engine, (
                ConfiguredServer(url, registered.get(normalize_server_url(url))) for url, _key in upstream.servers
            ), upstream.images)

    for engine, url_key in ((BackendEngine.TTS, "voice.tts_url"), (BackendEngine.STT, "voice.stt_url")):
        servers = [ConfiguredServer(b.url, b) for b in backends if b.engine == engine]
        url = await crud.get_config_json(db, url_key, None)
        if url and normalize_server_url(str(url)) not in {normalize_server_url(s.url) for s in servers}:
            servers.append(ConfiguredServer(str(url)))
        if engine == BackendEngine.TTS:
            names = TTS_NAMES
        else:
            # What "whisper-1" and a request without a model count as. It may
            # differ from the name a registered server reports.
            names = (str(await crud.get_config_json(db, "voice.stt_model", None) or "whisper-large-v3-turbo"),)
        # An alias counts as its model, so a limit on the alias would do nothing.
        names = [real_model_name(name) for name in names]
        if seen.intersection(name.casefold() for name in names):
            continue  # a registered server reports what it has
        for name in names:
            add(name, engine, servers)
    return models
