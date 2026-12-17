"""Inference through the installed, signed-in GitHub Copilot CLI (SDK protocol 4).

The optional official SDK owns framing, authentication and process shutdown. It
is used instead of HTTP because subscription credentials must stay inside the
CLI. No credential files, tokens, terminal-output parsers or private endpoints.

Each call owns a fresh process/session. Only plain assistant text reaches the
normal Freefall parser and gate. Tools, discovery, hooks, MCP, plugins, skills,
extensions and memory are disabled before any prompt is sent. Managed model/
permission rules remain enforced; other managed features fail closed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, AsyncIterator, Sequence

from . import chatgpt
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec

SDK_VERSION = "2.0.15"
INSTALL_HINT = (
    "Install the optional integration in Freefall's Python environment: "
    "python -m pip install -e '.[copilot]'. Install/sign in to the official Copilot CLI separately "
    "(copilot login); set copilot_bin / FREEFALL_COPILOT_BIN to its absolute path if needed."
)
SIGN_IN_HINT = "Sign in with `copilot login` in Terminal using the same macOS account, then retry."
log = logging.getLogger(__name__)


def find_copilot(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Reuse the Codex adapter's executable trust checks, never its credentials."""
    env = os.environ if env is None else env
    explicit = (getattr(config, "copilot_bin", "") or env.get("FREEFALL_COPILOT_BIN") or "").strip()
    if explicit:
        return chatgpt.trusted_executable(os.path.expanduser(explicit))
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if chatgpt._safe_owner(Path(folder)):
            found = chatgpt.trusted_executable(Path(folder) / "copilot")
            if found:
                return found
    return None


def child_env(binary: str) -> dict[str, str]:
    env = chatgpt.child_env(binary)
    env.pop("CODEX_HOME", None)
    # Preserve the CLI's own identity store location, not any auth override.
    if os.environ.get("COPILOT_HOME"):
        home = Path(os.environ["COPILOT_HOME"]).expanduser()
        if not home.is_absolute() or not chatgpt._safe_owner(home):
            raise ProviderError("COPILOT_HOME must be an absolute, trusted directory.")
        env["COPILOT_HOME"] = str(home)
    env.update(
        COPILOT_AUTO_UPDATE="false",
        COPILOT_SKIP_CLI_DOWNLOAD="1",
        COPILOT_DISABLE_LOGIN_SHELL_ENV="1",
        COPILOT_PLUGIN_DIR_ONLY="true",
        COPILOT_TELEMETRY_DISABLED="true",
        USE_TGREP="false",
    )
    return env


def _sdk():
    try:
        if version("microsoft-copilot-sdk") != SDK_VERSION:
            raise ProviderError(f"Freefall requires microsoft-copilot-sdk=={SDK_VERSION}. {INSTALL_HINT}")
        import copilot

        return copilot
    except (ImportError, PackageNotFoundError) as exc:
        raise ProviderError(INSTALL_HINT) from exc


def _make_client(binary: str, workdir: str):
    sdk = _sdk()
    # SDK empty mode disables the OS keychain. Use its explicit isolation
    # options instead so the CLI can authenticate itself normally.
    return sdk.CopilotClient(
        mode="coding-agent",
        runtime=sdk.RuntimeConnection.for_spawned_stdio(
            path=binary,
            args=["--disable-builtin-mcps"],
            env=child_env(binary),
            working_directory=workdir,
        ),
        github={"use_logged_in_user": True},
        observability={"log_level": "none"},
    )


async def _verify_host(client, workdir: str) -> None:
    from copilot.rpc import HooksDiscoverRequest, ManagedSettingsResolveRequest

    policy = await client.rpc.managed_settings.resolve(
        ManagedSettingsResolveRequest(working_directory=workdir), timeout=20
    )
    resolved = policy.resolved
    if (
        policy.diagnostics
        or resolved.fail_closed
        or set(resolved.managed_keys) - {"model", "permissions"}
        or resolved.policy_helper_managed
    ):
        raise ProviderError(
            "Copilot has managed settings or unresolved policy. Freefall cannot guarantee inference-only "
            "isolation for this account/device; use another provider. No policy was changed."
        )
    hooks = await client.rpc.hooks.discover(
        HooksDiscoverRequest(exclude_host_hooks=True, project_paths=[], hook_directories=[]), timeout=20
    )
    if hooks.errors or hooks.hooks:
        raise ProviderError("Copilot hook isolation could not be verified; no prompt was sent.")


@asynccontextmanager
async def _runtime(binary: str | None):
    if sys.platform != "darwin":
        raise ProviderError("The Copilot subscription integration currently supports macOS only.")
    if not binary:
        raise ProviderError(INSTALL_HINT)
    with TemporaryDirectory(prefix="freefall-copilot-") as workdir:
        client = _make_client(binary, workdir)
        try:
            async with asyncio.timeout(45):
                await client.start()
                status = await client.get_status()
                match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", status.version)
                if status.protocol_version != 4 or not match or tuple(map(int, match.groups())) < (1, 0, 127):
                    raise ProviderError(
                        "Copilot requires CLI 1.0.127 or newer with SDK protocol 4; update it yourself."
                    )
                await _verify_host(client, workdir)
            yield client, workdir
        finally:
            # force_stop is bounded and closes registered sessions/callbacks too.
            # Never run session-end hooks as part of a graceful agent shutdown.
            await client.force_stop()


def _allowed(model) -> bool:
    return model.policy is None or model.policy.state.value == "enabled"


async def list_models(config: Any) -> list[dict[str, Any]]:
    """Account catalog only: no prompt, screenshot or inference request."""
    try:
        async with _runtime(find_copilot(config)) as (client, _):
            return [
                {"id": m.id, "vision": bool(m.capabilities.supports and m.capabilities.supports.vision)}
                for m in await client.list_models()
                if _allowed(m)
            ]
    except ProviderError:
        raise
    except Exception as exc:
        raise ProviderError(f"Copilot model discovery failed: {exc}. {SIGN_IN_HINT}") from exc


def session_options(model: str, instructions: str, workdir: str) -> dict[str, Any]:
    from copilot.rpc import PermissionDecisionReject

    return {
        "model": model,
        "client_name": "Freefall",
        "working_directory": workdir,
        "config_directory": workdir,
        "enable_config_discovery": False,
        "system_message": {"mode": "replace", "content": instructions},
        "permissions": {"on_request": lambda *_: PermissionDecisionReject()},
        "tools": {"available_tools": [], "excluded_tools": ["builtin:*", "mcp:*", "custom:*"]},
        "events": {"streaming": True},
        "hooks": {"enable_repository_hooks": False, "enable_host_hooks": False, "directories": []},
        "instructions": {"skip_custom_instructions": True, "on_demand_discovery": False, "directories": []},
        "git": {"enable_host_git_operations": False, "coauthor_enabled": False},
        "skills": {"enabled": False, "included_builtin_skills": [], "directories": []},
        "agents": {"definitions": [], "included_builtin_agents": [], "local_discovery_only": True, "directories": []},
        "plugins": {"directories": []},
        "extensions": {"enabled": False},
        "extension_sources": {"user": False, "project": False, "plugins": False, "session": False},
        "mcp": {"servers": {}, "enable_apps": False, "oauth_token_storage": "in-memory"},
        "state": {
            "memory": {"enabled": False},
            "infinite_sessions": {"enabled": False},
            "enable_cross_session_store": False,
            "skip_embedding_retrieval": True,
            "embedding_cache_storage": "in-memory",
        },
        "execution": {"max_tool_turns": 1},
        "github": {"telemetry_enabled": False, "fetch_managed_settings": True},
        "experiments": {"enable_experimental_mode": False},
    }


async def _verify_session(session) -> None:
    from copilot.rpc import SessionUpdateOptionsParams, SessionUpdatePluginOptions

    await session.rpc.managed_settings.await_applied(timeout=20)
    policy = await session.rpc.managed_settings.get(timeout=20)
    if policy.fail_closed or set(policy.managed_keys) - {"model", "permissions"}:
        raise ProviderError("Copilot policy requires capabilities incompatible with inference-only isolation.")
    result = await session.rpc.options.update(
        SessionUpdateOptionsParams(plugins=SessionUpdatePluginOptions(installed=[])), timeout=20
    )
    tools = await session.rpc.tools.get_current_metadata(timeout=20)
    servers = await session.rpc.mcp.list(timeout=20)
    if not result.success or result.plugin_hook_count != 0 or tools.tools != [] or servers.servers != []:
        raise ProviderError("Copilot did not confirm an empty tool/MCP/plugin catalog; no prompt was sent.")


class CopilotProvider:
    supports_images = True  # validated against the account catalog before sending
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, model: str, config: Any):
        self.model = model
        self.name = f"copilot:{model}"
        self.binary = find_copilot(config)
        self.turn_timeout_s = 90.0
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        if tools:
            raise ProviderError("Copilot inference does not accept tools; actions must pass through Freefall.")
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        prompt = "\n\n".join(f"[{m.role}]\n{m.content}" for m in messages if m.role != "system")
        # The CLI owns its output budget; max_tokens is not a supported SDK option.
        system += f"\n\nKeep this reply within approximately {max_tokens} tokens. Output plain text, not tool calls."
        session = None
        finished = False
        try:
            async with asyncio.timeout(self.turn_timeout_s), _runtime(self.binary) as (client, workdir):
                catalog = await client.list_models()
                selected = next(
                    (
                        m
                        for m in catalog
                        if _allowed(m)
                        and (
                            m.id == self.model
                            or self.model == "default"
                            and m.capabilities.supports
                            and m.capabilities.supports.vision
                        )
                    ),
                    None,
                )
                if selected is None:
                    raise ProviderError(f"Copilot model {self.model!r} is unavailable. Run `freefall copilot-models`.")
                if images and not (selected.capabilities.supports and selected.capabilities.supports.vision):
                    raise ProviderError(
                        "This Copilot model cannot see screenshots. Pick a vision model from copilot-models."
                    )
                limits = selected.capabilities.limits
                vision = limits.vision if limits else None
                if (
                    images
                    and vision
                    and (
                        len(images) > vision.max_prompt_images
                        or any(
                            f.mime not in vision.supported_media_types or len(f.jpeg) > vision.max_prompt_image_size
                            for f in images
                        )
                    )
                ):
                    raise ProviderError(
                        "Screenshots exceed this Copilot model's advertised image limits; no prompt was sent."
                    )
                session = await client.create_session(**session_options(selected.id, system, workdir))
                try:
                    await _verify_session(session)
                    queue: asyncio.Queue = asyncio.Queue(maxsize=4096)
                    loop = asyncio.get_running_loop()
                    overflow = False

                    def enqueue(event):
                        nonlocal overflow
                        if queue.full():
                            overflow = True
                        else:
                            queue.put_nowait(event)

                    unsubscribe = session.on(lambda event: loop.call_soon_threadsafe(enqueue, event))
                    try:
                        await session.send(
                            prompt,
                            attachments=[
                                {"type": "blob", "data": f.b64(), "mimeType": f.mime, "displayName": "Freefall screen"}
                                for f in images
                            ],
                        )
                        self.timing.mark_headers()
                        seen = set()
                        text = ""
                        message_id = None
                        while True:
                            event = await queue.get()
                            if overflow:
                                raise ProviderError("Copilot event queue overflowed; the step was stopped.")
                            if event.id in seen:
                                continue
                            seen.add(event.id)
                            kind, data = event.type.value, event.data
                            if (
                                event.agent_id
                                or kind == "assistant.tool_call_delta"
                                or kind.startswith(("tool.", "subagent.", "hook."))
                            ):
                                raise ProviderError("Copilot attempted a non-inference action; the step was stopped.")
                            if kind in ("assistant.turn_retry", "assistant.service_tier_wait"):
                                # Never replay a possibly already executed command after a retry.
                                raise ProviderError(
                                    "Copilot restarted its reply; the step was stopped to avoid duplicate actions."
                                )
                            if kind == "session.error":
                                raise ProviderError(f"Copilot: {data.message}")
                            if kind in ("assistant.message_delta", "assistant.message"):
                                if message_id is not None and message_id != data.message_id:
                                    raise ProviderError(
                                        "Copilot returned another reply; stopped to avoid duplicate actions."
                                    )
                                message_id = data.message_id
                                if kind == "assistant.message_delta":
                                    chunk = data.delta_content
                                else:
                                    if data.tool_requests:
                                        raise ProviderError("Copilot returned tool requests in inference-only mode.")
                                    if not data.content.startswith(text):
                                        raise ProviderError("Copilot changed its streamed reply; the step was stopped.")
                                    chunk = data.content[len(text) :]
                                if chunk:
                                    self.timing.mark_token()
                                    yield Delta(chunk, len(text))
                                    text += chunk
                            elif kind == "assistant.usage":
                                self.timing.input_tokens = data.input_tokens
                                self.timing.output_tokens = data.output_tokens
                                self.timing.truncated = data.finish_reason in ("length", "max_tokens")
                            elif kind == "session.idle":
                                if data.aborted:
                                    raise ProviderError("Copilot aborted the request.")
                                if not text.strip():
                                    raise ProviderError("Copilot returned no text.")
                                finished = True
                                break
                    finally:
                        unsubscribe()
                finally:
                    try:
                        async with asyncio.timeout(10):
                            if not finished:
                                await session.abort()
                            # config_directory routes this session's files into
                            # our temporary directory. delete_session targets the
                            # CLI's default store instead, so detach, stop, remove.
                            await session.disconnect()
                    except Exception as exc:
                        log.warning("Copilot session cleanup failed; stopping its owned runtime.", exc_info=False)
                        if finished:
                            raise ProviderError(
                                "Copilot could not detach its temporary session; its runtime was stopped."
                            ) from exc
        except TimeoutError as exc:
            raise ProviderError("Copilot timed out; its inference process was stopped.") from exc
        except ProviderError:
            raise
        except Exception as exc:
            # No retryable status: an agent retry must never replay desktop actions.
            raise ProviderError(f"Copilot inference failed: {exc}. {SIGN_IN_HINT}") from exc
        finally:
            self.timing.mark_done()


def create(model: str, config: Any) -> CopilotProvider:
    return CopilotProvider(model, config)
