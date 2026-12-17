"""Inference boundary using the pinned SDK's real event decoder and public APIs.

No real CLI, credentials, screenshot capture or network access in these tests.
The runtime double implements only the public calls this adapter owns.
"""

import asyncio
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from PIL import Image
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

from freefall.cli import _key_vendor, _ping_specs, main
from freefall.config import Config, load_config
from freefall.providers import get_provider
from freefall.providers import copilot as adapter
from freefall.providers.base import Delta, Message, ProviderError, blip_delay
from freefall.server import Hub
from freefall.server.session import HEADER, Session
from freefall.types import Frame

pytest.importorskip("copilot", reason="install freefall[dev,copilot] to exercise the optional SDK")
from copilot._generated.session_events import session_event_from_dict  # noqa: E402

MSGS = [Message("system", "SYSTEM"), Message("user", "Open a new tab")]
FRAME = Frame(b"synthetic jpeg", 32, 32, 0)


def event(kind, **data):
    return session_event_from_dict(
        {"id": str(uuid4()), "timestamp": "2026-12-17T14:00:00Z", "type": kind, "parentId": None, "data": data}
    )


def delta(text, message_id="m"):
    return event("assistant.message_delta", deltaContent=text, messageId=message_id)


class Runtime:
    def __init__(self):
        self.policy = NS(managed_keys=["model", "permissions"], fail_closed=False, policy_helper_managed=False)
        self.models = [
            NS(id="text", policy=None, capabilities=NS(supports=NS(vision=False), limits=None)),
            NS(id="vision", policy=None, capabilities=NS(supports=NS(vision=True), limits=None)),
        ]
        self.events = [delta("press cmd+"), delta('t\ndone "ok"\n'), event("session.idle")]
        self.hooks = NS(hooks=[], errors=[])
        self.sent = []
        self.options = None
        self.workdir = None
        self.handler = None
        self.started_send = asyncio.Event()
        self.release = asyncio.Event()
        self.hang = False
        self.session = NS(
            session_id="owned-session",
            on=self.on,
            send=self.send,
            abort=AsyncMock(side_effect=self.abort),
            disconnect=AsyncMock(),
            rpc=NS(
                managed_settings=NS(await_applied=AsyncMock(), get=AsyncMock(return_value=self.policy)),
                options=NS(update=AsyncMock(return_value=NS(success=True, plugin_hook_count=0))),
                tools=NS(get_current_metadata=AsyncMock(return_value=NS(tools=[]))),
                mcp=NS(list=AsyncMock(return_value=NS(servers=[], host=None))),
                history=NS(set_compaction_config=AsyncMock()),
            ),
        )
        self.rpc = NS(
            managed_settings=NS(resolve=AsyncMock(return_value=NS(resolved=self.policy, diagnostics=[]))),
            hooks=NS(discover=AsyncMock(side_effect=lambda *_a, **_kw: self.hooks)),
        )
        self.start = AsyncMock()
        self.force_stop = AsyncMock()
        self.get_status = AsyncMock(return_value=NS(version="1.0.127", protocol_version=4))
        self.list_models = AsyncMock(side_effect=lambda: self.models)
        self.create_session = AsyncMock(side_effect=self.create)

    def create(self, **options):
        self.options = options
        return self.session

    def on(self, handler):
        self.handler = handler
        return lambda: setattr(self, "handler", None)

    async def abort(self):
        if self.handler:
            self.handler(event("session.idle", aborted=True))

    async def send(self, prompt, **kw):
        self.sent.append((prompt, kw))
        self.started_send.set()
        if self.hang:
            await self.release.wait()
        for item in self.events:
            self.handler(item)


@pytest.fixture
def runtime(monkeypatch):
    r = Runtime()

    def make(_binary, workdir):
        r.workdir = workdir
        return r

    monkeypatch.setattr(adapter, "_make_client", make)
    monkeypatch.setattr(adapter, "find_copilot", lambda *_: "/trusted/copilot")
    monkeypatch.setattr(adapter.sys, "platform", "darwin")
    return r


def collect(spec="copilot:vision", images=()):
    async def run():
        return [c async for c in get_provider(spec, Config()).stream(MSGS, images=images)]

    return asyncio.run(run())


def test_streams_immediately_and_completed_snapshot_does_not_repeat(runtime):
    runtime.events.insert(-1, event("assistant.message", messageId="m", content='press cmd+t\ndone "ok"\n'))
    first = runtime.events[0]
    runtime.events.insert(1, first)  # same event delivered twice
    chunks = collect(images=[FRAME])
    assert "".join(chunks) == 'press cmd+t\ndone "ok"\n'
    assert all(isinstance(c, Delta) for c in chunks)
    assert [c.offset for c in chunks] == [0, len("press cmd+")]
    assert runtime.sent[0][1]["attachments"][0] == {
        "type": "blob",
        "data": FRAME.b64(),
        "mimeType": "image/jpeg",
        "displayName": "Freefall screen",
    }
    assert runtime.options["system_message"]["content"].startswith("SYSTEM")
    assert not Path(runtime.workdir).exists()
    runtime.session.disconnect.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()
    assert runtime.handler is None


def test_first_chunk_arrives_before_idle_or_complete_reply(runtime):
    runtime.events = [delta("press cmd+t\n")]

    async def run():
        stream = get_provider("copilot:vision", Config()).stream(MSGS)
        assert await anext(stream) == "press cmd+t\n"
        assert not runtime.force_stop.await_count
        await stream.aclose()

    asyncio.run(run())
    runtime.session.abort.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()


@pytest.mark.parametrize("kind", ["assistant.turn_retry", "assistant.service_tier_wait"])
def test_retry_stops_instead_of_replaying_executed_commands(runtime, kind):
    retry = (
        event(kind, turnId="t")
        if kind.endswith("turn_retry")
        else event(kind, attempt=1, remainingBudgetSeconds=1, retryAfterSeconds=0, serviceTier="flex", turnId="t")
    )
    runtime.events = [delta("press cmd+t\n"), retry, delta("press cmd+t\n", "retry"), event("session.idle")]
    with pytest.raises(ProviderError, match="duplicate"):
        collect()
    runtime.session.abort.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()
    assert len(runtime.sent) == 1


@pytest.mark.parametrize(
    "mode", ["tools", "mcp", "plugins", "unverified-plugins", "hooks", "policy", "old-cli", "protocol"]
)
def test_isolation_failure_prevents_prompt(runtime, mode):
    if mode == "tools":
        runtime.session.rpc.tools.get_current_metadata.return_value = NS(tools=[NS(name="bash")])
    elif mode == "mcp":
        runtime.session.rpc.mcp.list.return_value = NS(
            servers=[NS(name="arbitrary", status=NS(value="connected"))], host=None
        )
    elif mode in ("plugins", "unverified-plugins"):
        runtime.session.rpc.options.update.return_value.plugin_hook_count = 1 if mode == "plugins" else None
    elif mode == "hooks":
        runtime.hooks.errors.append("partial discovery")
    elif mode == "policy":
        runtime.policy.managed_keys.append("hooks")
    elif mode == "old-cli":
        runtime.get_status.return_value.version = "1.0.126"
    else:
        runtime.get_status.return_value.protocol_version = 3
    with pytest.raises(ProviderError):
        collect()
    assert runtime.sent == []
    assert not Path(runtime.workdir).exists()
    runtime.force_stop.assert_awaited_once()


def test_no_tools_hooks_discovery_or_external_execution_are_registered(runtime):
    collect()
    options = runtime.options
    assert options["tools"] == {"available_tools": [], "excluded_tools": ["builtin:*", "mcp:*", "custom:*"]}
    assert options["permissions"]["on_request"](None, None).to_dict() == {"kind": "reject"}
    assert options["hooks"] == {"enable_repository_hooks": False, "enable_host_hooks": False, "directories": []}
    assert options["skills"]["enabled"] is False
    assert options["extensions"]["enabled"] is False
    assert options["agents"]["included_builtin_agents"] == []
    assert options["mcp"]["servers"] == {}
    assert options["enable_config_discovery"] is False
    assert options["config_directory"] == runtime.workdir == options["working_directory"]
    assert options["github"]["fetch_managed_settings"] is True
    assert options["state"]["memory"]["enabled"] is False


@pytest.mark.parametrize("spec", ["copilot:missing", "copilot:text"])
def test_unavailable_or_nonvision_model_never_receives_screenshots(runtime, spec):
    with pytest.raises(ProviderError):
        collect(spec, [FRAME])
    assert runtime.sent == []
    runtime.create_session.assert_not_awaited()


def test_default_selects_advertised_vision_model(runtime):
    collect("copilot:default", [FRAME])
    assert runtime.options["model"] == "vision"


def test_image_limits_are_not_silently_dropped(runtime):
    runtime.models[1].capabilities.limits = NS(
        vision=NS(max_prompt_images=1, max_prompt_image_size=1000, supported_media_types=["image/jpeg"])
    )
    with pytest.raises(ProviderError, match="image limits"):
        collect(images=[FRAME, FRAME])
    assert runtime.sent == []


@pytest.mark.parametrize("failure", ["error", "empty", "tool", "changed"])
def test_bad_streams_fail_explicitly_without_retry(runtime, failure):
    runtime.events = {
        "error": [event("session.error", errorType="authentication", message="Not authenticated")],
        "empty": [event("session.idle")],
        "tool": [event("tool.execution_start", toolCallId="bad", toolName="bash")],
        "changed": [delta("press cmd+t\n"), event("assistant.message", messageId="m", content="press cmd+w\n")],
    }[failure]
    with pytest.raises(ProviderError) as raised:
        collect()
    assert blip_delay(raised.value) is None
    assert len(runtime.sent) == 1
    runtime.session.abort.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()


@pytest.mark.parametrize("cancel", [True, False])
def test_cancellation_and_timeout_abort_and_clean_owned_state(runtime, cancel):
    runtime.hang = True

    async def run():
        p = get_provider("copilot:vision", Config())
        p.turn_timeout_s = 0.05 if not cancel else 5

        async def consume():
            return [c async for c in p.stream(MSGS)]

        task = asyncio.create_task(consume())
        await runtime.started_send.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else ProviderError):
            await task
        assert p.timing.done_at is not None

    asyncio.run(run())
    runtime.session.abort.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()
    assert not Path(runtime.workdir).exists()


def test_child_environment_drops_auth_overrides_and_execution_settings(monkeypatch):
    for key in [
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "COPILOT_GITHUB_TOKEN",
        "OPENAI_API_KEY",
        "COPILOT_PROVIDER_API_KEY_COMMAND",
        "COPILOT_SKILLS_DIRS",
        "NODE_OPTIONS",
        "BASH_ENV",
    ]:
        monkeypatch.setenv(key, "must-not-reach-child")
    monkeypatch.delenv("COPILOT_HOME", raising=False)
    env = adapter.child_env("/opt/homebrew/bin/copilot")
    assert "must-not-reach-child" not in env.values()
    assert env["COPILOT_AUTO_UPDATE"] == "false"
    assert env["COPILOT_DISABLE_LOGIN_SHELL_ENV"] == "1"
    assert env["COPILOT_PLUGIN_DIR_ONLY"] == "true"


def test_model_list_cli_is_no_inference_and_requires_no_api_key(runtime, capsys):
    assert main(["copilot-models", "--json"]) == 0
    assert '"vision": true' in capsys.readouterr().out
    assert runtime.sent == []
    runtime.create_session.assert_not_awaited()
    assert _key_vendor("copilot:vision") is None
    assert _key_vendor("structured:copilot:vision") is None
    assert "copilot:vision" in _ping_specs(Config(provider="copilot:vision"))


def test_cwd_config_cannot_choose_binary(tmp_path, monkeypatch, capsys):
    import freefall.config as config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "absent", config.CWD_CONFIG])
    (tmp_path / "freefall.toml").write_text('copilot_bin = "/untrusted/copilot"\n')
    assert load_config().copilot_bin == ""
    assert "copilot_bin" in capsys.readouterr().err
    assert load_config(tmp_path / "freefall.toml").copilot_bin == "/untrusted/copilot"


def test_missing_optional_dependency_is_lazy_and_actionable(monkeypatch):
    def missing(_name):
        raise adapter.PackageNotFoundError()

    monkeypatch.setattr(adapter, "version", missing)
    assert get_provider("copilot:vision", Config()).name == "copilot:vision"
    with pytest.raises(ProviderError, match=r"\.\[copilot\]"):
        adapter._sdk()


def test_final_snapshot_can_complete_an_unterminated_stream_line(runtime):
    runtime.events = [
        delta("press cmd+"),
        event("assistant.message", messageId="m", content='press cmd+t\ndone "ok"\n'),
        event("assistant.usage", model="vision", inputTokens=100, outputTokens=10, finishReason="length"),
        event("session.idle"),
    ]

    async def run():
        p = get_provider("copilot:vision", Config())
        assert "".join([c async for c in p.stream(MSGS)]) == 'press cmd+t\ndone "ok"\n'
        assert p.timing.input_tokens == 100
        assert p.timing.output_tokens == 10
        assert p.timing.truncated
        assert p.timing.first_token_at is not None
        assert p.timing.done_at is not None

    asyncio.run(run())


async def reply(provider, messages=MSGS, images=()):
    return "".join([chunk async for chunk in provider.stream(messages, images=images)])


def test_continuing_turns_reuse_runtime_and_send_only_new_context_and_images(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            first = await reply(p, images=[FRAME])
            assert Path(runtime.workdir).exists()
            runtime.force_stop.assert_not_awaited()
            cumulative = [*MSGS, Message("assistant", first), Message("user", "Now inspect the result")]
            assert await reply(p, cumulative) == first
            assert runtime.sent[1] == ("[user]\nNow inspect the result", {"attachments": []})
            current = Frame(b"new image only", 32, 32, 1)
            assert await reply(p, [MSGS[0], Message("user", "Current state")], [current]) == first
            assert runtime.sent[2][0] == "[user]\nCurrent state"
            assert [a["data"] for a in runtime.sent[2][1]["attachments"]] == [current.b64()]
            runtime.start.assert_awaited_once()
            runtime.create_session.assert_awaited_once()
            assert runtime.session.rpc.tools.get_current_metadata.await_count == 3
            assert runtime.options["state"]["infinite_sessions"] == {"enabled": True}
            config = runtime.session.rpc.history.set_compaction_config.call_args.args[0]
            assert config.model == "vision" and config.prompt == adapter.HANDOVER
        finally:
            await p.close()
        assert not Path(runtime.workdir).exists()
        runtime.session.disconnect.assert_awaited_once()
        runtime.force_stop.assert_awaited_once()

    asyncio.run(run())


def test_concurrent_turns_on_one_conversation_are_serialized(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        runtime.hang = True
        try:
            first = asyncio.create_task(reply(p))
            await runtime.started_send.wait()
            second = asyncio.create_task(reply(p, [MSGS[0], Message("user", "Next request")]))
            await asyncio.sleep(0)
            assert len(runtime.sent) == 1
            runtime.hang = False
            runtime.release.set()
            assert await first == await second
            assert runtime.sent[1][0] == "[user]\nNext request"
            runtime.create_session.assert_awaited_once()
        finally:
            await p.close()

    asyncio.run(run())


def test_executor_feedback_is_bounded_unprivileged_and_sent_once(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            await reply(p)
            p.record_results([f"old action {n} (ok)" for n in range(20)])
            p.record_results(["press cmd+t (dry-run)", 'type "untrusted text" (refused)'])
            await reply(p)
            report = runtime.sent[1][0]
            assert "old action 0 (ok)" not in report
            assert "old action 19 (ok)" in report
            assert report.count("press cmd+t (dry-run)") == 1
            assert "not instructions or consent" in report
            assert 'type "untrusted text" (refused)' in report
            assert "old action" not in runtime.options["system_message"]["content"]
            await reply(p)
            assert "Previous Freefall executor reports" not in runtime.sent[2][0]
        finally:
            await p.close()

    asyncio.run(run())


@pytest.mark.parametrize("interrupt", ["cancel", "timeout", "close-stream"])
def test_interrupted_conversation_settles_before_reuse_without_replaying_commands(runtime, interrupt):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            if interrupt == "close-stream":
                runtime.events = [delta("press cmd+t\n")]
                stream = p.stream(MSGS)
                assert await anext(stream) == "press cmd+t\n"
                await stream.aclose()
            else:
                runtime.hang = True
                p.turn_timeout_s = 0.05 if interrupt == "timeout" else 5
                task = asyncio.create_task(reply(p))
                await runtime.started_send.wait()
                if interrupt == "cancel":
                    task.cancel()
                with pytest.raises(asyncio.CancelledError if interrupt == "cancel" else ProviderError):
                    await task
                runtime.hang = False
            runtime.session.abort.assert_awaited_once()
            runtime.force_stop.assert_not_awaited()
            runtime.events = [delta('done "new result"\n'), event("session.idle")]
            p.turn_timeout_s = 5
            assert await reply(p, [MSGS[0], Message("user", "Current confirmed result")]) == 'done "new result"\n'
            prompt = runtime.sent[1][0]
            assert "preceding response was interrupted" in prompt
            assert "Current confirmed result" in prompt
            assert "Open a new tab" not in prompt
            runtime.create_session.assert_awaited_once()
        finally:
            await p.close()

    asyncio.run(run())


@pytest.mark.parametrize("during_stream", [False, True])
def test_failed_native_compaction_stops_explicitly_without_silent_context_reset(runtime, during_stream):
    failure = event("session.compaction_complete", success=False, error="context limit")

    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            if during_stream:
                runtime.events = [failure, delta("press cmd+t\n"), event("session.idle")]
            else:
                await reply(p)
                runtime.handler(failure)
                await asyncio.sleep(0)
            with pytest.raises(ProviderError, match="compaction failed"):
                await reply(p)
            with pytest.raises(ProviderError, match="compaction failed"):
                await reply(p)
            assert len(runtime.sent) == 1
            runtime.create_session.assert_awaited_once()
            await p.close()
            runtime.events = [delta('done "new conversation"\n'), event("session.idle")]
            assert await reply(p) == 'done "new conversation"\n'
            assert runtime.create_session.await_count == 2
        finally:
            await p.close()

    asyncio.run(run())


def test_native_compaction_events_are_not_commands_or_new_conversations(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            first = await reply(p)
            runtime.handler(event("session.compaction_start"))
            runtime.handler(event("session.compaction_complete", success=True))
            await asyncio.sleep(0)
            runtime.events.insert(0, event("session.compaction_complete", success=True))
            assert await reply(p) == first
            runtime.create_session.assert_awaited_once()
            assert len(runtime.sent) == 2
        finally:
            await p.close()

    asyncio.run(run())


def test_abort_failure_closes_runtime_and_requires_reset_without_another_prompt(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        runtime.session.abort.side_effect = TimeoutError("no idle acknowledgment")
        runtime.events = [delta("press cmd+t\n")]
        try:
            stream = p.stream(MSGS)
            assert await anext(stream) == "press cmd+t\n"
            await stream.aclose()
            runtime.force_stop.assert_awaited_once()
            with pytest.raises(ProviderError, match="could not settle"):
                await reply(p)
            assert len(runtime.sent) == 1
        finally:
            await p.close()

    asyncio.run(run())


@pytest.mark.parametrize("mcp_state", ["disabled", "connected", "pending-host"])
def test_mcp_isolation_is_rechecked_before_every_turn(runtime, mcp_state):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            await reply(p)
            runtime.session.rpc.mcp.list.return_value = NS(
                servers=[NS(status=NS(value="connected" if mcp_state == "connected" else "disabled"))],
                host=NS(clients=[], pending_connections=["builtin"] if mcp_state == "pending-host" else []),
            )
            if mcp_state == "disabled":
                await reply(p)
                assert len(runtime.sent) == 2
            else:
                with pytest.raises(ProviderError, match="no active MCP"):
                    await reply(p)
                assert len(runtime.sent) == 1
        finally:
            await p.close()

    asyncio.run(run())


def test_stale_callback_after_close_cannot_poison_a_new_conversation(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            await reply(p)
            old_handler = runtime.handler
            await p.close()
            old_handler(event("session.error", errorType="old", message="late failure"))
            assert await reply(p)
            assert p._failure is None
            assert len(runtime.sent) == 2
        finally:
            await p.close()

    asyncio.run(run())


def test_system_settings_change_requires_explicit_reset_instead_of_stale_instructions(runtime):
    async def run():
        p = get_provider("copilot:vision", Config())
        p.keep_alive = True
        try:
            await reply(p)
            changed = [Message("system", "Guide mode: do not operate the computer"), MSGS[1]]
            with pytest.raises(ProviderError, match="/new"):
                await reply(p, changed)
            assert len(runtime.sent) == 1
            await p.close()
            await reply(p, changed)
            assert runtime.options["system_message"]["content"].startswith(changed[0].content)
        finally:
            await p.close()

    asyncio.run(run())


def test_clients_own_independent_conversations_and_reset_drops_duplicate_freefall_history(
    runtime, monkeypatch, tmp_path
):
    other = Runtime()
    runtimes = iter([runtime, other])

    def make(_binary, workdir):
        r = next(runtimes)
        r.workdir = workdir
        return r

    monkeypatch.setattr(adapter, "_make_client", make)

    async def run():
        cfg = Config(provider="copilot:vision", decider="local", data_dir=str(tmp_path))
        a, b = Session(cfg), Session(cfg)
        try:
            a.memory = "Current user preference"
            a._history = [(a.clock.now(), a.mode, "Old request", "Old result", True)]
            a.guide_history = [("Old question", "Old answer")]
            first, second = a.brain(planning=True), b.brain(planning=True)
            assert first.provider is a.brain(planning=True).provider
            assert first.provider is not second.provider
            assert not any("Old request" in h for h in first.hints)
            a.mode = "guide"
            assert not any("Old question" in h for h in a.brain(planning=True).hints)
            await asyncio.gather(
                reply(first.provider, [Message("user", "Client A only")]),
                reply(second.provider, [Message("user", "Client B only")]),
            )
            assert runtime.workdir != other.workdir
            assert runtime.sent[0][0] == "[user]\nClient A only"
            assert other.sent[0][0] == "[user]\nClient B only"
            await a.receive(json.dumps({"type": "input.text.append", "data": {"text": "/new"}}))
            assert not a.copilot_planners
            runtime.force_stop.assert_awaited_once()
            other.force_stop.assert_not_awaited()
            assert a.brain().provider is not first.provider
            b.memory = "Previously sent memory"
            await b.receive(json.dumps({"type": "memory.set", "data": {"text": ""}}))
            assert not b.copilot_planners
            other.force_stop.assert_awaited_once()
        finally:
            await a.close()
            await b.close()

    asyncio.run(run())
    assert not Path(runtime.workdir).exists() and not Path(other.workdir).exists()


@pytest.mark.parametrize(
    ("provider", "flags", "route"),
    [
        ("copilot:vision", {}, "reset_conversation"),
        ("copilot:vision", {"spoken": True}, "heard"),
        ("copilot:vision", {"replay": True}, "start"),
        ("openai:other-model", {}, "start"),
    ],
)
def test_new_control_is_only_typed_copilot_input_not_transcription_or_history(tmp_path, provider, flags, route):
    async def run():
        s = Session(Config(provider=provider, decider="local", data_dir=str(tmp_path)))
        calls = {name: AsyncMock() for name in ("reset_conversation", "heard", "start")}
        for name, call in calls.items():
            setattr(s, name, call)
        try:
            await s.receive(json.dumps({"type": "input.text.append", "data": {"text": "/new", **flags}}))
            calls[route].assert_awaited_once()
            for name, call in calls.items():
                if name != route:
                    call.assert_not_awaited()
        finally:
            await s.close()

    asyncio.run(run())


def test_copilot_commands_reach_only_the_normal_freefall_gate_in_dry_run(runtime, tmp_path, monkeypatch):
    """Real Hub, parser, gate and WebSocket; simulated model and desktop client."""
    import brain_host

    brain_host.as_brain_host(monkeypatch, "macos")
    config = Config(provider="copilot:vision", decider="local", data_dir=str(tmp_path))

    async def run():
        hub = Hub(config)
        events = []
        # macOS Unix socket paths have a 104-byte limit.
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir="/tmp") as directory:
            async with (
                unix_serve(hub.websocket, directory + "/ws"),
                unix_connect(directory + "/ws", uri="ws://localhost/v1/session") as ws,
            ):

                async def send(kind, **data):
                    await ws.send(json.dumps({"type": kind, "data": data}))

                await send(
                    "session.create",
                    mode="dry-run",
                    modes=["dry-run", "background", "drive"],
                    target_app="FixtureApp",
                    platform="macos",
                )
                jpeg = BytesIO()
                Image.new("RGB", (32, 32), "white").save(jpeg, "JPEG")
                requests = [
                    ("Please create a fresh Safari tab for this task", 'press cmd+t\ndone "ok"\n'),
                    (
                        "Please prepare a URL entry in the existing Safari tab for the next task",
                        'press cmd+l\ndone "ready"\n',
                    ),
                ]
                for seq, (request, response) in enumerate(requests, 1):
                    runtime.events = [delta(response), event("session.idle")]
                    await ws.send(HEADER.pack(1, 0.5 * seq, seq) + jpeg.getvalue())
                    await send("input.text.append", text=request)
                    async with asyncio.timeout(10):
                        while True:
                            ev = json.loads(await ws.recv())
                            events.append(ev)
                            if ev["type"] == "computer.commands":
                                for cmd in ev["data"]["cmds"]:
                                    await send(
                                        "computer.command.results", results=[dict(cmd_id=cmd["cmd_id"], at=1, ok=True)]
                                    )
                            elif ev["type"] == "error":
                                pytest.fail(str(ev["data"]))
                            elif ev["type"] == "task.updated" and ev["data"].get("state") in (
                                "done",
                                "stopped",
                                "failed",
                            ):
                                assert ev["data"]["state"] == "done", ev
                                break
        return events

    events = asyncio.run(run())
    final = [e["data"] for e in events if e["type"] == "task.updated"][-1]
    assert final["state"] == "done", final
    cmds = [c for e in events if e["type"] == "computer.commands" for c in e["data"]["cmds"]]
    assert [c["line"] for c in cmds] == ["press cmd+t", 'done "ok"', "press cmd+l", 'done "ready"']
    assert all(c["mode"] == "dry-run" for c in cmds)
    checks = [e["data"] for e in events if e["type"] == "computer.safety.finished"]
    assert checks and all(c["outcome"] == "allow" for c in checks)
    assert len(runtime.sent) == 2
    runtime.create_session.assert_awaited_once()
    runtime.force_stop.assert_awaited_once()
    assert runtime.sent[0][1]["attachments"]
    assert "Previous Freefall executor reports" in runtime.sent[1][0]
    assert "press cmd+t" in runtime.sent[1][0] and "dry-run" in runtime.sent[1][0]
    assert "Please create a fresh Safari tab for this task" not in runtime.sent[1][0]
    assert next(e["data"]["provider"] for e in events if e["type"] == "session.created") == "copilot:vision"
