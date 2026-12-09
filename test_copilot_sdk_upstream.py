import asyncio
import base64
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from copilot.session_events import (
    AssistantIntentData,
    AssistantMessageData,
    AssistantMessageDeltaData,
    AssistantReasoningData,
    AssistantReasoningDeltaData,
    AssistantUsageData,
    ExternalToolRequestedData,
    SessionIdleData,
    SubagentCompletedData,
    SubagentFailedData,
    SubagentStartedData,
)

import copilot_sdk_upstream as sdk
import format_translation


class _FakeSession:
    def __init__(self):
        self.handlers = []
        self.session_id = "session-1"
        self.disconnected = False
        self.aborted = False

    def on(self, handler):
        self.handlers.append(handler)

        def unsubscribe():
            self.handlers.remove(handler)

        return unsubscribe

    def emit(self, event_type, data, *, agent_id=None):
        event = SimpleNamespace(
            type=SimpleNamespace(value=event_type),
            data=data,
            agent_id=agent_id,
        )
        for handler in list(self.handlers):
            handler(event)

    async def disconnect(self):
        self.disconnected = True

    async def abort(self):
        self.aborted = True


class _ConnectedRequest:
    async def is_disconnected(self):
        return False


class CopilotSdkRuntimeTlsTests(unittest.TestCase):
    def test_runtime_ca_bundle_preserves_explicit_configuration(self):
        with patch.dict(os.environ, {"SSL_CERT_FILE": "/custom/ca.pem"}, clear=True):
            self.assertEqual(sdk._configure_runtime_ca_bundle(), "/custom/ca.pem")
            self.assertEqual(os.environ["SSL_CERT_FILE"], "/custom/ca.pem")

    def test_runtime_ca_bundle_prefers_host_default_bundle(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(sdk.sys, "platform", "linux"), \
             patch.object(
                 sdk.ssl,
                 "get_default_verify_paths",
                 return_value=SimpleNamespace(cafile="/system/ca.pem"),
             ), \
             patch.object(sdk.os.path, "isfile", return_value=True):
            self.assertEqual(sdk._configure_runtime_ca_bundle(), "/system/ca.pem")
            for variable in sdk._RUNTIME_CA_ENV_VARS:
                self.assertEqual(os.environ[variable], "/system/ca.pem")

    def test_runtime_ca_bundle_falls_back_to_certifi(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(sdk.sys, "platform", "linux"), \
             patch.object(
                 sdk.ssl,
                 "get_default_verify_paths",
                 return_value=SimpleNamespace(cafile=None),
             ), \
             patch.object(sdk.certifi, "where", return_value="/certifi/ca.pem"):
            self.assertEqual(sdk._configure_runtime_ca_bundle(), "/certifi/ca.pem")
            for variable in sdk._RUNTIME_CA_ENV_VARS:
                self.assertEqual(os.environ[variable], "/certifi/ca.pem")

    def test_runtime_ca_bundle_exports_macos_keychains(self):
        with tempfile.TemporaryDirectory() as state_dir, \
             tempfile.NamedTemporaryFile("w", encoding="ascii") as certifi_bundle, \
             patch.dict(os.environ, {}, clear=True), \
             patch.object(sdk, "_SDK_STATE_DIR", state_dir), \
             patch.object(sdk.sys, "platform", "darwin"), \
             patch.object(sdk.certifi, "where", return_value=certifi_bundle.name), \
             patch.object(
                 sdk.subprocess,
                 "run",
                 return_value=SimpleNamespace(
                     returncode=0,
                     stdout="-----BEGIN CERTIFICATE-----\nkeychain\n-----END CERTIFICATE-----",
                 ),
             ):
            certifi_bundle.write(
                "-----BEGIN CERTIFICATE-----\ncertifi\n-----END CERTIFICATE-----\n"
            )
            certifi_bundle.flush()
            bundle_path = sdk._configure_runtime_ca_bundle()

            with open(bundle_path, encoding="ascii") as handle:
                bundle = handle.read()
            self.assertIn("keychain", bundle)
            self.assertIn("certifi", bundle)
            for variable in sdk._RUNTIME_CA_ENV_VARS:
                self.assertEqual(os.environ[variable], bundle_path)


class CopilotSdkTranslationTests(unittest.TestCase):
    def test_sdk_is_default_and_rest_is_explicit_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(sdk.responses_upstream(), "sdk")
        with patch.dict(os.environ, {sdk.RESPONSES_UPSTREAM_ENV: "rest"}):
            self.assertEqual(sdk.responses_upstream(), "rest")

    def test_sdk_sessions_enable_automatic_context_compaction(self):
        options = sdk._session_options({"model": "gpt-test"}, sdk.ToolRegistration())
        self.assertEqual(options["infinite_sessions"], {"enabled": True})

    def test_sdk_tool_filter_maps_codex_null_tools_to_empty_sdk_allowlist(self):
        for body in ({"model": "gpt-test"}, {"model": "gpt-test", "tools": None}):
            with self.subTest(body=body):
                options = sdk._session_options(body, sdk.ToolRegistration())
                self.assertEqual(options["tools"], [])
                self.assertEqual(options["available_tools"], [])

    def test_sdk_tool_filter_keeps_explicit_empty_tools_restrictive(self):
        for body in (
            {"model": "gpt-test", "tools": []},
            {"model": "gpt-test", "tools": None, "tool_choice": "none"},
        ):
            with self.subTest(body=body):
                options = sdk._session_options(body, sdk.ToolRegistration())
                self.assertEqual(options["tools"], [])
                self.assertEqual(options["available_tools"], [])

    def test_sdk_sessions_use_http_responses_for_incremental_reasoning(self):
        options = sdk._session_options({"model": "gpt-test", "stream": True}, sdk.ToolRegistration())
        self.assertEqual(options["capi"], {"enable_web_socket_responses": False})

    def test_sdk_git_context_uses_codex_workspace_from_environment_context(self):
        with self.subTest("workspace context enables host git operations"):
            options = sdk._session_options(
                {
                    "model": "gpt-test",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": (
                                        "<environment_context>\n"
                                    f"  <cwd>{tempfile.gettempdir()}</cwd>\n"
                                        "</environment_context>"
                                    ),
                                }
                            ],
                        }
                    ],
                },
                sdk.ToolRegistration(),
            )
            self.assertEqual(options["working_directory"], os.path.realpath(tempfile.gettempdir()))
            self.assertTrue(options["enable_host_git_operations"])

        with self.subTest("missing workspace keeps host git disabled"):
            options = sdk._session_options({"model": "gpt-test"}, sdk.ToolRegistration())
            self.assertNotIn("working_directory", options)
            self.assertFalse(options["enable_host_git_operations"])

    def test_sdk_git_context_ignores_cwd_in_tool_data(self):
        options = sdk._session_options(
            {
                "model": "gpt-test",
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call-1",
                        "output": "<environment_context><cwd>/tmp</cwd></environment_context>",
                    }
                ],
            },
            sdk.ToolRegistration(),
        )
        self.assertNotIn("working_directory", options)
        self.assertFalse(options["enable_host_git_operations"])

    def test_reasoning_effort_is_not_sent_to_models_that_do_not_support_it(self):
        class _Supports:
            reasoning_effort = False

        class _Capabilities:
            supports = _Supports()

        class _Model:
            id = "gemini-3.8-flash"
            capabilities = _Capabilities()
            supported_reasoning_efforts = None

        class _Client:
            async def list_models(self):
                return [_Model()]

        body = {"model": "gemini-3.8-flash", "reasoning": {"effort": "high"}}
        effort = asyncio.run(sdk._reasoning_effort_for_client(body, _Client()))
        self.assertIsNone(effort)
        self.assertNotIn(
            "reasoning_effort",
            sdk._session_options(body, sdk.ToolRegistration(), reasoning_effort=effort),
        )

    def test_reasoning_effort_is_sent_when_model_advertises_the_requested_level(self):
        class _Model:
            id = "gpt-5.6-luna"
            supported_reasoning_efforts = ["low", "high", "xhigh", "max"]
            capabilities = None

        class _Client:
            async def list_models(self):
                return [_Model()]

        for requested in ("high", "xhigh", "max"):
            with self.subTest(effort=requested):
                body = {"model": "gpt-5.6-luna", "reasoning": {"effort": requested}}
                effort = asyncio.run(sdk._reasoning_effort_for_client(body, _Client()))
                self.assertEqual(effort, requested)
                self.assertEqual(
                    sdk._session_options(body, sdk.ToolRegistration(), reasoning_effort=effort)["reasoning_effort"],
                    requested,
                )

    def test_top_level_reasoning_effort_is_forwarded(self):
        class _Model:
            id = "gpt-5.6-luna"
            supported_reasoning_efforts = ["low", "high"]
            capabilities = None

        class _Client:
            async def list_models(self):
                return [_Model()]

        body = {"model": "gpt-5.6-luna", "reasoning_effort": "high"}
        effort = asyncio.run(sdk._reasoning_effort_for_client(body, _Client()))
        self.assertEqual(effort, "high")

    def test_recognizes_terminal_in_band_compaction_trigger(self):
        self.assertTrue(
            sdk.is_compaction_request(
                {
                    "input": [
                        {"type": "message", "role": "user", "content": "history"},
                        {"type": "compaction_trigger"},
                    ]
                }
            )
        )
        self.assertFalse(
            sdk.is_compaction_request(
                {"input": [{"type": "message", "role": "user", "content": "normal"}]}
            )
        )

    def test_function_and_custom_tools_are_declaration_only(self):
        registration = sdk.build_tool_registration(
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "mcp.server/read",
                        "description": "Read a value",
                        "parameters": {
                            "type": "object",
                            "properties": {"key": {"type": "string"}},
                            "required": ["key"],
                        },
                    },
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Apply a patch",
                    },
                ]
            }
        )

        self.assertEqual(
            [tool.name for tool in registration.tools],
            ["mcp_server_read", "ghcp_custom_apply_patch"],
        )
        self.assertTrue(all(tool.handler is None for tool in registration.tools))
        self.assertTrue(all(tool.skip_permission for tool in registration.tools))
        self.assertTrue(all(tool.defer == "never" for tool in registration.tools))
        self.assertEqual(
            registration.tools[1].parameters["properties"]["input"]["type"],
            "string",
        )

    def test_responses_lite_additional_tools_are_registered_with_their_namespace(self):
        # Codex 0.156 "Responses Lite" shape: no top-level tools; namespaced
        # declarations ride in an additional_tools input item.
        body = {"tools": None, "input": [
            {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": [
                {"type": "namespace", "name": "functions", "description": "", "tools": [
                    {"type": "custom", "name": "exec", "description": "Run JavaScript",
                     "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}},
                    {"type": "function", "name": "wait", "strict": False, "parameters": {
                        "type": "object", "properties": {"cell_id": {"type": "string"}}}},
                ]},
                {"type": "namespace", "name": "mcp__docs__", "description": "Docs server", "tools": [
                    {"type": "function", "name": "search", "parameters": {"type": "object", "properties": {}}},
                ]},
                {"type": "web_search"},
            ]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        ]}
        registration = sdk.build_tool_registration(body)
        self.assertEqual([tool.name for tool in registration.tools],
                         ["ghcp_custom_exec", "wait", "mcp__docs__search"])

        def returned(tool_name, arguments):
            call = sdk._tool_call(
                SimpleNamespace(request_id="request-1", tool_name=tool_name, arguments=arguments),
                registration,
            )
            return sdk._tool_item("session-1", call)

        exec_item = returned("ghcp_custom_exec", {"input": "await tools.exec_command({cmd: 'ls'})"})
        self.assertEqual((exec_item["type"], exec_item["name"]), ("custom_tool_call", "exec"))
        self.assertNotIn("namespace", exec_item)
        search_item = returned("mcp__docs__search", {"q": "x"})
        self.assertEqual((search_item["type"], search_item["name"], search_item["namespace"]),
                         ("function_call", "search", "mcp__docs__"))
        # The declarations are not rendered into the SDK prompt as text.
        self.assertEqual(sdk.input_to_prompt(body["input"]), "User: hi")

    def test_custom_runtime_alias_maps_back_to_the_original_tool_name(self):
        registration = sdk.build_tool_registration(
            {"tools": [{"type": "custom", "name": "apply_patch"}]}
        )
        call = sdk._tool_call(
            SimpleNamespace(
                request_id="request-1",
                tool_name="ghcp_custom_apply_patch",
                arguments={"input": "*** Begin Patch"},
            ),
            registration,
        )
        self.assertEqual(call.name, "apply_patch")
        self.assertEqual(call.tool_type, "custom")

    def test_call_id_round_trip_carries_resume_and_original_tool_metadata(self):
        call_id = sdk._encode_call_id(
            "session-1",
            "request-2",
            tool_name="apply_patch",
            tool_type="custom",
        )

        self.assertEqual(
            sdk._decode_call_id(call_id),
            {"s": "session-1", "r": "request-2", "n": "apply_patch", "t": "custom"},
        )
        self.assertIsNone(sdk._decode_call_id("call_from_another_provider"))

    def test_only_trailing_tool_outputs_resume_a_session(self):
        old = sdk._encode_call_id("session-1", "old", tool_name="one", tool_type="function")
        new = sdk._encode_call_id("session-1", "new", tool_name="two", tool_type="function")
        value = [
            {"type": "function_call_output", "call_id": old, "output": "old result"},
            {"role": "assistant", "content": "continued"},
            {"type": "function_call", "call_id": new, "name": "two", "arguments": "{}"},
            {"type": "function_call_output", "call_id": new, "output": "new result"},
        ]

        session_id, results = sdk.resolve_tool_continuation(value)
        self.assertEqual(session_id, "session-1")
        self.assertEqual([(item.request_id, item.output) for item in results], [("new", "new result")])
        self.assertEqual(
            sdk.resolve_tool_continuation(value + [{"role": "user", "content": "keep going"}]),
            (session_id, results),
        )
        self.assertIsNone(
            sdk.resolve_tool_continuation(value + [
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "new turn"},
            ])
        )

    def test_prompt_preserves_roles_and_omits_opaque_reasoning(self):
        prompt = sdk.input_to_prompt(
            [
                {"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
                {"type": "reasoning", "encrypted_content": "opaque"},
                {
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hi"}],
                },
            ]
        )
        self.assertEqual(prompt, "User: hello\n\nAssistant: hi")

    def test_input_image_becomes_native_sdk_blob_attachment(self):
        image = base64.b64encode(b"fake-png").decode("ascii")
        input_items = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is shown?"},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image}",
                    },
                ],
            }
        ]
        segments = sdk._render_input_segments(input_items)

        attachments = sdk._attachments_for_prompt(
            input_items, [segments[0][1]]
        )

        self.assertEqual(attachments, [{
            "type": "blob",
            "data": image,
            "mimeType": "image/png",
            "displayName": "image-1.png",
        }])

    def test_response_payload_preserves_custom_tool_shape(self):
        outcome = sdk.TurnOutcome(
            calls=[sdk.ToolCall("request-1", "apply_patch", "custom", {"input": "*** patch"})],
            usage={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
        )
        payload = sdk._response_payload({"model": "gpt-test"}, "session-1", outcome, "resp_1")

        item = payload["output"][0]
        self.assertEqual(item["type"], "custom_tool_call")
        self.assertEqual(item["input"], "*** patch")
        self.assertEqual(sdk._decode_call_id(item["call_id"])["s"], "session-1")

    def test_response_payload_unwraps_luna_apply_patch_arguments(self):
        patch_text = "*** Begin Patch\n*** Update File: example.txt\n@@\n-old\n+new\n*** End Patch"
        observed_arguments = [
            patch_text,
            {"input": patch_text},
            json.dumps({"input": patch_text}),
            {"patch": patch_text},
            json.dumps({"patch": patch_text}),
        ]

        for arguments in observed_arguments:
            with self.subTest(arguments=arguments):
                call = sdk.ToolCall("request-1", "apply_patch", "custom", arguments)
                self.assertEqual(sdk._arguments_json(call), patch_text)

    def test_custom_tool_does_not_unwrap_unknown_structured_arguments(self):
        call = sdk.ToolCall("request-1", "other_custom_tool", "custom", {"patch": "value"})
        self.assertEqual(json.loads(sdk._arguments_json(call)), {"patch": "value"})

    def test_response_payload_includes_input_and_output_tokens_details(self):
        outcome = sdk.TurnOutcome(
            usage={
                "input_tokens": 1000,
                "output_tokens": 150,
                "cached_input_tokens": 800,
                "cache_creation_input_tokens": 50,
                "fresh_input_tokens": 200,
                "reasoning_output_tokens": 40,
                "total_tokens": 1150,
            },
        )
        payload = sdk._response_payload({"model": "gpt-5.6-luna"}, "session-1", outcome, "resp_1")
        usage = payload["usage"]
        self.assertEqual(usage["input_tokens"], 1000)
        self.assertEqual(usage["output_tokens"], 150)
        self.assertEqual(usage["total_tokens"], 1150)
        self.assertEqual(usage["cached_input_tokens"], 800)
        self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 800)
        self.assertEqual(usage["input_tokens_details"]["cache_creation_input_tokens"], 50)
        self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], 40)



class _IsolatedSdkState:
    """Redirect SDK state files at a temp dir for the duration of a test."""

    def __enter__(self):
        import tempfile
        self._dir = tempfile.TemporaryDirectory()
        self._patch = patch.object(sdk, "_SDK_STATE_DIR", self._dir.name)
        self._patch.start()
        self._retired_patch = patch.object(sdk, "_retired_session_ids", set())
        self._retired_patch.start()
        return self._dir.name

    def __exit__(self, *exc):
        self._retired_patch.stop()
        self._patch.stop()
        self._dir.cleanup()
        return False


class CopilotSdkEventTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._sdk_state = _IsolatedSdkState()
        self._sdk_state.__enter__()
        self.addCleanup(self._sdk_state.__exit__, None, None, None)

    async def test_unknown_explicit_model_is_rejected_before_creating_session(self):
        client = SimpleNamespace(
            list_models=AsyncMock(return_value=[SimpleNamespace(id="gpt-5.6-sol")]),
            create_session=AsyncMock(),
        )
        body = {"model": "gpt-6.1-terra", "input": "hello"}
        with patch.object(sdk, "_get_client", AsyncMock(return_value=client)):
            response = await sdk.handle_responses(_ConnectedRequest(), body)
        self.assertEqual(response.status_code, 400)
        self.assertIn("refusing to silently substitute", json.loads(response.body)["error"]["message"])
        client.create_session.assert_not_awaited()

    async def test_model_validation_accepts_available_qualified_and_default_models(self):
        client = SimpleNamespace(
            list_models=AsyncMock(return_value=[SimpleNamespace(id="gpt-5.6-sol")]),
        )
        for model in ("gpt-5.6-sol", "openai/gpt-5.6-sol", "auto", None):
            with self.subTest(model=model):
                await sdk._validate_requested_model({"model": model}, client)

    async def test_model_validation_tolerates_unavailable_discovery(self):
        for result in (None, [], [SimpleNamespace(id=None)]):
            with self.subTest(result=result):
                client = SimpleNamespace(list_models=AsyncMock(return_value=result))
                await sdk._validate_requested_model({"model": "gpt-test"}, client)
        client = SimpleNamespace(list_models=AsyncMock(side_effect=RuntimeError("offline")))
        await sdk._validate_requested_model({"model": "gpt-test"}, client)

    async def test_actual_model_is_reported_for_streaming_and_non_streaming_responses(self):
        for stream in (False, True):
            for source in ("message", "usage"):
                with self.subTest(stream=stream, source=source):
                    session = _FakeSession()

                    async def dispatch():
                        session.emit("assistant.message", AssistantMessageData(
                            content="hello", message_id="main",
                            model="gpt-5.6-sol" if source == "message" else None,
                        ))
                        if source == "usage":
                            session.emit("assistant.usage", AssistantUsageData(
                                model="gpt-5.6-sol", input_tokens=100, output_tokens=10,
                            ))
                        session.emit("assistant.message", AssistantMessageData(
                            content="child result", message_id="child", model="gpt-6-luna",
                        ), agent_id="child")
                        session.emit("assistant.usage", AssistantUsageData(
                            model="gpt-6-luna", input_tokens=10, output_tokens=1,
                        ), agent_id="child")
                        session.emit("session.idle", SessionIdleData())

                    body = {"model": "gpt-6.1-terra", "input": "hello", "stream": stream}
                    finish = unittest.mock.Mock()
                    plan = SimpleNamespace(trace_context={}, usage_event={})
                    with patch.object(sdk, "_open_session", AsyncMock(return_value=(session, dispatch))):
                        response = await sdk.handle_responses(
                            _ConnectedRequest(), body, plan=plan, finish_usage_callback=finish,
                        )
                        if stream:
                            chunks = [chunk.decode() async for chunk in response.body_iterator]
                            completed = next(c for c in chunks if c.startswith("event: response.completed"))
                            payload = json.loads(completed.split("data: ", 1)[1])["response"]
                        else:
                            payload = json.loads(response.body)
                    self.assertEqual(payload["model"], "gpt-5.6-sol")
                    finish.assert_called_once()
                    self.assertEqual(finish.call_args.kwargs["response_payload"]["model"], "gpt-5.6-sol")

    def test_compaction_reports_actual_model_and_preserves_legacy_fallback(self):
        body = {"model": "gpt-6.1-terra"}
        outcome = sdk.TurnOutcome(text="summary", model="gpt-5.6-sol")
        payload = sdk.to_compaction_payload(body, "session-1", outcome, "response-1")
        self.assertEqual(payload["model"], "gpt-5.6-sol")
        outcome.model = None
        payload = sdk.to_compaction_payload(body, "session-1", outcome, "response-1", fallback_model="gpt-test")
        self.assertEqual(payload["model"], "gpt-test")
        self.assertEqual(sdk._response_payload(body, "session-1", outcome, "response-1")["model"], "gpt-6.1-terra")

    def test_billing_uses_actual_model_instead_of_requested_terra_rates(self):
        event = {
            "requested_model": "gpt-6.1-terra",
            "resolved_model": "gpt-6.1-terra",
            "response_model": "gpt-5.6-sol",
            "usage": {"fresh_input_tokens": 31_554, "output_tokens": 824},
        }
        self.assertEqual(sdk.util._usage_event_model_name(event), "gpt-5.6-sol")
        self.assertAlmostEqual(sdk.util._usage_event_estimated_cost(event), 0.142696)

    def test_trace_retains_raw_upstream_response_model(self):
        record = {}
        tap = sdk._SseUsageTap(None, record)
        payload = {"type": "response.completed", "response": {
            "model": "gpt-5.6-sol", "usage": {"input_tokens": 100},
        }}
        tap._observe(("data: " + json.dumps(payload) + "\n\n").encode())
        self.assertEqual(record["response_model"], "gpt-5.6-sol")
        self.assertEqual(record["input_tokens"], 100)

    async def test_non_streaming_event_translation_collects_text_and_usage(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="SDK", message_id="message-1"),
            )
            session.emit(
                "assistant.usage",
                AssistantUsageData(model="gpt-test", input_tokens=4, output_tokens=2),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        self.assertEqual(outcome.text, "SDK")
        self.assertEqual(outcome.usage["total_tokens"], 6)

    async def test_usage_event_subtracts_cached_tokens_from_fresh(self):
        """AssistantUsageData.input_tokens is the *total* (fresh + cached).
        _usage_from_event must subtract cache_read_tokens so that
        fresh_input_tokens and cached_input_tokens are reported correctly."""
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.usage",
                AssistantUsageData(
                    model="gpt-test",
                    input_tokens=300,   # total = 100 fresh + 200 cached
                    output_tokens=50,
                    cache_read_tokens=200,
                    reasoning_tokens=10,
                ),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        u = outcome.usage
        self.assertEqual(u["input_tokens"], 300)
        self.assertEqual(u["cached_input_tokens"], 200)
        self.assertEqual(u["fresh_input_tokens"], 100)
        self.assertEqual(u["pricing_fresh_input_tokens"], 100)
        self.assertEqual(u["pricing_cached_input_tokens"], 200)
        self.assertEqual(u["output_tokens"], 50)
        self.assertEqual(u["reasoning_output_tokens"], 10)
        self.assertEqual(u["total_tokens"], 350)

    async def test_usage_event_no_cached_tokens_fresh_equals_total(self):
        """When cache_read_tokens is zero, fresh_input_tokens == input_tokens."""
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.usage",
                AssistantUsageData(model="gpt-test", input_tokens=80, output_tokens=20),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        u = outcome.usage
        self.assertEqual(u["input_tokens"], 80)
        self.assertEqual(u["cached_input_tokens"], 0)
        self.assertEqual(u["fresh_input_tokens"], 80)
        self.assertEqual(u["output_tokens"], 20)

    async def test_usage_events_are_accumulated_across_model_calls_in_one_turn(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.usage",
                AssistantUsageData(model="gpt-test", input_tokens=100, output_tokens=10),
            )
            session.emit(
                "assistant.usage",
                AssistantUsageData(
                    model="gpt-test",
                    input_tokens=40,
                    output_tokens=20,
                    cache_read_tokens=30,
                    cache_write_tokens=2,
                    reasoning_tokens=5,
                ),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        self.assertEqual(outcome.usage["input_tokens"], 140)
        self.assertEqual(outcome.usage["output_tokens"], 30)
        self.assertEqual(outcome.usage["cached_input_tokens"], 30)
        self.assertEqual(outcome.usage["fresh_input_tokens"], 110)
        self.assertEqual(outcome.usage["cache_creation_input_tokens"], 2)
        self.assertEqual(outcome.usage["reasoning_output_tokens"], 5)
        self.assertEqual(outcome.usage["total_tokens"], 170)

    async def test_shutdown_usage_wins_over_per_call_usage_events(self):
        """The two sources describe the same tokens; exactly one must win."""
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.usage",
                AssistantUsageData(model="gpt-test", input_tokens=100, output_tokens=10),
            )
            session.emit(
                "session.shutdown",
                SimpleNamespace(
                    token_details=None,
                    model_metrics={
                        "gpt-test": SimpleNamespace(
                            usage=SimpleNamespace(
                                input_tokens=500,
                                cache_read_tokens=100,
                                cache_write_tokens=50,
                                output_tokens=40,
                                reasoning_tokens=7,
                            )
                        )
                    },
                ),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        # Shutdown totals, not the 100/10 from the per-call event, and not a sum.
        self.assertEqual(outcome.usage["input_tokens"], 500)
        self.assertEqual(outcome.usage["output_tokens"], 40)
        self.assertEqual(outcome.usage["fresh_input_tokens"], 400)
        self.assertEqual(outcome.event_usage["input_tokens"], 100)

    async def test_multi_call_context_usage_is_separate_from_billing(self):
        for stream in (False, True):
            for compact in (False, True):
                for shutdown in (False, True):
                    with self.subTest(stream=stream, compact=compact, shutdown=shutdown):
                        session = _FakeSession()
                        session.session_id = f"usage-{stream}-{compact}-{shutdown}"

                        async def dispatch():
                            session.emit("assistant.usage", AssistantUsageData(
                                model="gpt-test", input_tokens=100, output_tokens=10,
                                cache_read_tokens=80, cache_write_tokens=5, reasoning_tokens=4,
                            ))
                            session.emit("assistant.usage", AssistantUsageData(
                                model="gpt-test", input_tokens=40, output_tokens=20,
                                cache_read_tokens=30, cache_write_tokens=2, reasoning_tokens=5,
                            ))
                            if shutdown:
                                session.emit("session.shutdown", {
                                    "modelMetrics": {"gpt-test": {"usage": {
                                        "inputTokens": 200, "outputTokens": 50,
                                        "cacheReadTokens": 150, "cacheWriteTokens": 10,
                                        "reasoningTokens": 12,
                                    }}},
                                })
                            session.emit("session.idle", SessionIdleData())

                        finished = []
                        with patch.object(sdk, "_open_session", AsyncMock(return_value=(session, dispatch))), \
                             patch.object(sdk, "_release_session", AsyncMock()):
                            response = await sdk.handle_responses(
                                _ConnectedRequest(),
                                {"model": "gpt-test", "input": "test", "stream": stream},
                                is_compact=compact,
                                plan=SimpleNamespace(usage_event={}),
                                finish_usage_callback=lambda _plan, status, **kwargs: finished.append((status, kwargs)),
                            )
                            if stream:
                                events = [
                                    json.loads(line[6:])
                                    async for chunk in response.body_iterator
                                    for line in chunk.decode().splitlines()
                                    if line.startswith("data: ")
                                ]
                                payload = next(e["response"] for e in events if e["type"] == "response.completed")
                            else:
                                payload = json.loads(response.body)

                        usage = payload["usage"]
                        self.assertEqual(usage["input_tokens"], 40)
                        self.assertEqual(usage["output_tokens"], 20)
                        self.assertEqual(usage["total_tokens"], 60)
                        self.assertEqual(usage["cached_input_tokens"], 30)
                        self.assertEqual(usage["fresh_input_tokens"], 10)
                        self.assertEqual(usage["input_tokens_details"], {
                            "cached_tokens": 30, "cache_creation_input_tokens": 2,
                        })
                        self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], 5)
                        self.assertEqual(len(finished), 1)
                        self.assertEqual(finished[0][0], 200)
                        tracked = finished[0][1]["usage"]
                        self.assertEqual(tracked["input_tokens"], 200 if shutdown else 140)
                        self.assertEqual(tracked["output_tokens"], 50 if shutdown else 30)
                        self.assertEqual(tracked["total_tokens"], 250 if shutdown else 170)
                        self.assertEqual(tracked["pricing_fresh_input_tokens"], 50 if shutdown else 30)
                        self.assertEqual(tracked["pricing_cached_input_tokens"], 150 if shutdown else 110)
                        self.assertEqual(tracked["pricing_cache_creation_input_tokens"], 10 if shutdown else 7)

    async def test_subagent_usage_does_not_replace_main_context_usage(self):
        for markers in ({"agent_id": "child"}, {"parent_tool_call_id": "child-call"}):
            with self.subTest(markers=markers):
                session = _FakeSession()

                async def dispatch():
                    session.emit("assistant.usage", AssistantUsageData(
                        model="gpt-test", input_tokens=100, output_tokens=10,
                    ))
                    session.emit("assistant.usage", AssistantUsageData(
                        model="gpt-test", input_tokens=40, output_tokens=20,
                        parent_tool_call_id=markers.get("parent_tool_call_id"),
                    ), agent_id=markers.get("agent_id"))
                    session.emit("session.idle", SessionIdleData())

                outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
                payload = sdk._response_payload({"model": "gpt-test"}, session.session_id, outcome, "resp-1")
                self.assertEqual(payload["usage"]["input_tokens"], 100)
                self.assertEqual(payload["usage"]["total_tokens"], 110)
                self.assertEqual(outcome.usage["input_tokens"], 140)
                self.assertEqual(outcome.usage["output_tokens"], 30)

    async def test_context_usage_tracks_last_call_without_clamping(self):
        for inputs in ((168486, 172118), (280000,)):
            with self.subTest(inputs=inputs):
                session = _FakeSession()

                async def dispatch():
                    for input_tokens in inputs:
                        session.emit("assistant.usage", AssistantUsageData(
                            model="gpt-test", input_tokens=input_tokens, output_tokens=100,
                        ))
                    session.emit("session.idle", SessionIdleData())

                outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
                payload = sdk._response_payload({"model": "gpt-test"}, session.session_id, outcome, "resp-1")
                self.assertEqual(payload["usage"]["input_tokens"], inputs[-1])
                self.assertEqual(payload["usage"]["total_tokens"], inputs[-1] + 100)
                self.assertEqual(outcome.usage["input_tokens"], sum(inputs))

    async def test_shutdown_baseline_survives_a_proxy_restart(self):
        """A resumed session must not bill its whole history to one request."""
        def shutdown(total_input, output):
            return SimpleNamespace(
                token_details=None,
                model_metrics={
                    "gpt-test": SimpleNamespace(
                        usage=SimpleNamespace(
                            input_tokens=total_input,
                            cache_read_tokens=0,
                            cache_write_tokens=0,
                            output_tokens=output,
                            reasoning_tokens=0,
                        )
                    )
                },
            )

        async def run_turn(total_input, output):
            session = _FakeSession()

            async def dispatch():
                session.emit("session.shutdown", shutdown(total_input, output))
                session.emit("session.idle", SessionIdleData())

            return await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())

        first = await run_turn(1000, 50)
        self.assertEqual(first.usage["input_tokens"], 1000)

        # Session-cumulative totals keep climbing; the second turn is the delta.
        second = await run_turn(3000, 120)
        self.assertEqual(second.usage["input_tokens"], 2000)
        self.assertEqual(second.usage["output_tokens"], 70)

        # Simulate a proxy restart: only the on-disk baseline is left.
        self.assertIsNotNone(sdk._shutdown_baseline("session-1"))
        third = await run_turn(3500, 130)
        self.assertEqual(third.usage["input_tokens"], 500)
        self.assertEqual(third.usage["output_tokens"], 10)

    async def test_open_session_resumes_alias_and_sends_only_new_input(self):
        """The fix for replaying a whole transcript into a fresh session."""
        created = []
        resumed = []
        sent = []

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id

            async def send(self, prompt):
                sent.append(prompt)

        class _Client:
            async def create_session(self, **options):
                created.append(options)
                return _Session("sdk-session-1")

            async def resume_session(self, session_id, **options):
                resumed.append(session_id)
                return _Session(session_id)

        first_body = {"input": [{"role": "user", "content": "hello"}], "session_id": "thread-A"}
        with patch.object(sdk, "_get_client", return_value=_Client()):
            session, dispatch = await sdk._open_session(first_body, sdk.ToolRegistration())
            await dispatch()
        self.assertEqual(len(created), 1)
        self.assertEqual(sent, ["User: hello"])

        # The turn succeeded, so the watermark becomes durable.
        sdk._commit_alias_watermark(session.session_id, success=True)

        second_body = {
            "input": [
                {"role": "user", "content": "hello"},
                {"type": "message", "role": "assistant", "content": "hi"},
                {"role": "user", "content": "next question"},
            ],
            "session_id": "thread-A",
        }
        with patch.object(sdk, "_get_client", return_value=_Client()):
            _, dispatch = await sdk._open_session(second_body, sdk.ToolRegistration())
            await dispatch()

        # Resumed rather than recreated, and only the new user turn was sent.
        self.assertEqual(resumed, ["sdk-session-1"])
        self.assertEqual(len(created), 1)
        self.assertEqual(sent[1], "User: next question")

    async def test_open_session_refreshes_watermark_after_a_recovery_wait(self):
        session = _FakeSession()
        session.session_id = "sdk-recovered"
        session.send = AsyncMock()
        client = SimpleNamespace()
        registration = sdk.ToolRegistration()
        prior_input = [{"role": "user", "content": "prior request"}]
        failed_input = [*prior_input, {"role": "user", "content": "failed request"}]
        next_body = {
            "model": "gpt-test",
            "session_id": "thread-recovered",
            "input": [*failed_input, {"role": "user", "content": "continue"}],
        }
        prior_fingerprints = sdk._segment_fingerprints(sdk._render_input_segments(prior_input))
        failed_fingerprints = sdk._segment_fingerprints(sdk._render_input_segments(failed_input))
        options = sdk._session_options(next_body, registration, reasoning_effort=None)
        await sdk._track_live_session(session, options=options, fingerprints=prior_fingerprints)
        sdk._remember_session(session.session_id)
        sdk._remember_session_alias("thread-recovered", session.session_id, prior_fingerprints)
        sdk._pending_alias_watermark[session.session_id] = (
            "thread-recovered",
            failed_fingerprints,
        )

        async def recover_session(*_args, **_kwargs):
            sdk._commit_alias_watermark(session.session_id, success=True)
            return session

        with patch.object(sdk, "_get_client", AsyncMock(return_value=client)), \
             patch.object(sdk, "_reuse_live_session", side_effect=recover_session):
            resumed, dispatch = await sdk._open_session(next_body, registration)
            await dispatch()

        self.assertIs(resumed, session)
        self.assertIn("continue", session.send.await_args.args[0])
        self.assertNotIn("failed request", session.send.await_args.args[0])
        sdk._commit_alias_watermark(session.session_id, success=True)
        await sdk._evict_live_session(session.session_id)

    async def test_open_session_sends_input_image_as_sdk_attachment(self):
        sent = []

        class _Session(_FakeSession):
            async def send(self, prompt, **kwargs):
                sent.append((prompt, kwargs))

        class _Client:
            async def create_session(self, **options):
                return _Session()

        image = base64.b64encode(b"fake-png").decode("ascii")
        body = {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe this image."},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{image}",
                        },
                    ],
                }
            ]
        }

        with patch.object(sdk, "_get_client", return_value=_Client()):
            _, dispatch = await sdk._open_session(body, sdk.ToolRegistration())
            await dispatch()

        self.assertEqual(sent[0][0], "User: Describe this image.\n[image supplied by client]")
        self.assertEqual(sent[0][1]["attachments"], [{
            "type": "blob",
            "data": image,
            "mimeType": "image/png",
            "displayName": "image-1.png",
        }])

    async def test_open_session_does_not_commit_watermark_for_a_failed_turn(self):
        sdk._pending_alias_watermark["sdk-session-9"] = ("thread-B", ["abc"])
        sdk._commit_alias_watermark("sdk-session-9", success=False)
        self.assertIsNone(sdk._session_for_alias("thread-B"))

    async def test_tool_continuation_falls_back_to_session_send_when_pending_tool_call_rejected(self):
        sent = []
        handled = []

        class _RpcTools:
            async def handle_pending_tool_call(self, req):
                handled.append(req)
                return SimpleNamespace(success=False)

        class _Rpc:
            tools = _RpcTools()

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id
                self.rpc = _Rpc()

            async def send(self, prompt):
                sent.append(prompt)

        class _Client:
            async def resume_session(self, session_id, **options):
                return _Session(session_id)

        call_id = sdk._encode_call_id("sdk-sess-1", "req-1", tool_name="bash", tool_type="function")
        body = {
            "input": [
                {"role": "user", "content": "run ls"},
                {"type": "function_call", "call_id": call_id, "name": "bash", "arguments": '{"cmd":"ls"}'},
                {"type": "function_call_output", "call_id": call_id, "output": "file1.txt"},
            ],
            "session_id": "thread-C",
        }
        sdk._remember_session("sdk-sess-1")
        with patch.object(sdk, "_get_client", return_value=_Client()):
            session, dispatch = await sdk._open_session(body, sdk.ToolRegistration())
            await dispatch()

        self.assertEqual(len(handled), 1)
        self.assertEqual(handled[0].request_id, "req-1")
        self.assertEqual(handled[0].result.text_result_for_llm, "file1.txt")
        self.assertEqual(handled[0].result.result_type, "success")
        self.assertEqual(len(sent), 1)
        self.assertIn("Tool result for bash: file1.txt", sent[0])

    async def test_tool_continuation_falls_back_to_create_session_when_resume_fails(self):
        created = []
        sent = []

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id

            async def send(self, prompt):
                sent.append(prompt)

        class _Client:
            async def resume_session(self, session_id, **options):
                raise RuntimeError("Session state missing on disk")

            async def create_session(self, **options):
                created.append(options)
                return _Session("new-sdk-sess")

        call_id = sdk._encode_call_id("lost-sess-1", "req-1", tool_name="bash", tool_type="function")
        body = {
            "input": [
                {"role": "user", "content": "run ls"},
                {"type": "function_call", "call_id": call_id, "name": "bash", "arguments": '{"cmd":"ls"}'},
                {"type": "function_call_output", "call_id": call_id, "output": "file1.txt"},
            ],
            "session_id": "thread-D",
        }
        sdk._remember_session("lost-sess-1")
        with patch.object(sdk, "_get_client", return_value=_Client()):
            session, dispatch = await sdk._open_session(body, sdk.ToolRegistration())
            await dispatch()

        self.assertEqual(len(created), 1)
        self.assertEqual(session.session_id, "new-sdk-sess")
        self.assertEqual(len(sent), 1)
        self.assertIn("Tool result: file1.txt", sent[0])


    async def test_external_tool_request_suspends_and_returns_to_caller(self):
        session = _FakeSession()
        registration = sdk.build_tool_registration(
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            }
        )

        async def dispatch():
            session.emit(
                "external_tool.requested",
                ExternalToolRequestedData(
                    request_id="request-1",
                    session_id="session-1",
                    tool_call_id="runtime-call-1",
                    tool_name="lookup",
                    arguments={"key": "value"},
                ),
            )

        outcome = await sdk._wait_for_outcome(session, dispatch, registration)

        self.assertEqual(len(outcome.calls), 1)
        self.assertEqual(outcome.calls[0].name, "lookup")
        self.assertEqual(json.loads(sdk._arguments_json(outcome.calls[0])), {"key": "value"})

    async def test_tool_call_captures_session_shutdown_usage(self):
        session = _FakeSession()
        registration = sdk.build_tool_registration(
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            }
        )

        async def dispatch():
            session.emit(
                "external_tool.requested",
                ExternalToolRequestedData(
                    request_id="request-1",
                    session_id="session-1",
                    tool_call_id="runtime-call-1",
                    tool_name="lookup",
                    arguments={"key": "value"},
                ),
            )
            session.emit(
                "session.shutdown",
                SimpleNamespace(
                    token_details=None,
                    model_metrics={
                        "gpt-test": SimpleNamespace(
                            usage=SimpleNamespace(
                                input_tokens=400,
                                cache_read_tokens=300,
                                cache_write_tokens=0,
                                output_tokens=50,
                                reasoning_tokens=0,
                            )
                        )
                    },
                ),
            )

        outcome = await sdk._wait_for_outcome(session, dispatch, registration)
        self.assertEqual(len(outcome.calls), 1)
        self.assertEqual(outcome.usage["input_tokens"], 400)
        self.assertEqual(outcome.usage["cached_input_tokens"], 300)
        self.assertEqual(outcome.usage["output_tokens"], 50)

    async def test_stream_turn_tool_call_captures_session_shutdown_usage(self):
        session = _FakeSession()
        registration = sdk.build_tool_registration(
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            }
        )

        async def dispatch():
            session.emit(
                "external_tool.requested",
                ExternalToolRequestedData(
                    request_id="request-1",
                    session_id="session-1",
                    tool_call_id="runtime-call-1",
                    tool_name="lookup",
                    arguments={"key": "value"},
                ),
            )
            session.emit(
                "session.shutdown",
                SimpleNamespace(
                    token_details=None,
                    model_metrics={
                        "gpt-test": SimpleNamespace(
                            usage=SimpleNamespace(
                                input_tokens=600,
                                cache_read_tokens=450,
                                cache_write_tokens=0,
                                output_tokens=35,
                                reasoning_tokens=0,
                            )
                        )
                    },
                ),
            )

        chunks = [
            chunk.decode()
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(),
                {"model": "gpt-test"},
                session,
                dispatch,
                registration,
            )
        ]
        completed = [c for c in chunks if "response.completed" in c]
        self.assertEqual(len(completed), 1)
        data = json.loads(completed[0].replace("event: response.completed\ndata: ", "").strip())
        usage = data["response"]["usage"]
        self.assertEqual(usage["input_tokens"], 600)
        self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 450)
        self.assertEqual(usage["output_tokens"], 35)

    async def test_stream_emits_responses_event_sequence(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="hello", message_id="message-1"),
            )
            session.emit("session.idle", SessionIdleData())

        chunks = [
            chunk.decode()
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(),
                {"model": "gpt-test"},
                session,
                dispatch,
                sdk.ToolRegistration(),
            )
        ]
        wire = "".join(chunks)

        expected = [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
        positions = [wire.index(f"event: {name}") for name in expected]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(session.disconnected)

    async def test_stream_marks_text_beside_tool_calls_as_commentary(self):
        session = _FakeSession()
        registration = sdk.build_tool_registration(
            {"tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}]}
        )

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="Checking the inventory next.", message_id="m-1"),
            )
            session.emit(
                "external_tool.requested",
                ExternalToolRequestedData(
                    request_id="request-1",
                    session_id="session-1",
                    tool_call_id="runtime-call-1",
                    tool_name="lookup",
                    arguments={},
                ),
            )
            session.emit("session.idle", SessionIdleData())

        chunks = [
            chunk.decode()
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(), {"model": "gpt-test"}, session, dispatch, registration,
            )
        ]
        done = [
            json.loads(c.split("data: ", 1)[1])["item"]
            for c in chunks
            if c.startswith("event: response.output_item.done")
        ]
        messages = [item for item in done if item["type"] == "message"]
        self.assertEqual([item["phase"] for item in messages], ["commentary"])
        completed = next(c for c in chunks if c.startswith("event: response.completed"))
        output = json.loads(completed.split("data: ", 1)[1])["response"]["output"]
        self.assertEqual(
            [item.get("phase") for item in output if item["type"] == "message"],
            ["commentary"],
        )

    async def test_stream_forwards_sdk_message_phase_on_the_added_item(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message_start",
                SimpleNamespace(message_id="m-1", phase="final_answer"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="done", message_id="m-1"),
            )
            session.emit("session.idle", SessionIdleData())

        chunks = [
            chunk.decode()
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(), {"model": "gpt-test"}, session, dispatch, sdk.ToolRegistration(),
            )
        ]
        added = [
            json.loads(c.split("data: ", 1)[1])["item"]
            for c in chunks
            if c.startswith("event: response.output_item.added")
        ]
        self.assertEqual([item.get("phase") for item in added if item["type"] == "message"], ["final_answer"])

    async def test_wait_for_outcome_collects_reasoning_without_duplication(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.reasoning_delta",
                AssistantReasoningDeltaData(delta_content="thinking step", reasoning_id="r-1"),
            )
            session.emit(
                "assistant.reasoning",
                AssistantReasoningData(content="thinking step", reasoning_id="r-1"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="answer", message_id="m-1"),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
        self.assertEqual(outcome.reasoning, "thinking step")
        self.assertEqual(outcome.text, "answer")

    async def test_wait_for_outcome_does_not_expose_internal_compaction_summary(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "session.compaction_complete",
                SimpleNamespace(summary_content="internal SDK summary"),
            )
            session.emit(
                "assistant.message",
                AssistantMessageData(content="visible answer", message_id="m-1"),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
        self.assertEqual(outcome.text, "visible answer")

    async def test_stream_emits_reasoning_and_message_with_stable_ids_and_indices(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.reasoning_delta",
                AssistantReasoningDeltaData(delta_content="thought", reasoning_id="r-1"),
            )
            session.emit(
                "assistant.reasoning",
                AssistantReasoningData(content="thought", reasoning_id="r-1"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="reply", message_id="m-1"),
            )
            session.emit("session.idle", SessionIdleData())

        events: list[tuple[str, dict]] = []
        async for chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test"},
            session,
            dispatch,
            sdk.ToolRegistration(),
        ):
            text = chunk.decode()
            for block in text.strip().split("\n\n"):
                if not block.strip():
                    continue
                lines = block.splitlines()
                ev_name = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", ""))
                events.append((ev_name, data))

        event_names = [name for name, _ in events]
        expected_names = [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
        self.assertEqual(event_names, expected_names)

        reasoning_deltas = [
            (data["summary_index"], data["delta"])
            for name, data in events
            if name == "response.reasoning_summary_text.delta"
        ]
        self.assertEqual(reasoning_deltas, [(0, "**Thinking**"), (1, "thought")])

        # Verify reasoning item has output_index 0 and message has output_index 1
        reasoning_added = next(d for name, d in events if name == "response.output_item.added" and d["item"]["type"] == "reasoning")
        message_added = next(d for name, d in events if name == "response.output_item.added" and d["item"]["type"] == "message")
        self.assertEqual(reasoning_added["output_index"], 0)
        self.assertEqual(message_added["output_index"], 1)

        # Verify response.completed matches item IDs and ordering
        completed = events[-1][1]["response"]
        self.assertEqual(len(completed["output"]), 2)
        self.assertEqual(completed["output"][0]["id"], reasoning_added["item"]["id"])
        self.assertEqual(completed["output"][0]["type"], "reasoning")
        self.assertEqual(
            completed["output"][0]["summary"],
            [{"type": "summary_text", "text": "**Thinking**\n\nthought"}],
        )
        self.assertEqual(
            completed["output"][0]["content"],
            [{"type": "reasoning_text", "text": "**Thinking**\n\nthought"}],
        )
        self.assertEqual(completed["output"][1]["id"], message_added["item"]["id"])
        self.assertEqual(completed["output"][1]["type"], "message")

    async def test_stream_closes_reasoning_summary_parts_as_paragraphs_finish(self):
        # Delta shapes observed from the SDK runtime: a blank line can arrive
        # split across deltas, as its own delta, or inside a larger delta.
        sdk_deltas = [
            "**Planning ", "the ", "fix**\n", "\n",
            "I need ", "to look.",
            "\n\n",
            "**Checking ", "order**\n\nThe client ", "drops deltas.",
        ]
        expected_parts = [
            "**Planning the fix**",
            "I need to look.",
            "**Checking order**",
            "The client drops deltas.",
        ]
        streams = {}
        # Codex ignores summary deltas whenever concurrent reasoning summaries
        # are enabled, even when it omits stream_options for a model without a
        # summary parameter, so the stream must not depend on that option.
        for label, extra in (
            ("sequential_cutoff", {"stream_options": {"reasoning_summary_delivery": "sequential_cutoff"}}),
            ("no_stream_options", {}),
        ):
            session = _FakeSession()

            async def dispatch(session=session):
                for delta in sdk_deltas:
                    session.emit(
                        "assistant.reasoning_delta",
                        AssistantReasoningDeltaData(delta_content=delta, reasoning_id="r-1"),
                    )
                session.emit(
                    "assistant.message_delta",
                    AssistantMessageDeltaData(delta_content="reply", message_id="m-1"),
                )
                session.emit("session.idle", SessionIdleData())

            events: list[tuple[str, dict]] = []
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(),
                {"model": "gpt-test", **extra},
                session,
                dispatch,
                sdk.ToolRegistration(),
            ):
                for block in chunk.decode().strip().split("\n\n"):
                    if not block.strip():
                        continue
                    lines = block.splitlines()
                    event_name = lines[0].replace("event: ", "").strip()
                    events.append((event_name, json.loads(lines[1].replace("data: ", ""))))
            streams[label] = events

        for label, events in streams.items():
            with self.subTest(label):
                reasoning_id = next(
                    data["item"]["id"]
                    for name, data in events
                    if name == "response.output_item.added" and data["item"]["type"] == "reasoning"
                )
                done = [data for name, data in events if name == "response.reasoning_summary_text.done"]
                self.assertEqual([data["text"] for data in done], expected_parts)
                self.assertEqual([data["summary_index"] for data in done], [0, 1, 2, 3])
                self.assertTrue(all(data["item_id"] == reasoning_id for data in done))
                for name in (
                    "response.reasoning_summary_part.added",
                    "response.reasoning_summary_part.done",
                ):
                    self.assertEqual(
                        [data["summary_index"] for event, data in events if event == name],
                        [0, 1, 2, 3],
                    )

                # Legacy clients render deltas; they must rebuild each part.
                for index, text in enumerate(expected_parts):
                    self.assertEqual(
                        "".join(
                            data["delta"]
                            for name, data in events
                            if name == "response.reasoning_summary_text.delta"
                            and data["summary_index"] == index
                        ),
                        text,
                    )

                # Each part completes before the next part starts streaming, not
                # only when reasoning ends.
                positions = {
                    (name, data.get("summary_index")): position
                    for position, (name, data) in reversed(list(enumerate(events)))
                }
                for index in range(len(expected_parts) - 1):
                    self.assertLess(
                        positions[("response.reasoning_summary_text.done", index)],
                        positions[("response.reasoning_summary_text.delta", index + 1)],
                    )

                # Codex joins parts with a blank line; that must equal the item.
                completed = events[-1][1]["response"]
                self.assertEqual(
                    completed["output"][0]["summary"],
                    [{"type": "summary_text", "text": "\n\n".join(expected_parts)}],
                )

        self.assertEqual(
            [(name, data.get("summary_index"), data.get("text"), data.get("delta"))
             for name, data in streams["sequential_cutoff"]
             if name.startswith("response.reasoning_summary")],
            [(name, data.get("summary_index"), data.get("text"), data.get("delta"))
             for name, data in streams["no_stream_options"]
             if name.startswith("response.reasoning_summary")],
        )

    async def test_stream_finishes_a_paused_reasoning_paragraph_before_the_next_section(self):
        # Copilot sends a summary section as a burst, then goes quiet while the
        # model keeps thinking; the next section's blank line comes much later.
        session = _FakeSession()

        async def dispatch():
            for delta in ["**First**\n\n", "Body of"]:
                session.emit("assistant.reasoning_delta",
                             AssistantReasoningDeltaData(delta_content=delta, reasoning_id="r-1"))
            # Copilot also pauses mid-sentence; that must not split the paragraph.
            await asyncio.sleep(0.2)
            session.emit("assistant.reasoning_delta",
                         AssistantReasoningDeltaData(delta_content=" the first section.", reasoning_id="r-1"))
            await asyncio.sleep(0.4)
            for delta in ["\n\n", "**Second**\n\n", "More."]:
                session.emit("assistant.reasoning_delta",
                             AssistantReasoningDeltaData(delta_content=delta, reasoning_id="r-1"))
            session.emit("assistant.message_delta",
                         AssistantMessageDeltaData(delta_content="reply", message_id="m-1"))
            session.emit("session.idle", SessionIdleData())

        timed: list[tuple[float, str, dict]] = []
        loop = asyncio.get_running_loop()
        with patch.object(sdk, "_REASONING_PART_IDLE_SECONDS", 0.05):
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(), {"model": "gpt-test"}, session, dispatch, sdk.ToolRegistration(),
            ):
                for block in chunk.decode().strip().split("\n\n"):
                    lines = block.splitlines()
                    if len(lines) == 2:
                        timed.append((loop.time(), lines[0][7:], json.loads(lines[1][6:])))

        done = [(t, data["text"]) for t, name, data in timed
                if name == "response.reasoning_summary_text.done"]
        self.assertEqual([text for _, text in done],
                         ["**First**", "Body of the first section.", "**Second**", "More."])
        second_started = next(t for t, name, data in timed
                              if name == "response.reasoning_summary_text.delta" and data["delta"] == "**Second**")
        self.assertLess(done[1][0], second_started - 0.2)

    def test_reasoning_parts_flush_continuous_sdk_streams_at_sentence_boundaries(self):
        parts = sdk._ReasoningSummaryParts("r-1", 0)
        with patch.object(sdk, "_REASONING_PART_MAX_CHARS", 20):
            chunks = parts.feed("First complete thought.")
            chunks.extend(parts.feed(" Second complete thought."))
        events = []
        for chunk in chunks:
            lines = chunk.decode().strip().splitlines()
            events.append((
                lines[0].removeprefix("event: "),
                json.loads(lines[1].removeprefix("data: ")),
            ))
        self.assertEqual(
            [data["text"] for name, data in events if name == "response.reasoning_summary_text.done"],
            ["First complete thought.", "Second complete thought."],
        )

    def test_extract_shutdown_usage_prefers_token_details_over_model_metrics(self):
        """tokenDetails is the session-wide superset; modelMetrics undercounts."""
        usage = sdk._extract_shutdown_usage({
            "tokenDetails": {
                "input": {"tokenCount": 282},
                "cache_read": {"tokenCount": 3076421},
                "cache_write": {"tokenCount": 255349},
                "output": {"tokenCount": 38342},
            },
            "modelMetrics": {
                "gpt-5.6-luna": {
                    "usage": {
                        "inputTokens": 3006170,
                        "outputTokens": 33717,
                        "cacheReadTokens": 2752601,
                        "cacheWriteTokens": 253437,
                        "reasoningTokens": 26418,
                    }
                }
            },
        })
        self.assertEqual(usage["input_tokens"], 282 + 3076421 + 255349)
        self.assertEqual(usage["cached_input_tokens"], 3076421)
        self.assertEqual(usage["cache_creation_input_tokens"], 255349)
        self.assertEqual(usage["fresh_input_tokens"], 282 + 255349)
        self.assertEqual(usage["output_tokens"], 38342)
        # Cache creation is fresh input; only cache reads are excluded.
        self.assertEqual(usage["pricing_fresh_input_tokens"], 282 + 255349)
        # Reasoning only ever appears under modelMetrics.
        self.assertEqual(usage["reasoning_output_tokens"], 26418)
        self.assertEqual(usage["total_tokens"], usage["fresh_input_tokens"] + usage["output_tokens"])

    def test_dashboard_excludes_cached_sdk_tokens_from_total_volume(self):
        """SDK totals match REST: fresh input plus output only."""
        import dashboard

        event = {
            "requested_model": "gpt-5.6-luna",
            "finished_at": "2026-09-03T19:31:00+00:00",
            "usage": {
                "input_tokens": 65_087,
                "cached_input_tokens": 54_898,
                "cache_creation_input_tokens": 10_186,
                "fresh_input_tokens": 10_189,
                "output_tokens": 936,
                "total_tokens": 66_023,
            },
        }

        prepared = dashboard._prepare_usage_event(event)
        self.assertEqual(prepared["input_tokens"], 10_189)
        self.assertEqual(prepared["total_tokens"], 11_125)
    def test_dashboard_session_sums_fresh_tokens_without_summing_cached_prompts(self):
        import dashboard

        events = [
            {
                "request_id": "request-1",
                "session_id": "session-1",
                "requested_model": "gpt-5.6-luna",
                "finished_at": "2026-09-21T19:00:00+00:00",
                "usage": {
                    "input_tokens": 60_000,
                    "cached_input_tokens": 55_000,
                    "fresh_input_tokens": 5_000,
                    "output_tokens": 100,
                },
            },
            {
                "request_id": "request-2",
                "session_id": "session-1",
                "requested_model": "gpt-5.6-luna",
                "finished_at": "2026-09-21T19:01:00+00:00",
                "usage": {
                    "input_tokens": 62_000,
                    "cached_input_tokens": 61_000,
                    "fresh_input_tokens": 1_000,
                    "output_tokens": 200,
                },
            },
        ]

        usage = dashboard.collect_local_dashboard_usage(events)
        self.assertEqual(usage["recent_sessions"][0]["total_tokens"], 6_300)
        self.assertEqual(usage["month_rows"][0]["total_tokens"], 6_300)

    def test_cache_creation_is_part_of_fresh_input_but_not_double_billed(self):
        import util

        usage = sdk._extract_shutdown_usage({
            "tokenDetails": {
                "input": {"tokenCount": 10},
                "cache_read": {"tokenCount": 70},
                "cache_write": {"tokenCount": 20},
                "output": {"tokenCount": 0},
            },
        })
        # Total input contains direct input, cache reads, and cache writes.
        # Fresh input is total input less only cache reads.
        self.assertEqual(usage["input_tokens"], 100)
        self.assertEqual(usage["fresh_input_tokens"], 30)
        self.assertEqual(usage["cached_input_tokens"], 70)

        breakdown = util._usage_event_cost_breakdown("gpt-5.6-luna", usage)
        # 10 direct fresh tokens at $0.20/M, plus 20 cache writes at $0.25/M.
        self.assertAlmostEqual(breakdown["input_fresh"], 10 * 0.20 / 1_000_000)
        self.assertAlmostEqual(breakdown["cache_creation"], 20 * 0.25 / 1_000_000)

    def test_resume_delta_returns_only_new_user_segments(self):
        first = [{"role": "user", "content": "hello"}]
        segments = sdk._render_input_segments(first)
        seen = sdk._segment_fingerprints(segments)

        follow_up = first + [
            {"type": "message", "role": "assistant", "content": "hi there"},
            {"type": "function_call", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "output": "a.py"},
            {"role": "user", "content": "now what?"},
        ]
        segments2 = sdk._render_input_segments(follow_up)
        delta = sdk._resume_delta(segments2, sdk._segment_fingerprints(segments2), seen)

        # Only the new user turn: the session already holds its own reply and
        # the tool call/result it executed.
        self.assertEqual(delta, ["User: now what?"])

    def test_resume_delta_bails_out_when_history_diverges(self):
        segments = sdk._render_input_segments([{"role": "user", "content": "hello"}])
        stale = sdk._segment_fingerprints(
            sdk._render_input_segments([{"role": "user", "content": "different"}])
        )
        self.assertEqual(sdk._resume_delta(segments, sdk._segment_fingerprints(segments), stale), [])

        # Nothing new to send is also a bail-out.
        fresh = sdk._segment_fingerprints(segments)
        self.assertEqual(sdk._resume_delta(segments, fresh, fresh), [])
        # No watermark at all means a full replay.
        self.assertEqual(sdk._resume_delta(segments, fresh, []), [])

    def test_input_to_prompt_compaction_window_and_decoding(self):
        fake_enc = format_translation.encode_fake_compaction("Previous conversation summary")
        items = [
            {"type": "message", "role": "user", "content": "Old message 1"},
            {"type": "message", "role": "assistant", "content": "Old reply 1"},
            {"type": "compaction", "encrypted_content": fake_enc},
            {"type": "message", "role": "user", "content": "Current question"},
        ]
        prompt = sdk.input_to_prompt(items)
        self.assertNotIn("Old message 1", prompt)
        self.assertNotIn("Old reply 1", prompt)
        self.assertIn("[Compacted conversation summary]\nPrevious conversation summary", prompt)
        self.assertIn("User: Current question", prompt)

    def test_input_to_prompt_preserves_preamble_and_task_for_codex_compaction(self):
        fake_enc = format_translation.encode_fake_compaction("Investigation focused on RTSS limiter.")
        items = [
            {"type": "message", "role": "developer", "content": "<skills_instructions>\n## Skills\nAvailable skills...</skills_instructions>"},
            {"type": "message", "role": "user", "content": "<environment_context>\n  <cwd>/Users/chasepayne/sources/vibeshine</cwd>\n</environment_context>"},
            {"type": "message", "role": "user", "content": "Getting reports that the windows version frame limiter is broken"},
            {"type": "compaction", "encrypted_content": fake_enc},
        ]
        prompt = sdk.input_to_prompt(items)
        self.assertIn("Developer: <skills_instructions>", prompt)
        self.assertIn("User: <environment_context>", prompt)
        self.assertIn("User: Getting reports that the windows version frame limiter is broken", prompt)
        self.assertIn("Assistant: [Compacted conversation summary]\nInvestigation focused on RTSS limiter.", prompt)
        self.assertIn("User: Please continue and complete your response", prompt)

    def test_input_to_prompt_preserves_preamble_when_intermediate_turns_compacted(self):
        fake_enc = format_translation.encode_fake_compaction("Summary of earlier work")
        items = [
            {"type": "message", "role": "developer", "content": "<skills_instructions>skills</skills_instructions>"},
            {"type": "message", "role": "user", "content": "<environment_context><cwd>/repo</cwd></environment_context>"},
            {"type": "message", "role": "user", "content": "Old user turn"},
            {"type": "message", "role": "assistant", "content": "Old assistant turn"},
            {"type": "compaction", "encrypted_content": fake_enc},
            {"type": "message", "role": "user", "content": "New user follow-up"},
        ]
        prompt = sdk.input_to_prompt(items)
        self.assertIn("Developer: <skills_instructions>skills</skills_instructions>", prompt)
        self.assertIn("User: <environment_context><cwd>/repo</cwd></environment_context>", prompt)
        self.assertNotIn("Old user turn", prompt)
        self.assertNotIn("Old assistant turn", prompt)
        self.assertIn("Assistant: [Compacted conversation summary]\nSummary of earlier work", prompt)
        self.assertIn("User: New user follow-up", prompt)
        self.assertNotIn("Please continue and complete your response", prompt)

    def test_input_to_prompt_preserves_task_without_post_compaction_user_message(self):
        fake_enc = format_translation.encode_fake_compaction("Summary of ongoing work")
        items = [
            {"type": "message", "role": "developer", "content": "Developer instructions"},
            {"type": "message", "role": "user", "content": "Active task to solve"},
            {"type": "message", "role": "assistant", "content": "Initial assistant thought"},
            {"type": "compaction", "encrypted_content": fake_enc},
        ]
        prompt = sdk.input_to_prompt(items)
        self.assertIn("Developer: Developer instructions", prompt)
        self.assertIn("User: Active task to solve", prompt)
        self.assertNotIn("Initial assistant thought", prompt)
        self.assertIn("Assistant: [Compacted conversation summary]\nSummary of ongoing work", prompt)
        self.assertIn("User: Please continue and complete your response", prompt)

    def test_input_to_prompt_skips_subagent_notification_messages(self):
        items = [
            {"type": "message", "role": "user", "content": "<subagent_notification>\n{\"status\": \"completed\"}\n</subagent_notification>"},
            {"type": "message", "role": "user", "content": "Real user instruction"},
        ]
        prompt = sdk.input_to_prompt(items)
        self.assertNotIn("<subagent_notification>", prompt)
        self.assertIn("Real user instruction", prompt)

    def test_to_compaction_payload(self):
        outcome = sdk.TurnOutcome(
            text="Summary of earlier code work.",
            usage={
                "input_tokens": 500,
                "output_tokens": 100,
                "cached_input_tokens": 400,
                "cache_creation_input_tokens": 20,
                "reasoning_output_tokens": 15,
            },
        )
        payload = sdk.to_compaction_payload({"model": "gpt-5.6-luna"}, "sess-1", outcome, "resp-1")
        self.assertEqual(payload["id"], "resp-1")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["output_text"], "Summary of earlier code work.")
        self.assertEqual(len(payload["output"]), 1)
        self.assertEqual(payload["output"][0]["type"], "compaction")
        enc = payload["output"][0]["encrypted_content"]
        self.assertEqual(format_translation.decode_fake_compaction(enc), "Summary of earlier code work.")
        self.assertEqual(payload["usage"]["input_tokens"], 500)
        self.assertEqual(payload["usage"]["input_tokens_details"]["cached_tokens"], 400)
        self.assertEqual(payload["usage"]["input_tokens_details"]["cache_creation_input_tokens"], 20)
        self.assertEqual(payload["usage"]["output_tokens_details"]["reasoning_tokens"], 15)


    def test_responses_to_compaction_response(self):
        responses_payload = {
            "id": "resp-test",
            "model": "gpt-5.6-luna",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "This is the generated summary."}],
                }
            ],
            "usage": {"total_tokens": 42},
        }
        compact = format_translation.responses_to_compaction_response(responses_payload)
        self.assertEqual(compact["output_text"], "This is the generated summary.")
        self.assertEqual(compact["output"][0]["type"], "compaction")
        self.assertEqual(
            format_translation.decode_fake_compaction(compact["output"][0]["encrypted_content"]),
            "This is the generated summary.",
        )

    async def test_subagent_events_and_parent_tool_call_id_route_to_reasoning(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "subagent.started",
                SubagentStartedData(agent_description="Reviews code", agent_name="reviewer", agent_display_name="Code Reviewer", tool_call_id="call-sub"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="internal check", message_id="msg-sub", parent_tool_call_id="call-sub"),
            )
            session.emit(
                "subagent.completed",
                SubagentCompletedData(agent_name="reviewer", agent_display_name="Code Reviewer", tool_call_id="call-sub"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="final answer", message_id="msg-main", parent_tool_call_id=None),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
        self.assertEqual(outcome.text, "final answer")
        self.assertIn("Code Reviewer", outcome.reasoning)
        self.assertIn("internal check", outcome.reasoning)
        self.assertIn("completed", outcome.reasoning)

    async def test_stream_turn_routes_subagent_delta_to_reasoning_stream(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="subagent thought", message_id="msg-sub"),
                agent_id="subagent-1",
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="final output", message_id="msg-main", parent_tool_call_id=None),
            )
            session.emit("session.idle", SessionIdleData())

        events: list[tuple[str, dict]] = []
        async for chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test"},
            session,
            dispatch,
            sdk.ToolRegistration(),
        ):
            text = chunk.decode()
            for block in text.strip().split("\n\n"):
                if not block.strip():
                    continue
                lines = block.splitlines()
                ev_name = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", ""))
                events.append((ev_name, data))

        # Check that subagent delta was emitted as reasoning summary delta
        reasoning_deltas = [d.get("delta") for name, d in events if name == "response.reasoning_summary_text.delta"]
        self.assertIn("subagent thought", reasoning_deltas)

        # Check that main delta was emitted as output text delta
        text_deltas = [d.get("delta") for name, d in events if name == "response.output_text.delta"]
        self.assertIn("final output", text_deltas)

    async def test_agent_scoped_subagent_delta_routes_to_reasoning(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="agent thought", message_id="msg-sub"),
                agent_id="subagent-1",
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="final answer", message_id="msg-main"),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
        self.assertEqual(outcome.reasoning, "agent thought")
        self.assertEqual(outcome.text, "final answer")

    async def test_complete_reasoning_snapshot_finishes_streamed_deltas(self):
        expected = "Partial thought, completed."
        for snapshot_event in ("assistant.reasoning", "assistant.message"):
            with self.subTest(snapshot_event=snapshot_event):
                session = _FakeSession()

                async def dispatch():
                    session.emit(
                        "assistant.reasoning_delta",
                        AssistantReasoningDeltaData(delta_content="Partial thought", reasoning_id="r-1"),
                    )
                    if snapshot_event == "assistant.reasoning":
                        session.emit(
                            snapshot_event,
                            AssistantReasoningData(content=expected, reasoning_id="r-1"),
                        )
                        session.emit(
                            "assistant.message_delta",
                            AssistantMessageDeltaData(delta_content="answer", message_id="m-1"),
                        )
                    else:
                        session.emit(
                            snapshot_event,
                            AssistantMessageData(
                                content="answer", message_id="m-1", reasoning_text=expected,
                            ),
                        )
                    session.emit("session.idle", SessionIdleData())

                outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
                self.assertEqual(outcome.reasoning, expected)

                events = []
                async for chunk in sdk._stream_turn(
                    _ConnectedRequest(), {"model": "gpt-test"}, session, dispatch, sdk.ToolRegistration(),
                ):
                    for block in chunk.decode().strip().split("\n\n"):
                        if not block.strip():
                            continue
                        lines = block.splitlines()
                        events.append((
                            lines[0].removeprefix("event: "),
                            json.loads(lines[1].removeprefix("data: ")),
                        ))

                summary_parts = {}
                for name, data in events:
                    if name == "response.reasoning_summary_text.delta":
                        index = data["summary_index"]
                        summary_parts[index] = summary_parts.get(index, "") + data["delta"]
                summary = "\n\n".join(summary_parts[index] for index in sorted(summary_parts))
                self.assertEqual(summary, "**Thinking**\n\n" + expected)
                completed = next(
                    data["item"] for name, data in events
                    if name == "response.output_item.done" and data.get("item", {}).get("type") == "reasoning"
                )
                self.assertEqual(completed["summary"], [{"type": "summary_text", "text": summary}])

    async def test_terminal_message_reasoning_text_reaches_stream_and_payload(self):
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.message",
                AssistantMessageData(
                    content="final answer",
                    message_id="msg-main",
                    reasoning_text="terminal thought",
                ),
            )
            session.emit("session.idle", SessionIdleData())

        outcome = await sdk._wait_for_outcome(session, dispatch, sdk.ToolRegistration())
        self.assertEqual(outcome.reasoning, "terminal thought")
        self.assertEqual(outcome.text, "final answer")

        events: list[tuple[str, dict]] = []
        async for chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test"},
            session,
            dispatch,
            sdk.ToolRegistration(),
        ):
            text = chunk.decode()
            for block in text.strip().split("\n\n"):
                if not block.strip():
                    continue
                lines = block.splitlines()
                events.append(
                    (
                        lines[0].replace("event: ", "").strip(),
                        json.loads(lines[1].replace("data: ", "")),
                    )
                )

        reasoning_deltas = [
            data.get("delta")
            for name, data in events
            if name == "response.reasoning_summary_text.delta"
        ]
        text_deltas = [
            data.get("delta")
            for name, data in events
            if name == "response.output_text.delta"
        ]
        self.assertIn("terminal thought", reasoning_deltas)
        self.assertIn("final answer", text_deltas)

    async def test_intent_summary_and_live_reasoning_use_separate_channels(self):
        """Copilot's activity status must not be concatenated with reasoning deltas."""
        session = _FakeSession()

        async def dispatch():
            session.emit(
                "assistant.intent",
                AssistantIntentData(intent="Inspecting the stream protocol"),
            )
            session.emit(
                "assistant.reasoning_delta",
                AssistantReasoningDeltaData(
                    delta_content="The model is checking the event lifecycle.",
                    reasoning_id="r-1",
                ),
            )
            session.emit(
                "assistant.intent",
                AssistantIntentData(intent="Verifying the response envelope"),
            )
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="fixed", message_id="m-1"),
            )
            session.emit("session.idle", SessionIdleData())

        events: list[tuple[str, dict]] = []
        async for chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test", "client_metadata": {"client": "chatgpt"}},
            session,
            dispatch,
            sdk.ToolRegistration(),
        ):
            for block in chunk.decode().strip().split("\n\n"):
                if not block.strip():
                    continue
                lines = block.splitlines()
                events.append((
                    lines[0].removeprefix("event: "),
                    json.loads(lines[1].removeprefix("data: ")),
                ))

        summary_deltas = [
            data.get("delta")
            for name, data in events
            if name == "response.reasoning_summary_text.delta"
        ]
        live_reasoning_deltas = [
            data.get("delta")
            for name, data in events
            if name == "response.reasoning_text.delta"
        ]
        self.assertEqual(
            summary_deltas,
            ["**Inspecting the stream protocol**", "**Verifying the response envelope**"],
        )
        self.assertEqual(live_reasoning_deltas, ["The model is checking the event lifecycle."])
        self.assertNotIn("The model is checking the event lifecycle.", summary_deltas)
        self.assertTrue(any(name == "response.content_part.added" for name, _ in events))
        self.assertTrue(any(name == "response.reasoning_text.done" for name, _ in events))

        completed_reasoning = next(
            data["item"]
            for name, data in events
            if name == "response.output_item.done" and data.get("item", {}).get("type") == "reasoning"
        )
        self.assertIn("Inspecting the stream protocol", completed_reasoning["summary"][0]["text"])
        self.assertIn("Verifying the response envelope", completed_reasoning["summary"][0]["text"])
        self.assertIn("The model is checking the event lifecycle.", completed_reasoning["content"][0]["text"])
        self.assertNotIn("Inspecting the stream protocol", completed_reasoning["content"][0]["text"])

    async def test_handle_responses_sets_session_id_on_plan_and_triggers_finish(self):
        session = _FakeSession()
        session.session_id = "custom-sdk-session-id"

        async def fake_open(body, registration, **kwargs):
            async def dispatch():
                session.emit(
                    "assistant.message_delta",
                    AssistantMessageDeltaData(delta_content="done", message_id="msg-1"),
                )
                session.emit("session.idle", SessionIdleData())
            return session, dispatch

        finished_events = []
        def finish_callback(plan, status_code, **kwargs):
            finished_events.append((plan, status_code, kwargs))

        plan = SimpleNamespace(usage_event={"request_id": "req-1"})

        with patch.object(sdk, "_open_session", side_effect=fake_open), \
             patch.object(sdk, "_delete_owned_session") as mock_delete:
            resp = await sdk.handle_responses(
                _ConnectedRequest(),
                {"input": "test"},
                plan=plan,
                finish_usage_callback=finish_callback,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(plan.usage_event.get("session_id"), "custom-sdk-session-id")
            self.assertEqual(plan.usage_event.get("session_id_origin"), "copilot_sdk")
            self.assertEqual(len(finished_events), 1)
            self.assertEqual(finished_events[0][1], 200)
            # Verify session was NOT deleted
            mock_delete.assert_not_called()

    async def test_stream_records_finished_turn_before_cancelled_disconnect(self):
        class _CancelledDisconnectSession(_FakeSession):
            async def disconnect(self):
                raise asyncio.CancelledError

        session = _CancelledDisconnectSession()

        async def dispatch():
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="done", message_id="msg-1"),
            )
            session.emit("session.idle", SessionIdleData())

        finished_events = []
        async for _chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test"},
            session,
            dispatch,
            sdk.ToolRegistration(),
            plan=SimpleNamespace(),
            finish_usage_callback=lambda plan, status, **kwargs: finished_events.append(
                (status, kwargs)
            ),
        ):
            pass

        self.assertEqual(len(finished_events), 1)
        self.assertEqual(finished_events[0][0], 200)

    def test_scan_session_state(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            sess_dir = os.path.join(temp_dir, "session-state", "test-sess-1")
            os.makedirs(sess_dir, exist_ok=True)
            events_file = os.path.join(sess_dir, "events.jsonl")
            with open(events_file, "w") as f:
                f.write(json.dumps({"type": "session.start", "timestamp": "2026-09-02T12:00:00Z", "data": {"selectedModel": "gpt-5.6-luna", "startTime": "2026-09-02T12:00:00Z"}}) + "\n")
                f.write(json.dumps({"type": "assistant.message", "timestamp": "2026-09-02T12:00:05Z", "data": {"model": "gpt-5.6-luna", "outputTokens": 100}}) + "\n")
                f.write(json.dumps({
                    "type": "session.shutdown",
                    "timestamp": "2026-09-02T12:00:10Z",
                    "data": {
                        "totalApiDurationMs": 5000,
                        "tokenDetails": {
                            "input": {"tokenCount": 50},
                            "cache_read": {"tokenCount": 200},
                            "output": {"tokenCount": 100},
                        },
                        "modelMetrics": {
                            "gpt-5.6-luna": {
                                "usage": {"reasoningTokens": 20},
                            }
                        }
                    }
                }) + "\n")

            recorded = []
            with patch.object(sdk, "_SDK_STATE_DIR", temp_dir), \
                 patch.object(sdk, "_SESSION_STATE_DIR", os.path.join(temp_dir, "session-state")), \
                 patch.object(sdk, "_INGEST_CURSOR_FILE", os.path.join(temp_dir, "session-cursor.json")):
                count = sdk.scan_session_state(recorded.append)
                self.assertEqual(count, 1)
                self.assertEqual(len(recorded), 1)
                ev = recorded[0]
                self.assertEqual(ev["session_id"], "test-sess-1")
                self.assertEqual(ev["requested_model"], "gpt-5.6-luna")
                self.assertEqual(ev["duration_ms"], 5000)
                self.assertEqual(ev["usage"]["input_tokens"], 250)
                self.assertEqual(ev["usage"]["cached_input_tokens"], 200)
                self.assertEqual(ev["usage"]["fresh_input_tokens"], 50)
                self.assertEqual(ev["usage"]["output_tokens"], 100)
                self.assertEqual(ev["usage"]["reasoning_output_tokens"], 20)

                # Re-scan should skip due to cursor
                count_again = sdk.scan_session_state(recorded.append)
                self.assertEqual(count_again, 0)
                self.assertEqual(len(recorded), 1)

    def test_scan_session_state_multi_turn(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            sess_dir = os.path.join(temp_dir, "session-state", "test-multi-turn")
            os.makedirs(sess_dir, exist_ok=True)
            events_file = os.path.join(sess_dir, "events.jsonl")
            with open(events_file, "w") as f:
                f.write(json.dumps({"type": "session.start", "timestamp": "2026-09-02T12:00:00Z", "data": {"selectedModel": "gpt-5.6-luna"}}) + "\n")
                # Turn 1
                f.write(json.dumps({"type": "assistant.turn_start", "timestamp": "2026-09-02T12:00:01Z", "data": {"turnId": "0", "interactionId": "turn-1"}}) + "\n")
                f.write(json.dumps({"type": "assistant.message", "timestamp": "2026-09-02T12:00:05Z", "data": {"model": "gpt-5.6-luna", "outputTokens": 100}}) + "\n")
                f.write(json.dumps({
                    "type": "session.shutdown",
                    "timestamp": "2026-09-02T12:00:06Z",
                    "data": {
                        "totalApiDurationMs": 5000,
                        "tokenDetails": {"input": {"tokenCount": 50}, "cache_read": {"tokenCount": 200}, "cache_write": {"tokenCount": 0}, "output": {"tokenCount": 100}},
                        "modelMetrics": {"gpt-5.6-luna": {"usage": {"reasoningTokens": 20}}}
                    }
                }) + "\n")
                # Turn 2
                f.write(json.dumps({"type": "assistant.turn_start", "timestamp": "2026-09-02T12:00:07Z", "data": {"turnId": "0", "interactionId": "turn-2"}}) + "\n")
                f.write(json.dumps({"type": "assistant.message", "timestamp": "2026-09-02T12:00:10Z", "data": {"model": "gpt-5.6-luna", "outputTokens": 50}}) + "\n")
                f.write(json.dumps({
                    "type": "session.shutdown",
                    "timestamp": "2026-09-02T12:00:11Z",
                    "data": {
                        "totalApiDurationMs": 8000,
                        "tokenDetails": {"input": {"tokenCount": 60}, "cache_read": {"tokenCount": 500}, "cache_write": {"tokenCount": 0}, "output": {"tokenCount": 150}},
                        "modelMetrics": {"gpt-5.6-luna": {"usage": {"reasoningTokens": 30}}}
                    }
                }) + "\n")

            recorded = []
            with patch.object(sdk, "_SDK_STATE_DIR", temp_dir), \
                 patch.object(sdk, "_SESSION_STATE_DIR", os.path.join(temp_dir, "session-state")), \
                 patch.object(sdk, "_INGEST_CURSOR_FILE", os.path.join(temp_dir, "session-cursor.json")):
                count = sdk.scan_session_state(recorded.append)
                self.assertEqual(count, 2)
                self.assertEqual(len(recorded), 2)

                # Check Turn 1
                t1 = recorded[0]
                self.assertEqual(t1["request_id"], "copilot-sdk:test-multi-turn:turn-1")
                self.assertEqual(t1["duration_ms"], 5000)
                self.assertEqual(t1["usage"]["input_tokens"], 250)
                self.assertEqual(t1["usage"]["output_tokens"], 100)
                self.assertEqual(t1["usage"]["cached_input_tokens"], 200)
                self.assertEqual(t1["usage"]["fresh_input_tokens"], 50)

                # Check Turn 2 (deltas!)
                t2 = recorded[1]
                self.assertEqual(t2["request_id"], "copilot-sdk:test-multi-turn:turn-2")
                self.assertEqual(t2["duration_ms"], 3000)  # 8000 - 5000
                self.assertEqual(t2["usage"]["input_tokens"], 310)  # 560 - 250
                self.assertEqual(t2["usage"]["output_tokens"], 50)  # 150 - 100
                self.assertEqual(t2["usage"]["cached_input_tokens"], 300)  # 500 - 200
                self.assertEqual(t2["usage"]["fresh_input_tokens"], 10)  # 60 - 50
                self.assertEqual(t2["usage"]["reasoning_output_tokens"], 10)  # 30 - 20

    def test_scan_session_state_skips_sessions_owned_by_request_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            sess_dir = os.path.join(temp_dir, "session-state", "owned-session")
            os.makedirs(sess_dir, exist_ok=True)
            with open(os.path.join(sess_dir, "events.jsonl"), "w") as f:
                f.write(json.dumps({
                    "type": "assistant.turn_start",
                    "timestamp": "2026-09-02T12:00:01Z",
                    "data": {"interactionId": "turn-1"},
                }) + "\n")
                f.write(json.dumps({
                    "type": "session.shutdown",
                    "timestamp": "2026-09-02T12:00:02Z",
                    "data": {"modelMetrics": {"model": {"usage": {"inputTokens": 100}}}},
                }) + "\n")

            recorded = []
            with patch.object(sdk, "_SDK_STATE_DIR", temp_dir), \
                 patch.object(sdk, "_SESSION_STATE_DIR", os.path.join(temp_dir, "session-state")), \
                 patch.object(sdk, "_INGEST_CURSOR_FILE", os.path.join(temp_dir, "session-cursor.json")), \
                 patch.object(sdk, "_owns_session", return_value=True):
                self.assertEqual(sdk.scan_session_state(recorded.append), 0)
            self.assertEqual(recorded, [])

    async def test_stream_turn_emits_keepalive_comments_on_timeout(self):
        session = _FakeSession()

        async def dispatch():
            # Delay emitting an event to trigger keepalive
            await asyncio.sleep(0.05)
            session.emit(
                "assistant.message_delta",
                AssistantMessageDeltaData(delta_content="delayed message", message_id="msg-1"),
            )
            session.emit("session.idle", SessionIdleData())

        chunks: list[bytes] = []
        with patch.object(sdk, "_KEEPALIVE_INTERVAL_SECONDS", 0.01), \
             patch.object(sdk, "_TURN_TIMEOUT_SECONDS", 1.0):
            async for chunk in sdk._stream_turn(
                _ConnectedRequest(),
                {"model": "gpt-test"},
                session,
                dispatch,
                sdk.ToolRegistration(),
            ):
                chunks.append(chunk)

        # Verify that at least one keep-alive comment chunk was yielded
        self.assertIn(b": keep-alive\n\n", chunks)
        all_text = b"".join(chunks).decode()
        self.assertIn("delayed message", all_text)

    async def test_stream_turn_surfaces_dispatch_errors_without_waiting_for_turn_timeout(self):
        session = _FakeSession()
        diagnostics = {}
        finished = []

        async def dispatch():
            await asyncio.sleep(0.02)
            raise RuntimeError("model request failed")

        with patch.object(sdk, "_TURN_TIMEOUT_SECONDS", 0.5), \
             patch.object(sdk, "_client", None), \
             patch.object(sdk, "_interrupted_turns", set()) as recovery_tasks, \
             patch.object(sdk, "_KEEPALIVE_INTERVAL_SECONDS", 0.005):
            chunks = [
                chunk
                async for chunk in sdk._stream_turn(
                    _ConnectedRequest(),
                    {"model": "gpt-test"},
                    session,
                    dispatch,
                    sdk.ToolRegistration(),
                    plan=SimpleNamespace(),
                    finish_usage_callback=lambda _plan, status, **_kwargs: finished.append(status),
                    diagnostics=diagnostics,
                )
            ]
            if recovery_tasks:
                await asyncio.gather(*list(recovery_tasks), return_exceptions=True)

        failed_event = next(chunk for chunk in chunks if b"event: response.failed" in chunk)
        payload = json.loads(failed_event.split(b"data: ", 1)[1])
        self.assertIn(b": keep-alive\n\n", chunks)
        self.assertEqual(payload["response"]["error"]["message"], "model request failed")
        self.assertEqual(diagnostics["error"], "model request failed")
        self.assertEqual(finished, [500])

    async def test_stream_turn_fails_and_releases_session_when_sdk_makes_no_progress(self):
        disconnect_started = asyncio.Event()
        disconnect_cancelled = asyncio.Event()
        abort_started = asyncio.Event()
        abort_cancelled = asyncio.Event()

        class _HangingDisconnectSession(_FakeSession):
            async def disconnect(self):
                disconnect_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    disconnect_cancelled.set()
                    raise

            async def abort(self):
                abort_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    abort_cancelled.set()
                    raise

        session = _HangingDisconnectSession()
        diagnostics = {}
        finished = []
        replacement = _FakeSession()
        replacement.session_id = "session-rebuilt"
        replacement.send = AsyncMock()
        client = SimpleNamespace(
            delete_session=AsyncMock(),
            create_session=AsyncMock(return_value=replacement),
            resume_session=AsyncMock(return_value=_FakeSession()),
        )

        async def dispatch():
            await asyncio.Event().wait()

        with patch.object(sdk, "_live_sessions", {}), \
             patch.object(sdk, "_client", client), \
             patch.object(sdk, "_interrupted_turns", set()) as recovery_tasks:
            await sdk._track_live_session(session)
            sdk._remember_session(session.session_id)
            prior_input = [{"role": "user", "content": "prior-input"}]
            failed_input = [*prior_input, {"role": "user", "content": "failed-input"}]
            sdk._remember_session_alias(
                "thread-stalled",
                session.session_id,
                sdk._segment_fingerprints(sdk._render_input_segments(prior_input)),
            )
            sdk._pending_alias_watermark[session.session_id] = (
                "thread-stalled",
                sdk._segment_fingerprints(sdk._render_input_segments(failed_input)),
            )
            with patch.object(sdk, "_SDK_STREAM_PROGRESS_TIMEOUT_SECONDS", 0.02), \
                 patch.object(sdk, "_KEEPALIVE_INTERVAL_SECONDS", 0.005), \
                 patch.object(sdk, "_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS", 0.02), \
                 patch.object(sdk, "_ABORT_REQUEST_TIMEOUT_SECONDS", 0.02), \
                 patch.object(sdk, "_FAILED_SESSION_DELETE_TIMEOUT_SECONDS", 0.02):
                chunks = [
                    chunk
                    async for chunk in sdk._stream_turn(
                        _ConnectedRequest(),
                        {"model": "gpt-test"},
                        session,
                        dispatch,
                        sdk.ToolRegistration(),
                        plan=SimpleNamespace(),
                        finish_usage_callback=lambda _plan, status, **_kwargs: finished.append(status),
                        diagnostics=diagnostics,
                    )
                ]
                if recovery_tasks:
                    await asyncio.gather(*list(recovery_tasks), return_exceptions=True)

            failed_event = next(chunk for chunk in chunks if b"event: response.failed" in chunk)
            payload = json.loads(failed_event.split(b"data: ", 1)[1])
            self.assertEqual(payload["response"]["error"]["code"], "upstream_timeout")
            self.assertIn("Timed out waiting for Copilot SDK progress", diagnostics["error"])
            self.assertEqual(finished, [500])
            self.assertNotIn(session.session_id, sdk._live_sessions)
            self.assertTrue(disconnect_started.is_set())
            self.assertTrue(disconnect_cancelled.is_set())
            self.assertTrue(abort_started.is_set())
            self.assertTrue(abort_cancelled.is_set())
            client.delete_session.assert_awaited_once_with(session.session_id)
            self.assertFalse(sdk._owns_session(session.session_id))
            self.assertIsNone(sdk._session_for_alias("thread-stalled"))
            self.assertEqual(diagnostics["session_recovery"], "session_retired")

            next_diagnostics = {}
            next_body = {
                "session_id": "thread-stalled",
                "input": [*failed_input, {"role": "user", "content": "continue"}],
            }
            with patch.object(sdk, "_get_client", AsyncMock(return_value=client)):
                next_session, next_dispatch = await sdk._open_session(
                    next_body,
                    sdk.ToolRegistration(),
                    diagnostics=next_diagnostics,
                )
                await next_dispatch()
            self.assertIs(next_session, replacement)
            self.assertEqual(next_diagnostics["operation"], "create")
            client.create_session.assert_awaited_once()
            client.resume_session.assert_not_awaited()

    async def test_stream_timeout_aborts_and_reuses_a_session_that_reaches_idle(self):
        class _RecoverableSession(_FakeSession):
            async def abort(self):
                self.aborted = True
                self.emit("session.idle", SessionIdleData())

        session = _RecoverableSession()
        session.session_id = "session-recovered"
        diagnostics = {}
        finished = []
        client = SimpleNamespace(delete_session=AsyncMock())

        async def dispatch():
            return None

        with patch.object(sdk, "_live_sessions", {}), \
             patch.object(sdk, "_client", client), \
             patch.object(sdk, "_interrupted_turns", set()) as recovery_tasks:
            entry = await sdk._track_live_session(session, fingerprints=["prior-input"])
            sdk._remember_session(session.session_id)
            sdk._pending_alias_watermark[session.session_id] = (
                "thread-recovered",
                ["current-input"],
            )
            with patch.object(sdk, "_SDK_STREAM_PROGRESS_TIMEOUT_SECONDS", 0.02), \
                 patch.object(sdk, "_KEEPALIVE_INTERVAL_SECONDS", 0.005), \
                 patch.object(sdk, "_ABORT_SETTLE_SECONDS", 0.02), \
                 patch.object(sdk, "_ABORT_REQUEST_TIMEOUT_SECONDS", 0.02):
                chunks = [
                    chunk
                    async for chunk in sdk._stream_turn(
                        _ConnectedRequest(),
                        {"model": "gpt-test"},
                        session,
                        dispatch,
                        sdk.ToolRegistration(),
                        plan=SimpleNamespace(),
                        finish_usage_callback=lambda _plan, status, **_kwargs: finished.append(status),
                        diagnostics=diagnostics,
                    )
                ]
                if recovery_tasks:
                    await asyncio.gather(*list(recovery_tasks), return_exceptions=True)

            self.assertTrue(any(b"event: response.failed" in chunk for chunk in chunks))
            self.assertEqual(finished, [500])
            self.assertTrue(session.aborted)
            self.assertFalse(session.disconnected)
            self.assertIs(sdk._live_sessions[session.session_id], entry)
            self.assertFalse(entry.in_use)
            self.assertEqual(
                sdk._session_for_alias("thread-recovered"),
                (session.session_id, ["current-input"]),
            )
            self.assertEqual(diagnostics["session_recovery"], "aborted_and_reused")
            client.delete_session.assert_not_awaited()
            if entry.reaper is not None:
                entry.reaper.cancel()
                await asyncio.gather(entry.reaper, return_exceptions=True)

    async def test_stream_disconnect_is_traced_as_client_cancellation(self):
        class _DisconnectedRequest:
            async def is_disconnected(self):
                return True

        session = _FakeSession()
        finished = []

        async def dispatch():
            await asyncio.Event().wait()

        with patch.object(sdk, "_live_sessions", {}), patch.object(sdk, "_interrupted_turns", set()) as tasks:
            chunks = [
                chunk
                async for chunk in sdk._stream_turn(
                    _DisconnectedRequest(),
                    {"model": "gpt-test"},
                    session,
                    dispatch,
                    sdk.ToolRegistration(),
                    plan=SimpleNamespace(),
                    finish_usage_callback=lambda _plan, status, **_kwargs: finished.append(status),
                )
            ]
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        self.assertTrue(any(b"event: response.in_progress" in chunk for chunk in chunks))
        self.assertEqual(finished, [499])

    async def test_stream_turn_captures_usage_from_session_shutdown(self):
        session = _FakeSession()
        session.session_id = "test-shutdown-usage"

        async def dispatch():
            session.emit(
                "assistant.message",
                AssistantMessageData(content="Hello world", message_id="msg-1"),
            )
            # Emit session.shutdown with token details
            fake_shutdown = {
                "totalApiDurationMs": 1500,
                "tokenDetails": {
                    "input": {"tokenCount": 25},
                    "cache_read": {"tokenCount": 100},
                    "cache_write": {"tokenCount": 0},
                    "output": {"tokenCount": 15},
                },
                "modelMetrics": {
                    "gpt-test": {
                        "usage": {"reasoningTokens": 5},
                    }
                }
            }
            session.emit("session.shutdown", fake_shutdown)
            session.emit("session.idle", SessionIdleData())

        recorded_usage = []
        def fake_finish(plan, status_code, **kwargs):
            recorded_usage.append(kwargs.get("usage"))

        chunks = []
        plan = unittest.mock.MagicMock()
        async for chunk in sdk._stream_turn(
            _ConnectedRequest(),
            {"model": "gpt-test"},
            session,
            dispatch,
            sdk.ToolRegistration(),
            plan=plan,
            finish_usage_callback=fake_finish,
        ):
            chunks.append(chunk)

        self.assertEqual(len(recorded_usage), 1)
        u = recorded_usage[0]
        self.assertEqual(u["input_tokens"], 125)
        self.assertEqual(u["output_tokens"], 15)
        self.assertEqual(u["cached_input_tokens"], 100)
        self.assertEqual(u["fresh_input_tokens"], 25)
        self.assertEqual(u["reasoning_output_tokens"], 5)
        self.assertEqual(u["input_tokens_details"]["cached_tokens"], 100)
        self.assertEqual(u["output_tokens_details"]["reasoning_tokens"], 5)



class CopilotSdkCompactionContinuityTests(unittest.IsolatedAsyncioTestCase):
    """A client-side compaction must not cost the thread its SDK session."""

    def setUp(self):
        self._sdk_state = _IsolatedSdkState()
        self._sdk_state.__enter__()
        self.addCleanup(self._sdk_state.__exit__, None, None, None)
        sdk._live_sessions.clear()
        self.addCleanup(sdk._live_sessions.clear)
        self.addAsyncCleanup(sdk._evict_all_live_sessions)

    @staticmethod
    def _compaction_item(summary="Summary of the earlier work"):
        return {
            "type": "compaction",
            "encrypted_content": format_translation.encode_fake_compaction(summary),
        }

    @staticmethod
    def _tool_pair(call_id):
        return [
            {"type": "function_call", "call_id": call_id, "name": "bash", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": call_id, "output": "file1.txt"},
        ]

    def test_post_compaction_nudge_is_not_part_of_the_resume_watermark(self):
        call_id = sdk._encode_call_id("sdk-sess-1", "req-1", tool_name="bash", tool_type="function")
        tool_turn = [{"role": "user", "content": "hi"}, self._compaction_item(), *self._tool_pair(call_id)]
        segments = sdk._render_input_segments(tool_turn)
        self.assertEqual(segments[-1][0], sdk._SEGMENT_SYNTHETIC)
        self.assertEqual(sdk.input_to_prompt(tool_turn).split("\n\n")[-1], sdk._CONTINUE_AFTER_COMPACTION_PROMPT)
        seen = sdk._segment_fingerprints(segments)
        self.assertEqual(len(seen), len(segments) - 1)

        # The first real user message after the compaction used to diverge
        # from the watermark (the nudge sat where the tool echo now is) and
        # replay the whole post-compaction window into a fresh session.
        next_turn = [
            *tool_turn,
            {"type": "message", "role": "assistant", "content": "done"},
            {"role": "user", "content": "next"},
        ]
        next_segments = sdk._render_input_segments(next_turn)
        delta = sdk._resume_delta(next_segments, sdk._segment_fingerprints(next_segments), seen)
        self.assertEqual(delta, ["User: next"])

    def test_compaction_resume_delta_reuses_the_session_that_wrote_the_summary(self):
        compact_turn = [
            {"role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "working"},
            {"role": "user", "content": format_translation.COMPACTION_SUMMARY_PROMPT},
        ]
        seen = sdk._segment_fingerprints(sdk._render_input_segments(compact_turn))
        self.assertEqual(seen[-1], sdk._SUMMARY_REQUEST_FINGERPRINT)

        after = [{"role": "user", "content": "hi"}, self._compaction_item()]
        segments = sdk._render_input_segments(after)
        fingerprints = sdk._segment_fingerprints(segments)
        self.assertEqual(sdk._resume_delta(segments, fingerprints, seen), [])
        self.assertEqual(
            sdk._compaction_resume_delta(segments, fingerprints, seen),
            [sdk._CONTINUE_AFTER_COMPACTION_PROMPT],
        )

        with_message = [*after, {"role": "user", "content": "what now?"}]
        segments = sdk._render_input_segments(with_message)
        self.assertEqual(
            sdk._compaction_resume_delta(segments, sdk._segment_fingerprints(segments), seen),
            ["User: what now?"],
        )

        # A changed preamble or a session that did not write a summary falls back.
        diverged = [{"role": "user", "content": "different"}, self._compaction_item()]
        segments = sdk._render_input_segments(diverged)
        self.assertEqual(sdk._compaction_resume_delta(segments, sdk._segment_fingerprints(segments), seen), [])
        segments = sdk._render_input_segments(after)
        self.assertEqual(sdk._compaction_resume_delta(segments, sdk._segment_fingerprints(segments), seen[:-1]), [])

    async def test_open_session_resumes_across_a_client_compaction(self):
        created, resumed, sent = [], [], []

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id

            async def send(self, prompt):
                sent.append(prompt)

        class _Client:
            async def create_session(self, **options):
                created.append(options)
                return _Session("sdk-session-1")

            async def resume_session(self, session_id, **options):
                resumed.append(session_id)
                return _Session(session_id)

        async def turn(body):
            with patch.object(sdk, "_get_client", return_value=_Client()):
                session, dispatch = await sdk._open_session(body, sdk.ToolRegistration())
                await dispatch()
            sdk._commit_alias_watermark(session.session_id, success=True)
            await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
            return session

        history = [
            {"role": "user", "content": "hello"},
            {"type": "message", "role": "assistant", "content": "hi"},
        ]
        await turn({"input": history[:1], "session_id": "thread-A"})
        compact_body = format_translation.build_fake_compaction_request(
            {"input": history, "session_id": "thread-A"}
        )
        compact_body["session_id"] = "thread-A"
        await turn(compact_body)
        self.assertEqual(resumed, [])
        self.assertTrue(sent[-1].startswith("User: Please create a detailed summary"))

        after = {"input": [history[0], self._compaction_item()], "session_id": "thread-A"}
        session = await turn(after)
        self.assertEqual(session.session_id, "sdk-session-1")
        self.assertEqual(resumed, [])
        self.assertEqual(len(created), 1)
        self.assertEqual(sent[-1], sdk._CONTINUE_AFTER_COMPACTION_PROMPT)

    async def test_compaction_turn_keeps_the_live_session_and_its_tools(self):
        # Unregistering the tools for the summary turn used to reconfigure the
        # session: it was evicted, resumed from disk and its summary request
        # missed the cache for the whole context.
        created, resumed = [], []

        class _Session(_FakeSession):
            def __init__(self):
                super().__init__()
                self.session_id = "sdk-session-1"

            async def send(self, prompt):
                pass

        class _Client:
            async def create_session(self, **options):
                created.append(options)
                return _Session()

            async def resume_session(self, session_id, **options):
                resumed.append(options)
                return _Session()

        tools = [{"type": "function", "name": "inspect", "parameters": {"type": "object", "properties": {}}}]
        history = [
            {"role": "user", "content": "hello"},
            {"type": "message", "role": "assistant", "content": "hi"},
        ]

        async def turn(body):
            with patch.object(sdk, "_get_client", return_value=_Client()):
                session, dispatch = await sdk._open_session(body, sdk.build_tool_registration(body))
                await dispatch()
            sdk._commit_alias_watermark(session.session_id, success=True)
            await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
            return session

        base = {"session_id": "thread-A", "tools": tools, "tool_choice": "auto"}
        first = await turn({**base, "input": history[:1]})
        compact = await turn(format_translation.build_fake_compaction_request({**base, "input": history}))
        self.assertIs(compact, first)
        self.assertEqual(resumed, [])
        self.assertEqual(len(created), 1)
        self.assertEqual([tool.name for tool in created[0]["tools"]], ["inspect"])

    async def test_tool_call_turn_keeps_the_session_connected_for_its_continuation(self):
        handled, resumed = [], []

        class _RpcTools:
            async def handle_pending_tool_call(self, req):
                handled.append(req)
                return SimpleNamespace(success=True)

        class _Rpc:
            tools = _RpcTools()

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id
                self.rpc = _Rpc()
                self.sent = []

            async def send(self, prompt):
                self.sent.append(prompt)

        class _Client:
            async def create_session(self, **options):
                return _Session("sdk-sess-live")

            async def resume_session(self, session_id, **options):
                resumed.append(session_id)
                return _Session(session_id)

        with patch.object(sdk, "_get_client", return_value=_Client()):
            session, dispatch = await sdk._open_session(
                {"input": [{"role": "user", "content": "run ls"}], "session_id": "thread-L"},
                sdk.ToolRegistration(),
            )
            await dispatch()
            outcome = sdk.TurnOutcome()
            outcome.calls.append(sdk.ToolCall("req-1", "bash", "function", {"cmd": "ls"}))
            await sdk._release_session(session, outcome, completed=True)
            self.assertFalse(session.disconnected)
            self.assertIn("sdk-sess-live", sdk._live_sessions)

            call_id = sdk._encode_call_id("sdk-sess-live", "req-1", tool_name="bash", tool_type="function")
            continued, dispatch = await sdk._open_session(
                {
                    "input": [{"role": "user", "content": "run ls"}, *self._tool_pair(call_id)],
                    "session_id": "thread-L",
                },
                sdk.ToolRegistration(),
            )
            await dispatch()
        self.assertIs(continued, session)
        self.assertEqual(resumed, [])
        self.assertEqual([req.request_id for req in handled], ["req-1"])

        # A final answer must also retain the live reasoning history.
        await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
        self.assertFalse(session.disconnected)
        self.assertIn("sdk-sess-live", sdk._live_sessions)

    async def test_new_user_message_aborts_pending_work_without_disk_resume(self):
        resumed = []

        class _Session(_FakeSession):
            def __init__(self, session_id):
                super().__init__()
                self.session_id = session_id

            async def send(self, prompt):
                pass

            async def abort(self):
                self.aborted = True
                self.emit("session.idle", SessionIdleData())

        class _Client:
            async def create_session(self, **options):
                return _Session("sdk-sess-parked")

            async def resume_session(self, session_id, **options):
                resumed.append(options.get("continue_pending_work"))
                return _Session(session_id)

        first = {"input": [{"role": "user", "content": "run ls"}], "session_id": "thread-P"}
        with patch.object(sdk, "_get_client", return_value=_Client()):
            session, dispatch = await sdk._open_session(first, sdk.ToolRegistration())
            await dispatch()
            sdk._commit_alias_watermark(session.session_id, success=True)
            outcome = sdk.TurnOutcome()
            outcome.calls.append(sdk.ToolCall("req-1", "bash", "function", {}))
            await sdk._release_session(session, outcome, completed=True)

            follow_up = {
                "input": [
                    {"role": "user", "content": "run ls"},
                    {"type": "message", "role": "assistant", "content": "ok"},
                    {"role": "user", "content": "never mind"},
                ],
                "session_id": "thread-P",
            }
            diagnostics = {}
            replacement, _ = await sdk._open_session(
                follow_up, sdk.ToolRegistration(), diagnostics=diagnostics,
            )
        self.assertTrue(session.aborted)
        self.assertFalse(session.disconnected)
        self.assertIs(replacement, session)
        self.assertEqual(resumed, [])
        self.assertEqual(diagnostics["operation"], "reuse_live_after_abort")
        self.assertFalse(sdk._live_sessions[session.session_id].pending_calls)

    async def test_pending_abort_without_idle_falls_back_to_disk_resume(self):
        session = _FakeSession()
        options = {"model": "gpt-6.1-sol"}
        entry = await sdk._track_live_session(session, options=options)
        outcome = sdk.TurnOutcome()
        outcome.calls.append(sdk.ToolCall("req-1", "inspect", "function", {}))
        await sdk._release_session(session, outcome, completed=True)
        diagnostics = {}
        with patch.object(sdk, "_ABORT_SETTLE_SECONDS", 0.01):
            reused = await sdk._reuse_live_session(
                session.session_id, allow_pending=False, options=options, diagnostics=diagnostics,
            )
        self.assertIsNone(reused)
        self.assertTrue(session.aborted)
        self.assertTrue(session.disconnected)
        self.assertNotIn(session.session_id, sdk._live_sessions)
        self.assertTrue(entry.settling.done())
        self.assertEqual(diagnostics["reuse_miss"], "pending_abort_failed")

    async def test_cancelled_follow_up_leaves_pending_abort_cleanup_running(self):
        started, finish_abort = asyncio.Event(), asyncio.Event()

        class _Session(_FakeSession):
            async def abort(self):
                self.aborted = True
                started.set()
                await finish_abort.wait()
                self.emit("session.idle", SessionIdleData())

        session = _Session()
        options = {"model": "gpt-6.1-sol"}
        entry = await sdk._track_live_session(session, options=options)
        outcome = sdk.TurnOutcome()
        outcome.calls.append(sdk.ToolCall("req-1", "inspect", "function", {}))
        await sdk._release_session(session, outcome, completed=True)
        follow_up = asyncio.create_task(sdk._reuse_live_session(
            session.session_id, allow_pending=False, options=options,
        ))
        await asyncio.wait_for(started.wait(), 1)
        settling = entry.settling
        follow_up.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await follow_up
        self.assertFalse(settling.cancelled())
        finish_abort.set()
        await asyncio.wait_for(settling, 1)
        self.assertFalse(entry.in_use)
        self.assertFalse(entry.pending_calls)
        self.assertFalse(session.disconnected)

    async def test_release_keeps_completed_compaction_alive_until_idle_timeout(self):
        session = _FakeSession()
        entry = await sdk._track_live_session(session)
        session.emit("session.compaction_start", SimpleNamespace())
        await asyncio.sleep(0)
        self.assertTrue(entry.compaction_in_flight)

        await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
        await asyncio.sleep(0)
        self.assertFalse(session.disconnected)
        self.assertIsNotNone(entry.reaper)

        with patch.object(sdk, "_LIVE_SESSION_IDLE_SECONDS", 0.02):
            session.emit("session.compaction_complete", SimpleNamespace())
            await asyncio.sleep(0)
            self.assertFalse(session.disconnected)
            await asyncio.wait_for(entry.reaper, 1)
        self.assertTrue(session.disconnected)
        self.assertNotIn(session.session_id, sdk._live_sessions)

    async def test_failed_or_aborted_turns_disconnect_immediately(self):
        session = _FakeSession()
        await sdk._track_live_session(session)
        outcome = sdk.TurnOutcome()
        outcome.calls.append(sdk.ToolCall("req-1", "bash", "function", {}))
        await sdk._release_session(session, outcome, completed=False)
        self.assertTrue(session.disconnected)
        self.assertEqual(sdk._live_sessions, {})

    async def test_client_replacement_clears_retained_runtime_sessions(self):
        session = _FakeSession()
        await sdk._track_live_session(session)
        await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
        old_client = SimpleNamespace(stop=AsyncMock())
        new_client = SimpleNamespace(start=AsyncMock())
        with patch.object(sdk, "_client", old_client), \
             patch.object(sdk, "_client_token", "old-synthetic-token"), \
             patch.object(sdk, "_client_lock", None), \
             patch.object(sdk, "_client_pruned", True), \
             patch.object(sdk.auth, "load_access_token", return_value="new-synthetic-token"), \
             patch.object(sdk, "CopilotClient", return_value=new_client):
            self.assertIs(await sdk._get_client(), new_client)
        self.assertTrue(session.disconnected)
        self.assertEqual(sdk._live_sessions, {})
        old_client.stop.assert_awaited_once()
        new_client.start.assert_awaited_once()


class CopilotSdkUpstreamRequestHandlerTests(unittest.IsolatedAsyncioTestCase):
    """Summary delivery; cache continuity is covered by CopilotSdkCacheContinuityTests."""

    def setUp(self):
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        for name, value in (
            ("_INJECT_PROMPT_CACHE_KEY", False),
            ("_reasoning_ledger", sdk.sdk_reasoning_ledger.ReasoningLedger(lambda: state.name)),
        ):
            patcher = patch.object(sdk, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(sdk, "_live_sessions", {
            "wants-cutoff": sdk._LiveSession(session=_FakeSession(), summary_delivery="sequential_cutoff"),
            "plain": sdk._LiveSession(session=_FakeSession()),
        })
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sent: list[bytes] = []
        self.reject_stream_options = False

        def respond(request):
            self.sent.append(request.content)
            if self.reject_stream_options and b"stream_options" in request.content:
                return httpx.Response(400, json={"error": {"message": "Unrecognized argument: stream_options"}})
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: {}\n\n")

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(client.aclose)
        patcher = patch.object(sdk, "_get_sdk_http_client", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.handler = sdk._UpstreamRequestHandler()

    async def send(self, session_id, body):
        request = httpx.Request("POST", "https://api.githubcopilot.com/responses", json=body)
        response = await self.handler.send_request(request, SimpleNamespace(session_id=session_id))
        await response.aread()
        return response

    def model_call(self, model="gpt-5.6-luna"):
        return {"model": model, "input": [], "stream": True,
                "reasoning": {"effort": "high", "summary": "auto"}}

    async def test_adds_sequential_cutoff_for_sessions_whose_caller_requested_it(self):
        await self.send("wants-cutoff", self.model_call())
        sent = json.loads(self.sent[0])
        self.assertEqual(sent["stream_options"], {"reasoning_summary_delivery": "sequential_cutoff"})
        self.assertEqual({k: v for k, v in sent.items() if k != "stream_options"}, self.model_call())

    async def test_adds_sequential_cutoff_to_websocket_model_calls(self):
        body = self.model_call()
        changed, record = self.handler._prepare("wants-cutoff", body, "websocket")
        self.assertTrue(changed)
        self.assertEqual(body["stream_options"], {"reasoning_summary_delivery": "sequential_cutoff"})
        self.assertEqual(record["summary_delivery"], "sequential_cutoff")

    async def test_leaves_other_requests_byte_for_byte_unchanged(self):
        no_summary = {**self.model_call(), "reasoning": {"effort": "high"}}
        cases = [
            ("plain", self.model_call()),
            ("unknown-session", self.model_call()),
            (None, self.model_call()),
            ("wants-cutoff", no_summary),
            ("wants-cutoff", {"model": "claude", "messages": []}),
        ]
        for session_id, body in cases:
            with self.subTest(session_id=session_id, body=body):
                self.sent.clear()
                request = httpx.Request("POST", "https://api.githubcopilot.com/responses", json=body)
                original = request.read()
                await self.handler.send_request(request, SimpleNamespace(session_id=session_id))
                self.assertEqual(self.sent, [original])

    async def test_rejected_option_is_retried_without_it_and_not_sent_again(self):
        self.reject_stream_options = True
        response = await self.send("wants-cutoff", self.model_call())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(["stream_options" in json.loads(body) for body in self.sent], [True, False])

        self.sent.clear()
        await self.send("wants-cutoff", self.model_call())
        self.assertEqual(["stream_options" in json.loads(body) for body in self.sent], [False])

        # Another model is still offered the option.
        self.sent.clear()
        await self.send("wants-cutoff", self.model_call("gpt-5.6-sol"))
        self.assertEqual(["stream_options" in json.loads(body) for body in self.sent], [True, False])


class CopilotSdkRequestContinuityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = _IsolatedSdkState()
        self.state.__enter__()
        self.addCleanup(self.state.__exit__, None, None, None)
        for name in ("_live_sessions", "_pending_alias_watermark"):
            patcher = patch.object(sdk, name, {})
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addAsyncCleanup(sdk._evict_all_live_sessions)
        self.actions = []
        self.accept_pending = True
        self.client = SimpleNamespace(
            create_session=AsyncMock(side_effect=lambda **options: self.new_session()),
            resume_session=AsyncMock(side_effect=lambda session_id, **options: self.new_session()),
            list_models=AsyncMock(return_value=[SimpleNamespace(
                id="gpt-5.6-luna", supported_reasoning_efforts=["low", "high", "xhigh", "max"],
            ), SimpleNamespace(id="gpt-other")]),
        )
        patcher = patch.object(sdk, "_get_client", AsyncMock(return_value=self.client))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.call_id = sdk._encode_call_id(
            "sdk-review", "pending-1", tool_name="inspect", tool_type="function",
        )
        self.body = {
            "model": "gpt-5.6-luna",
            "reasoning": {"effort": "high"},
            "instructions": "Implement the task.",
            "session_id": "review-thread",
            "tools": [{"type": "function", "name": "inspect", "parameters": {
                "type": "object", "properties": {},
            }}],
            "input": [{"role": "user", "content": "Original task"}],
        }

    def new_session(self):
        session = _FakeSession()
        session.session_id = "sdk-review"

        async def send(prompt, **options):
            self.actions.append(("send", prompt, options))

        async def handle(result):
            self.actions.append(("result", result.request_id, result.result.text_result_for_llm))
            return SimpleNamespace(success=self.accept_pending)

        session.send = AsyncMock(side_effect=send)
        session.rpc = SimpleNamespace(tools=SimpleNamespace(
            handle_pending_tool_call=AsyncMock(side_effect=handle),
        ))
        return session

    async def open(self, body):
        return await sdk._open_session(body, sdk.build_tool_registration(body))

    async def begin(self):
        session, dispatch = await self.open(self.body)
        await dispatch()
        sdk._commit_alias_watermark(session.session_id, success=True)
        outcome = sdk.TurnOutcome(calls=[sdk.ToolCall("pending-1", "inspect", "function", {})])
        await sdk._release_session(session, outcome, completed=True)
        self.actions.clear()
        return session

    def continuation(self, *, messages=(), after_result=False):
        call = {"type": "function_call", "call_id": self.call_id, "name": "inspect", "arguments": "{}"}
        result = {"type": "function_call_output", "call_id": self.call_id, "output": "Inspection done"}
        tail = [call, result, *messages] if after_result else [call, *messages, result]
        return {**self.body, "input": [*self.body["input"], *tail]}

    async def test_streaming_request_records_its_summary_delivery_on_the_live_session(self):
        body = {**self.body, "stream": True,
                "stream_options": {"reasoning_summary_delivery": "sequential_cutoff"}}
        response = await sdk.handle_responses(_ConnectedRequest(), body)
        self.assertIsInstance(response, sdk.StreamingResponse)
        self.assertEqual(sdk._live_sessions["sdk-review"].summary_delivery, "sequential_cutoff")
        # Runtime model calls are traced into this request's diagnostics.
        self.assertEqual(sdk._live_sessions["sdk-review"].diagnostics.get("operation"), "create")

    async def test_unchanged_options_keep_the_live_session_and_do_not_replay_input(self):
        original = await self.begin()
        session, dispatch = await self.open(self.continuation())
        await dispatch()
        self.assertIs(session, original)
        self.client.resume_session.assert_not_awaited()
        self.assertEqual(self.actions, [("result", "pending-1", "Inspection done")])

    async def test_context_edit_during_tool_call_replaces_the_sdk_session(self):
        self.body["input"].append({"role": "assistant", "content": "Obsolete investigation " * 1000})
        original = await self.begin()
        body = self.continuation(messages=[{"role": "user", "content": "Verify the summary"}])
        body["input"][:2] = [{"role": "user", "content": "Summary: implement the fix"}]
        fresh = self.new_session()
        fresh.session_id = "sdk-compacted"
        self.client.create_session.return_value = fresh
        self.client.create_session.side_effect = None
        diagnostics = {}
        session, dispatch = await sdk._open_session(
            body, sdk.build_tool_registration(body), diagnostics=diagnostics,
        )
        await dispatch()
        self.assertIs(session, fresh)
        self.assertTrue(original.disconnected)
        self.client.resume_session.assert_not_awaited()
        original.rpc.tools.handle_pending_tool_call.assert_not_awaited()
        self.assertEqual(self.actions, [("send", sdk.input_to_prompt(body["input"]), {})])
        self.assertNotIn("Obsolete investigation", self.actions[0][1])
        self.assertIn("Tool result: Inspection done", self.actions[0][1])
        self.assertIn("Verify the summary", self.actions[0][1])
        self.assertEqual(diagnostics["operation"], "create_after_context_edit")
        sdk._commit_alias_watermark(session.session_id, success=True)
        self.assertEqual(sdk._session_for_alias("review-thread")[0], "sdk-compacted")

    async def test_context_edit_after_restart_does_not_resume_obsolete_history(self):
        await self.begin()
        await sdk._evict_all_live_sessions()
        body = self.continuation()
        body["input"][0] = {"role": "user", "content": "A shorter task summary"}
        _, dispatch = await self.open(body)
        await dispatch()
        self.client.resume_session.assert_not_awaited()
        self.assertEqual(self.client.create_session.await_count, 2)
        self.assertEqual(self.actions, [("send", sdk.input_to_prompt(body["input"]), {})])

    async def test_context_edit_without_alias_uses_the_live_watermark(self):
        self.body.pop("session_id")
        await self.begin()
        body = self.continuation()
        body["input"][0] = {"role": "user", "content": "Edited task"}
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.client.create_session.await_count, 2)
        self.assertEqual(self.actions, [("send", sdk.input_to_prompt(body["input"]), {})])

    async def test_context_edit_without_alias_survives_a_restart(self):
        self.body.pop("session_id")
        await self.begin()
        await sdk._evict_all_live_sessions()
        body = self.continuation()
        body["input"][0] = {"role": "user", "content": "Edited task"}
        _, dispatch = await self.open(body)
        await dispatch()
        self.client.resume_session.assert_not_awaited()
        self.assertEqual(self.client.create_session.await_count, 2)
        self.assertEqual(self.actions, [("send", sdk.input_to_prompt(body["input"]), {})])

    async def test_unchanged_context_without_alias_resumes_after_restart(self):
        self.body.pop("session_id")
        await self.begin()
        await sdk._evict_all_live_sessions()
        _, dispatch = await self.open(self.continuation())
        await dispatch()
        self.client.resume_session.assert_awaited_once()
        self.client.create_session.assert_awaited_once()
        self.assertEqual(self.actions, [("result", "pending-1", "Inspection done")])

    async def test_context_deletion_keeps_the_task_but_drops_obsolete_history(self):
        self.body["input"].append({"role": "assistant", "content": "Obsolete investigation"})
        await self.begin()
        body = self.continuation()
        del body["input"][1]
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.client.create_session.await_count, 2)
        self.assertIn("Original task", self.actions[0][1])
        self.assertNotIn("Obsolete investigation", self.actions[0][1])

    async def test_context_edit_preserves_pending_result_images(self):
        await self.begin()
        body = self.continuation()
        body["input"][0] = {"role": "user", "content": "Edited task"}
        body["input"][-1]["output"] = [
            {"type": "input_text", "text": "Screenshot"},
            {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
        ]
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.client.create_session.await_count, 2)
        self.assertEqual(self.actions[0][2]["attachments"], [{
            "type": "blob", "data": "aW1hZ2U=", "mimeType": "image/png", "displayName": "tool-result-2.png",
        }])

    async def test_result_only_delta_does_not_replace_the_full_history_watermark(self):
        original = await self.begin()
        body = self.continuation(messages=[{"role": "user", "content": "Continue"}], after_result=True)
        body["input"] = body["input"][2:]
        session, dispatch = await self.open(body)
        await dispatch()
        self.assertIs(session, original)
        self.assertEqual(self.actions, [
            ("send", "User: Continue", {"mode": "immediate"}),
            ("result", "pending-1", "Inspection done"),
        ])
        self.assertEqual(sdk._live_sessions[session.session_id].input_fingerprints,
                         sdk._segment_fingerprints(sdk._render_input_segments(self.body["input"])))

    async def test_final_answer_then_new_user_turn_keeps_reasoning_session_live(self):
        # The trace's failure boundary: tool result -> final answer -> new user.
        original = await self.begin()
        body = self.continuation()
        session, dispatch = await self.open(body)
        await dispatch()
        sdk._commit_alias_watermark(session.session_id, success=True)
        await sdk._release_session(session, sdk.TurnOutcome(text="Done"), completed=True)
        self.assertFalse(original.disconnected)
        self.actions.clear()
        body = {**body, "input": [*body["input"],
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Summary"}]},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Next step"},
        ]}
        diagnostics = {}
        session, dispatch = await sdk._open_session(
            body, sdk.build_tool_registration(body), diagnostics=diagnostics,
        )
        await dispatch()
        self.assertIs(session, original)
        self.client.resume_session.assert_not_awaited()
        self.client.create_session.assert_awaited_once()
        self.assertEqual(self.actions, [("send", "User: Next step", {})])
        self.assertEqual(diagnostics["operation"], "reuse_live")

    async def test_completed_session_expires_and_diagnoses_lossy_disk_resume(self):
        session, dispatch = await self.open(self.body)
        await dispatch()
        sdk._commit_alias_watermark(session.session_id, success=True)
        with patch.object(sdk, "_LIVE_SESSION_IDLE_SECONDS", 0):
            await sdk._release_session(session, sdk.TurnOutcome(), completed=True)
            await asyncio.wait_for(sdk._live_sessions[session.session_id].reaper, 1)
        self.assertTrue(session.disconnected)
        body = {**self.body, "input": [*self.body["input"],
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Next"},
        ]}
        diagnostics = {}
        await sdk._open_session(body, sdk.build_tool_registration(body), diagnostics=diagnostics)
        self.assertEqual(diagnostics["operation"], "resume_disk")
        self.assertEqual(diagnostics["reuse_miss"], "not_connected")

    async def test_idle_capacity_evicts_oldest_completed_session_only(self):
        active, pending, oldest, newest = [self.new_session() for _ in range(4)]
        for number, session in enumerate((active, pending, oldest, newest)):
            session.session_id = f"capacity-{number}"
            await sdk._track_live_session(session)
        with patch.object(sdk, "_MAX_IDLE_SESSIONS", 1):
            await sdk._release_session(pending, sdk.TurnOutcome(calls=[
                sdk.ToolCall("pending", "inspect", "function", {}),
            ]), completed=True)
            await sdk._release_session(oldest, sdk.TurnOutcome(), completed=True)
            await sdk._release_session(newest, sdk.TurnOutcome(), completed=True)
        self.assertTrue(oldest.disconnected)
        for session in (active, pending, newest):
            self.assertFalse(session.disconnected)
            self.assertIn(session.session_id, sdk._live_sessions)

    async def test_changed_model_effort_instructions_and_tools_reconfigure_pending_session(self):
        changes = [
            {"model": "gpt-other"},
            {"reasoning": {"effort": "max"}},
            {"instructions": "Continue until verification is complete."},
            {"tools": [{"type": "function", "name": "verify", "description": "Run checks"}]},
            {"tool_choice": "none"},
            {"stream": True},
        ]
        for change in changes:
            with self.subTest(change=change):
                original = await self.begin()
                self.client.resume_session.reset_mock()
                body = {**self.continuation(), **change}
                session, dispatch = await self.open(body)
                await dispatch()
                self.assertTrue(original.disconnected)
                self.assertIsNot(session, original)
                self.client.resume_session.assert_awaited_once()
                options = self.client.resume_session.call_args.kwargs
                self.assertTrue(options["continue_pending_work"])
                self.assertEqual(options["model"], body["model"])
                self.assertEqual(options["reasoning_effort"], body["reasoning"]["effort"])
                self.assertTrue(options["system_message"]["content"].startswith(body["instructions"]))
                self.assertIn(sdk._PROGRESS_UPDATE_INSTRUCTIONS, options["system_message"]["content"])
                self.assertEqual(options["tools"], sdk.build_tool_registration(body).tools)
                self.assertEqual(options["available_tools"], [f"custom:{t.name}" for t in options["tools"]])
                self.assertEqual(self.actions, [("result", "pending-1", "Inspection done")])
                await sdk._evict_all_live_sessions()

    async def test_mutating_a_tool_schema_does_not_mutate_the_stored_configuration(self):
        original = await self.begin()
        self.body["tools"][0]["parameters"]["properties"]["path"] = {"type": "string"}
        session, _ = await self.open(self.continuation())
        self.assertIsNot(session, original)
        self.client.resume_session.assert_awaited_once()

    async def test_new_user_turn_applies_changed_options_to_a_connected_session(self):
        original, dispatch = await self.open(self.body)
        await dispatch()
        sdk._commit_alias_watermark(original.session_id, success=True)
        sdk._set_compaction_state(sdk._live_sessions[original.session_id], True)
        await sdk._release_session(original, sdk.TurnOutcome(), completed=True)
        body = {**self.body, "reasoning": {"effort": "max"}, "input": [
            *self.body["input"],
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Next task"},
        ]}
        self.actions.clear()
        session, dispatch = await self.open(body)
        await dispatch()
        self.assertIsNot(session, original)
        self.assertTrue(original.disconnected)
        options = self.client.resume_session.call_args.kwargs
        self.assertFalse(options["continue_pending_work"])
        self.assertEqual(options["reasoning_effort"], "max")
        self.assertEqual(self.actions, [("send", "User: Next task", {})])

    async def test_unsupported_max_is_omitted_from_session_creation(self):
        self.client.list_models.return_value[0].supported_reasoning_efforts = ["low", "high"]
        self.body["reasoning"] = {"effort": "max"}
        await self.begin()
        self.assertNotIn("reasoning_effort", self.client.create_session.call_args.kwargs)

    async def test_new_instructions_are_steered_before_the_tool_result(self):
        await self.begin()
        body = self.continuation(messages=[{"role": "user", "content": "Finish verification too"}])
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions, [
            ("send", "User: Finish verification too", {"mode": "immediate"}),
            ("result", "pending-1", "Inspection done"),
        ])

    async def test_messages_after_and_between_parallel_results_are_delivered_once(self):
        await self.begin()
        body = self.continuation(messages=[{"role": "developer", "content": "Verify first"}], after_result=True)
        second_id = sdk._encode_call_id("sdk-review", "pending-2", tool_name="inspect", tool_type="function")
        body["input"].extend([
            {"type": "function_call_output", "call_id": second_id, "output": "Second result"},
            {"role": "user", "content": "Keep going"},
        ])
        session, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions, [
            ("send", "Developer: Verify first\n\nUser: Keep going", {"mode": "immediate"}),
            ("result", "pending-1", "Inspection done"),
            ("result", "pending-2", "Second result"),
        ])
        sdk._commit_alias_watermark(session.session_id, success=True)
        await sdk._release_session(session, sdk.TurnOutcome(calls=[sdk.ToolCall("pending-3", "inspect", "function", {})]), completed=True)
        third_id = sdk._encode_call_id("sdk-review", "pending-3", tool_name="inspect", tool_type="function")
        body["input"].extend([
            {"type": "function_call", "call_id": third_id, "name": "inspect", "arguments": "{}"},
            {"type": "function_call_output", "call_id": third_id, "output": "Third result"},
        ])
        self.actions.clear()
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions, [("result", "pending-3", "Third result")])

    async def test_live_watermark_works_without_a_caller_session_alias(self):
        self.body.pop("session_id")
        await self.begin()
        body = self.continuation()
        body["input"].insert(1, {"role": "developer", "content": "Continue working"})
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions[0], ("send", "Developer: Continue working", {"mode": "immediate"}))

    async def test_restart_preserves_the_watermark_and_new_instructions(self):
        await self.begin()
        await sdk._evict_all_live_sessions()
        body = self.continuation()
        body["input"].insert(1, {"role": "user", "content": "Finish the task"})
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions[0], ("send", "User: Finish the task", {"mode": "immediate"}))
        self.assertTrue(self.client.resume_session.call_args.kwargs["continue_pending_work"])

    async def test_partial_transcript_steers_only_messages_after_the_pending_call(self):
        await self.begin()
        await sdk._evict_all_live_sessions()
        body = self.continuation(messages=[{"role": "user", "content": "Continue"}])
        body.pop("session_id")
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions[0], ("send", "User: Continue", {"mode": "immediate"}))

    async def test_lost_pending_work_sends_one_prompt_with_instructions_and_results(self):
        await self.begin()
        await sdk._evict_all_live_sessions()
        self.client.resume_session.side_effect = [RuntimeError("Cannot restore pending work"), self.new_session()]
        body = self.continuation(messages=[{"role": "user", "content": "Finish verification"}])
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(self.actions, [
            ("send", "User: Finish verification\n\nTool result for inspect: Inspection done", {}),
        ])

    async def test_new_session_fallback_keeps_instructions_and_tool_results(self):
        await self.begin()
        await sdk._evict_all_live_sessions()
        self.client.resume_session.side_effect = RuntimeError("Missing session")
        body = self.continuation(messages=[{"role": "user", "content": "Finish verification"}])
        _, dispatch = await self.open(body)
        await dispatch()
        self.assertEqual(len(self.actions), 1)
        self.assertIn("User: Finish verification", self.actions[0][1])
        self.assertIn("Tool result: Inspection done", self.actions[0][1])


class CopilotSdkModelCatalogTests(unittest.IsolatedAsyncioTestCase):
    async def test_account_limits_override_sdk_catalog(self):
        model = SimpleNamespace(id="gpt-6.1-sol", capabilities=SimpleNamespace(limits=SimpleNamespace(
            max_prompt_tokens=922_000, max_context_window_tokens=1_050_000, max_output_tokens=128_000,
        )))
        client = SimpleNamespace(list_models=AsyncMock(return_value=[model]))
        limits = {"context_window": 272_000, "max_context_window": 400_000, "max_output_tokens": 128_000}
        with patch.object(sdk, "_get_client", AsyncMock(return_value=client)), \
             patch.object(sdk, "refresh_fusion_model_capabilities", AsyncMock(return_value={})):
            response = await sdk.models_response(model_capabilities={model.id: limits})
        entry = json.loads(response.body)["data"][0]
        for key, value in limits.items():
            self.assertEqual(entry[key], value)

    async def test_flat_context_limits_use_upstream_input_budget(self):
        from copilot.client import ModelLimits

        cases = [
            (272_000, 400_000, 128_000, 272_000),
            (None, 400_000, None, 400_000),
            (0, 400_000, 0, 400_000),
            (-1, None, -1, None),
            (True, False, True, None),
            (None, None, None, None),
        ]
        for prompt, context, output, expected in cases:
            with self.subTest(prompt=prompt, context=context, output=output):
                model = SimpleNamespace(id="gpt-6.1-sol", capabilities=SimpleNamespace(
                    limits=ModelLimits(max_prompt_tokens=prompt, max_context_window_tokens=context,
                                       max_output_tokens=output),
                ))
                client = SimpleNamespace(list_models=AsyncMock(return_value=[model]))
                with patch.object(sdk, "_get_client", AsyncMock(return_value=client)), \
                     patch.object(sdk, "refresh_fusion_model_capabilities", AsyncMock(return_value={})):
                    response = await sdk.models_response()
                entry = json.loads(response.body)["data"][0]
                self.assertEqual(entry.get("context_window"), expected)
                self.assertEqual(entry.get("max_context_window"),
                                 context if type(context) is int and context > 0 else None)
                self.assertEqual(entry.get("max_output_tokens"),
                                 output if type(output) is int and output > 0 else None)

    def setUp(self):
        # Discovery is mocked; do not load real or expired test CA bundles.
        tls_patcher = patch.object(sdk, "_runtime_ssl_context", return_value=True)
        tls_patcher.start()
        self.addCleanup(tls_patcher.stop)
        patcher = patch.object(sdk.excel_model_catalog, "fetch_model_capabilities", return_value={})
        self.excel_catalog = patcher.start()
        self.addCleanup(patcher.stop)

    async def test_excel_catalog_survives_sdk_discovery_failure(self):
        self.excel_catalog.return_value = {"gpt-6-sol": {}}
        with patch.object(sdk, "_get_client", AsyncMock(side_effect=RuntimeError("not signed in"))):
            response = await sdk.models_response()
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["id"] for item in json.loads(response.body)["data"]], ["gpt-6-sol-excel"])
    async def test_only_available_models_enable_excel_aliases(self):
        self.excel_catalog.return_value = {"gpt-5.6-sol": {}, "gpt-6-luna": {}}
        client = SimpleNamespace(list_models=AsyncMock(return_value=[
            SimpleNamespace(id="gpt-5.6-sol"),
            SimpleNamespace(id="gpt-6-luna", policy=SimpleNamespace(state="enabled")),
            SimpleNamespace(id="gpt-6-astra", policy=SimpleNamespace(state="disabled")),
            SimpleNamespace(id="gpt-5.6-terra", policy={"state": "unconfigured"}),
            SimpleNamespace(id="gpt-6-sol", model_picker_enabled=False),
        ]))
        with patch.object(sdk, "_get_client", AsyncMock(return_value=client)):
            response = await sdk.models_response()
        self.assertEqual(response.status_code, 200)
        ids = {item["id"] for item in json.loads(response.body)["data"]}
        self.assertEqual(
            ids & set(sdk.excel_upstream.MODEL_IDS),
            {"gpt-5.6-sol-excel", "gpt-6-luna-excel"},
        )

    async def test_empty_sdk_catalog_does_not_enable_excel_aliases(self):
        client = SimpleNamespace(list_models=AsyncMock(return_value=[]))
        with patch.object(sdk, "_get_client", AsyncMock(return_value=client)):
            response = await sdk.models_response()
        self.assertEqual(json.loads(response.body)["data"], [])

    async def test_failed_sdk_discovery_does_not_enable_excel_aliases(self):
        with patch.object(sdk, "_get_client", AsyncMock(side_effect=RuntimeError("not signed in"))):
            response = await sdk.models_response()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("data", json.loads(response.body))


if __name__ == "__main__":
    unittest.main()
