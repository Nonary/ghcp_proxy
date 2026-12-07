import asyncio
import base64
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import excel_upstream


def _jwt_with_exp(expiration: float) -> str:
    def encode(value):
        raw = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{encode({'alg': 'none'})}.{encode({'exp': expiration})}."


def _collaboration_source() -> dict:
    return {
        "model": "gpt-5.6-sol-excel",
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "followup_task",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "agent_id": {"type": "string"},
                                "message": {"type": "string", "encrypted": True},
                            },
                            "required": ["agent_id", "message"],
                        },
                    }
                ],
            }
        ],
    }


class ExcelUpstreamTests(unittest.TestCase):
    def setUp(self):
        legacy = patch.object(excel_upstream, "LEAN_EXTERNAL_PROFILE", False)
        legacy.start()
        self.addCleanup(legacy.stop)
        state_dir = tempfile.TemporaryDirectory()
        self.addCleanup(state_dir.cleanup)
        state_dir_patch = patch.object(excel_upstream, "user_state_dir", return_value=state_dir.name)
        state_dir_patch.start()
        self.addCleanup(state_dir_patch.stop)

    def _merge_models(self, payload):
        data = payload.get("data") if isinstance(payload, dict) else None
        records = {
            entry["id"]: entry for entry in data
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        } if isinstance(data, list) else {}
        return excel_upstream.merge_local_models_payload(payload, excel_models=records)

    def _merge_capabilities(self, capabilities):
        return excel_upstream.merge_local_model_capabilities(capabilities, excel_models=capabilities)

    def test_excel_models_advertise_image_input_support(self):
        for model_id in excel_upstream.MODEL_IDS:
            with self.subTest(model_id=model_id):
                capabilities = excel_upstream.LOCAL_MODEL_CAPABILITIES[model_id]
                self.assertTrue(capabilities["vision"])
                self.assertEqual(
                    capabilities["input_modalities"],
                    ["text", "image"],
                )

    def test_default_compaction_matches_model_window_in_both_profiles(self):
        for lean in (False, True):
            for model_id, expected_limit in (
                ("gpt-6-astra-excel", 240_000),
                ("gpt-6-sol-excel", 240_000),
                ("gpt-5.6-sol-excel", 240_000),
                ("gpt-5.6-terra-excel", 240_000),
                ("gpt-6-luna-excel", 180_000),
                ("gpt-5.6-luna-excel", 180_000),
                ("gpt-7-new-model-excel", 240_000),
            ):
                with self.subTest(lean=lean, model=model_id):
                    with patch.object(excel_upstream, "LEAN_EXTERNAL_PROFILE", lean):
                        body = excel_upstream.prepare_responses_body({
                            "model": model_id,
                            "input": [{"type": "compaction_trigger"}],
                        })
                    capabilities = excel_upstream.merge_local_model_capabilities(
                        {}, excel_models={model_id.removesuffix("-excel"): {}},
                    )[model_id]
                    self.assertEqual(capabilities["auto_compact_token_limit"], expected_limit)
                    self.assertLess(expected_limit, capabilities["context_window"])
                    self.assertEqual(body["context_management"], [
                        {"type": "compaction", "compact_threshold": expected_limit},
                    ])
                    self.assertEqual(body["input"][-1], {"type": "compaction_trigger"})

    def test_client_compaction_overrides_are_preserved_in_both_profiles(self):
        for lean in (False, True):
            for context_management in (
                [], [{"type": "compaction", "compact_threshold": 150_000}],
            ):
                with self.subTest(lean=lean, context_management=context_management):
                    source = {
                        "model": "gpt-6-sol-excel", "input": "Hello",
                        "context_management": context_management,
                    }
                    with patch.object(excel_upstream, "LEAN_EXTERNAL_PROFILE", lean):
                        body = excel_upstream.prepare_responses_body(source)
                    self.assertEqual(body["context_management"], context_management)
                    self.assertEqual(source["context_management"], context_management)

    def test_session_store_keeps_only_allowlisted_headers(self):
        store = excel_upstream.ExcelSessionStore()
        status = store.configure(
            {
                "Authorization": f"Bearer {_jwt_with_exp(time.time() + 600)}",
                "ChatGPT-Account-ID": "account-1",
                "Cookie": "must-not-be-forwarded",
            }
        )

        self.assertTrue(status["configured"])
        headers = store.request_headers(stream=True)
        self.assertNotIn("cookie", headers)
        self.assertEqual(headers["x-openai-account-id"], "account-1")
        self.assertEqual(headers["accept"], "text/event-stream")
        self.assertEqual(headers["accept-encoding"], "identity")

    def test_session_store_keeps_captured_tools_version(self):
        store = excel_upstream.ExcelSessionStore()
        status = store.configure(
            {
                "authorization": f"Bearer {_jwt_with_exp(time.time() + 600)}",
                "chatgpt-account-id": "account-1",
            },
            tools_version_id="tools-excel-core-2026-06-16-3af59f22",
        )
        self.assertEqual(
            status["tools_version_id"],
            "tools-excel-core-2026-06-16-3af59f22",
        )
        self.assertEqual(
            store.tools_version_id(),
            "tools-excel-core-2026-06-16-3af59f22",
        )
        with self.assertRaisesRegex(ValueError, "not a valid"):
            store.configure(
                {
                    "authorization": f"Bearer {_jwt_with_exp(time.time() + 600)}",
                    "chatgpt-account-id": "account-1",
                },
                tools_version_id="../invalid",
            )

    def test_expired_session_is_rejected(self):
        store = excel_upstream.ExcelSessionStore()
        with self.assertRaisesRegex(ValueError, "already expired"):
            store.configure(
                {
                    "authorization": f"Bearer {_jwt_with_exp(time.time() - 1)}",
                    "chatgpt-account-id": "account-1",
                }
            )

    def test_responses_body_uses_excel_wire_shape(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "instructions": "Use the client tools.",
            "input": "Hello",
            "prompt_cache_key": "conversation-1",
            "reasoning": {"effort": "xhigh", "summary": "auto"},
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "text": {"verbosity": "low"},
            "max_output_tokens": 1234,
            "parallel_tool_calls": True,
            "tools": [{"type": "function", "name": "demo"}],
        }
        body = excel_upstream.prepare_responses_body(source)

        self.assertEqual(body["model"], "gpt-5.6-sol")
        self.assertEqual(body["model_selection"], "explicit")
        self.assertNotIn("parallel_tool_calls", body)
        self.assertFalse(body["store"])
        self.assertEqual(body["reasoning_effort"], "xhigh")
        self.assertEqual(body["prompt_cache_key"], "conversation-1")
        self.assertEqual(body["input"][0]["role"], "developer")
        self.assertEqual(
            body["input"][0]["content"][0]["text"], "Use the client tools."
        )
        self.assertEqual(body["input"][1]["role"], "developer")
        tool_prompt = body["input"][1]["content"][0]["text"]
        self.assertIn("external Codex Responses API client", tool_prompt)
        self.assertIn("native run_officejs", tool_prompt)
        self.assertIn("functions.run_officejs", tool_prompt)
        self.assertIn("inner name is never run_officejs", tool_prompt)
        self.assertIn('\"name\":\"exec_command\"', tool_prompt)
        self.assertIn('"name":"demo"', tool_prompt)
        self.assertEqual(body["input"][3]["role"], "user")
        self.assertNotIn("tools", body)
        self.assertNotIn("include", body)
        self.assertNotIn("text", body)
        self.assertNotIn("max_output_tokens", body)
        self.assertNotIn("reasoning", body)

    def test_parallel_tool_calls_is_not_supported_by_excel_wire_schema(self):
        for requested in (None, False, True):
            with self.subTest(parallel_tool_calls=requested):
                source = {"model": "gpt-6.1-sol-excel", "input": "Hello"}
                if requested is not None:
                    source["parallel_tool_calls"] = requested
                body = excel_upstream.prepare_responses_body(source)
                self.assertEqual(body["model"], "gpt-6.1-sol")
                self.assertNotIn("parallel_tool_calls", body)

    def test_supported_reasoning_efforts_and_x_high_alias_are_forwarded(self):
        expected = {
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "x-high": "xhigh",
        }
        for requested, forwarded in expected.items():
            with self.subTest(requested=requested):
                body = excel_upstream.prepare_responses_body(
                    {
                        "model": "gpt-5.6-sol-excel",
                        "input": "Hello",
                        "reasoning": {"effort": requested},
                    }
                )
                self.assertEqual(body["reasoning_effort"], forwarded)

        for model_id in excel_upstream.MODEL_IDS:
            with self.subTest(model_id=model_id):
                self.assertEqual(
                    excel_upstream.LOCAL_MODEL_CAPABILITIES[model_id]["reasoning_efforts"],
                    ["medium", "high", "xhigh"]
                    if model_id == "gpt-6-astra-excel"
                    else ["low", "medium", "high", "xhigh"],
                )

        astra_low = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-6-astra-excel",
                "input": "Hello",
                "reasoning": {"effort": "low"},
            }
        )
        self.assertEqual(astra_low["reasoning_effort"], "medium")

    def test_each_excel_alias_routes_to_matching_upstream_model(self):
        expected = {
            "gpt-6-astra-excel": "gpt-6-astra",
            "gpt-6-sol-excel": "gpt-6-sol",
            "gpt-6-luna-excel": "gpt-6-luna",
            "gpt-5.6-luna-excel": "gpt-5.6-luna",
            "gpt-5.6-terra-excel": "gpt-5.6-terra",
            "gpt-5.6-sol-excel": "gpt-5.6-sol",
        }
        for requested, upstream in expected.items():
            with self.subTest(requested=requested):
                body = excel_upstream.prepare_responses_body(
                    {"model": requested, "input": "Hello"}
                )
                self.assertEqual(body["model"], upstream)
                self.assertEqual(body["model_selection"], "explicit")
                self.assertTrue(excel_upstream.is_excel_model(requested))
        self.assertFalse(excel_upstream.is_excel_model("gpt-excel"))

    def test_task_identity_is_stable_for_a_conversation(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "input": "Hello",
            "prompt_cache_key": "conversation-1",
        }
        first = excel_upstream.prepare_responses_body(source)
        second = excel_upstream.prepare_responses_body(source)
        self.assertEqual(
            first["metadata"]["task_id"], second["metadata"]["task_id"]
        )
        other = excel_upstream.prepare_responses_body(
            {**source, "prompt_cache_key": "conversation-2"}
        )
        self.assertNotEqual(
            first["metadata"]["task_id"], other["metadata"]["task_id"]
        )

    def test_context_edit_rotates_task_but_appended_turns_keep_it(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "prompt_cache_key": "freehand-session",
            "client_metadata": {"turn_id": "active-turn"},
            "input": [
                {"role": "user", "content": "Original task."},
                {"role": "assistant", "content": "Outdated investigation."},
                {"role": "user", "content": "Continue with the fix."},
            ],
        }
        original = excel_upstream.prepare_responses_body(source)
        edited = excel_upstream.prepare_responses_body({
            **source,
            "input": [
                source["input"][0],
                {"role": "assistant", "content": "Summary: the issue is in the relay."},
                source["input"][2],
            ],
        })
        self.assertNotEqual(original["metadata"]["task_id"], edited["metadata"]["task_id"])
        self.assertEqual(original["metadata"]["turn_id"], edited["metadata"]["turn_id"])

        edited_input = [
            source["input"][0],
            {"role": "assistant", "content": "Summary: the issue is in the relay."},
            source["input"][2],
        ]
        continuation = excel_upstream.prepare_responses_body({
            **source,
            "input": edited_input + [
                {"type": "function_call_output", "call_id": "call-1", "output": "Done."},
            ],
        })
        self.assertEqual(edited["metadata"]["task_id"], continuation["metadata"]["task_id"])

    def test_context_edit_watermark_survives_proxy_restart(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "prompt_cache_key": "freehand-restart-session",
            "input": [
                {"role": "user", "content": "Original task."},
                {"role": "assistant", "content": "Old details."},
            ],
        }
        original = excel_upstream.prepare_responses_body(source)
        edited_source = {
            **source,
            "input": [source["input"][0], {"role": "assistant", "content": "Compact summary."}],
        }
        edited = excel_upstream.prepare_responses_body(edited_source)
        self.assertNotEqual(original["metadata"]["task_id"], edited["metadata"]["task_id"])

        # A fresh process has no in-memory state, so this must come from disk.
        with patch.object(excel_upstream, "_EXCEL_TASK_CONTEXT_CACHE", {}):
            resumed = excel_upstream.prepare_responses_body(edited_source)
        self.assertEqual(edited["metadata"]["task_id"], resumed["metadata"]["task_id"])

    def test_excel_upstream_path_counts_as_a_responses_api_path(self):
        import usage_tracking

        # Copilot's per-request affinity headers (x-request-id,
        # x-github-request-id, x-agent-task-id) are stripped for Responses
        # upstreams. The Excel gateway's path must take that branch too, or a
        # fresh identifier is stamped on every otherwise identical request.
        self.assertTrue(usage_tracking._is_responses_api_path("/basispoints/api/responses"))
        self.assertTrue(usage_tracking._is_responses_api_path("/responses"))
        self.assertTrue(usage_tracking._is_responses_api_path("/v1/responses"))
        self.assertTrue(usage_tracking._is_responses_api_path("/responses/compact"))
        self.assertFalse(usage_tracking._is_responses_api_path("/chat/completions"))
        self.assertFalse(usage_tracking._is_responses_api_path("/messages"))

        outbound = {
            "authorization": "Bearer x",
            "x-request-id": "per-request",
            "x-github-request-id": "per-request",
            "session_id": "per-session",
        }
        usage_tracking._prepare_responses_affinity_headers(outbound)
        self.assertEqual(list(outbound), ["authorization"])

    def test_identical_requests_serialize_to_identical_bytes(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "instructions": "Be terse.",
            "prompt_cache_key": "conversation-1",
            "tools": [{"type": "function", "name": "demo"}],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
        }
        first = json.dumps(excel_upstream.prepare_responses_body(source), sort_keys=True)
        second = json.dumps(excel_upstream.prepare_responses_body(source), sort_keys=True)
        # A retry of the same turn must not look like new work to the upstream.
        self.assertEqual(first, second)

    def test_turn_identity_is_derived_without_a_cache_key(self):
        base = {
            "model": "gpt-5.6-sol-excel",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
        }
        first = excel_upstream.prepare_responses_body(base)
        self.assertEqual(
            first["metadata"],
            excel_upstream.prepare_responses_body(base)["metadata"],
        )
        # A different conversation must not collapse onto the same identity.
        other = excel_upstream.prepare_responses_body(
            {
                **base,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "different"}],
                    }
                ],
            }
        )
        self.assertNotEqual(first["metadata"]["task_id"], other["metadata"]["task_id"])
        # Tool iterations stay inside the same Excel turn and increment only
        # agent_iteration.
        tool_history = base["input"] + [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "done",
            }
        ]
        later = excel_upstream.prepare_responses_body(
            {**base, "input": tool_history}
        )
        self.assertEqual(first["metadata"]["task_id"], later["metadata"]["task_id"])
        self.assertEqual(first["metadata"]["turn_id"], later["metadata"]["turn_id"])
        self.assertEqual(later["metadata"]["agent_iteration"], "2")

        next_turn = excel_upstream.prepare_responses_body(
            {
                **base,
                "input": tool_history
                + [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "continue"}],
                    }
                ],
            }
        )
        self.assertEqual(first["metadata"]["task_id"], next_turn["metadata"]["task_id"])
        self.assertNotEqual(first["metadata"]["turn_id"], next_turn["metadata"]["turn_id"])
        self.assertEqual(next_turn["metadata"]["agent_iteration"], "1")

    def test_encrypted_reasoning_is_replayed_and_bare_reasoning_dropped(self):
        items = excel_upstream.translate_input_items(
            [
                {"type": "reasoning", "summary": [], "encrypted_content": "gAAA=="},
                {"type": "reasoning", "id": "rs_bare", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ]
        )
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["type"], "reasoning")
        self.assertEqual(items[0]["encrypted_content"], "gAAA==")
        self.assertEqual(items[1]["type"], "message")

    def test_v2_threads_isolate_tasks_without_splitting_the_prompt_cache(self):
        for lean in (False, True):
            for explicit_cache_key in (False, True):
                with self.subTest(lean=lean, explicit_cache_key=explicit_cache_key):
                    tasks = []
                    for thread_id in ("root-thread", "child-thread", "grandchild-thread"):
                        source = {
                            "model": "gpt-5.6-sol-excel",
                            "input": "Shared fork history.",
                            "client_metadata": {
                                "session_id": "root-session",
                                "x-codex-turn-metadata": json.dumps({
                                    "thread_id": thread_id,
                                    "turn_id": "current-turn",
                                }),
                            },
                        }
                        if explicit_cache_key:
                            source["prompt_cache_key"] = "root-session"
                        with patch.object(excel_upstream, "LEAN_EXTERNAL_PROFILE", lean):
                            body = excel_upstream.prepare_responses_body(source)
                            self.assertEqual(body, excel_upstream.prepare_responses_body(source))
                        self.assertEqual(body["prompt_cache_key"], "root-session")
                        tasks.append(body["metadata"]["task_id"])
                    self.assertEqual(len(set(tasks)), 3)

    def test_v2_turn_survives_queued_messages_and_compaction(self):
        def tagged(item, turn_id="current-turn"):
            return {**item, "internal_chat_message_metadata_passthrough": {"turn_id": turn_id}}

        source = {
            "model": "gpt-5.6-sol-excel",
            "client_metadata": {"thread_id": "child-thread", "turn_id": "current-turn"},
            "input": [
                tagged({"role": "user", "content": "Inherited user request."}, "old-turn"),
                tagged({"type": "function_call_output", "call_id": "call_old", "output": "old"}, "old-turn"),
                tagged({"type": "agent_message", "content": "Current assignment."}),
            ],
        }
        first = excel_upstream.prepare_responses_body(source)
        continuation = {
            **source,
            "input": source["input"] + [
                tagged({"type": "function_call_output", "call_id": "call_current", "output": "done"}),
                tagged({"type": "agent_message", "content": "Queued steering from parent."}),
            ],
        }
        later = excel_upstream.prepare_responses_body(continuation)
        self.assertEqual(first["metadata"]["task_id"], later["metadata"]["task_id"])
        self.assertEqual(first["metadata"]["turn_id"], later["metadata"]["turn_id"])
        self.assertEqual(first["metadata"]["agent_iteration"], "1")
        self.assertEqual(later["metadata"]["agent_iteration"], "2")

        compacted = excel_upstream.prepare_responses_body({
            **continuation,
            "input": [
                {"type": "compaction", "encrypted_content": "opaque-compaction"},
                *continuation["input"][2:],
            ],
        })
        self.assertNotEqual(later["metadata"]["task_id"], compacted["metadata"]["task_id"])
        self.assertEqual(later["metadata"]["turn_id"], compacted["metadata"]["turn_id"])
        self.assertEqual(later["metadata"]["agent_iteration"], compacted["metadata"]["agent_iteration"])

    def test_v2_followup_only_turn_resets_iteration_without_changing_task(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "client_metadata": {"thread_id": "child-thread", "turn_id": "first-turn"},
            "input": [
                {"role": "user", "content": "Inherited environment."},
                {"type": "agent_message", "content": "First assignment."},
                {"type": "function_call_output", "call_id": "call_first", "output": "done"},
            ],
        }
        first = excel_upstream.prepare_responses_body(source)
        followup = {
            **source,
            "client_metadata": {"thread_id": "child-thread", "turn_id": "followup-turn"},
            "input": source["input"] + [{"type": "agent_message", "content": "New assignment."}],
        }
        later = excel_upstream.prepare_responses_body(followup)
        self.assertEqual(first["metadata"]["task_id"], later["metadata"]["task_id"])
        self.assertNotEqual(first["metadata"]["turn_id"], later["metadata"]["turn_id"])
        self.assertEqual(later["metadata"]["agent_iteration"], "1")
        self.assertEqual(later, excel_upstream.prepare_responses_body(followup))

    def test_untagged_lifecycle_items_keep_iterations_across_agent_messages(self):
        source = {
            "model": "gpt-6-luna-excel",
            "client_metadata": {
                "thread_id": "current-thread", "turn_id": "current-turn",
                "turn_started_at_unix_ms": 1,
                "x-codex-turn-metadata": json.dumps({
                    "turn_id": "current-turn",
                    "turn_started_at_unix_ms": 1793899711330,
                }),
            },
            "input": [
                {"role": "user", "id": "msg_01a1acb5-c323-75e0-8dd9-533b49b771b7", "content": "Old request."},
                {"type": "function_call_output", "call_id": "old", "output": "old"},
                {"role": "user", "id": "msg_01a1acc1-4d37-79a3-9f9b-7cf5953865bb", "content": "Current request."},
                {"type": "function_call_output", "call_id": "current", "output": "done"},
            ],
        }
        self.assertEqual(excel_upstream.prepare_responses_body(source)["metadata"]["agent_iteration"], "2")
        for index, (author, recipient) in enumerate((("/root/child", "/root"), ("/root", "/root/child"))):
            with self.subTest(author=author):
                source_for_author = {
                    **source,
                    "client_metadata": {**source["client_metadata"], "thread_id": f"current-thread-{index}"},
                }
                first = excel_upstream.prepare_responses_body(source_for_author)
                continuation = {
                    **source_for_author,
                    "input": source_for_author["input"] + [{
                        "type": "agent_message", "author": author, "recipient": recipient,
                        "id": "amsg_01a1acc1-fadf-7d81-b882-5646a727f483",
                        "content": "Queued message during the same lifecycle turn.",
                    }],
                }
                later = excel_upstream.prepare_responses_body(continuation)
                self.assertEqual(first["metadata"], later["metadata"])
                self.assertEqual(later, excel_upstream.prepare_responses_body(continuation))
                followup = {
                    **continuation,
                    "client_metadata": {
                        "thread_id": f"current-thread-{index}", "turn_id": "next-turn",
                        "turn_started_at_unix_ms": 1793899763006,
                    },
                    "input": continuation["input"] + [{
                        "type": "agent_message", "content": "Next assignment.",
                        "id": "amsg_01a1acc2-1553-7df0-88dd-7c8d8a79ed35",
                    }],
                }
                resumed = excel_upstream.prepare_responses_body(followup)
                self.assertEqual(resumed["metadata"]["agent_iteration"], "1")
                self.assertEqual(first["metadata"]["task_id"], resumed["metadata"]["task_id"])
                self.assertNotEqual(first["metadata"]["turn_id"], resumed["metadata"]["turn_id"])

    def test_explicit_turn_tags_take_precedence_over_uuid_timestamps(self):
        fingerprint, iteration = excel_upstream._agent_turn_state([
            {"role": "user", "id": "msg_01a1acc1-4d37-79a3-9f9b-7cf5953865bb", "content": "Old request."},
            {"type": "function_call_output", "call_id": "old", "output": "old"},
            {"type": "agent_message", "content": "Current assignment.",
             "internal_chat_message_metadata_passthrough": {"turn_id": "current"}},
        ], turn_id="current", turn_started_at_ms=1793899711330)
        self.assertEqual((fingerprint, iteration), ("current", "1"))
        for item_id in (None, [], "msg_unknown", "msg_550e8400-e29b-41d4-a716-446655440000",
                        "unknown_01a1acc1-4d37-79a3-9f9b-7cf5953865bb"):
            with self.subTest(item_id=item_id):
                self.assertIsNone(excel_upstream.codex_agent_compat.codex_item_created_at_ms({"id": item_id}))

    def test_v2_lifecycle_turn_is_authoritative_over_rewritten_history(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "client_metadata": {
                "thread_id": "child-thread",
                "turn_id": "stale-outer-turn",
                "x-codex-turn-metadata": json.dumps({
                    "thread_id": "child-thread", "turn_id": "current-turn",
                }),
            },
            "input": [{"type": "agent_message", "content": "Original assignment."}],
        }
        first = excel_upstream.prepare_responses_body(source)
        rewritten_input = [{"type": "agent_message", "content": "Compacted assignment."}]
        rewritten = excel_upstream.prepare_responses_body({**source, "input": rewritten_input})
        self.assertNotEqual(first["metadata"]["task_id"], rewritten["metadata"]["task_id"])
        self.assertEqual(first["metadata"]["turn_id"], rewritten["metadata"]["turn_id"])
        next_turn = excel_upstream.prepare_responses_body({
            **source,
            "client_metadata": {"thread_id": "child-thread", "turn_id": "next-turn"},
            "input": rewritten_input + [{"type": "agent_message", "content": "Next assignment."}],
        })
        self.assertEqual(rewritten["metadata"]["task_id"], next_turn["metadata"]["task_id"])
        self.assertNotEqual(rewritten["metadata"]["turn_id"], next_turn["metadata"]["turn_id"])

    def test_plaintext_agent_assignments_define_turns_without_lifecycle_metadata(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "prompt_cache_key": "conversation-1",
            "input": [
                {"role": "developer", "content": "Stable instructions."},
                {"type": "agent_message", "content": "First assignment."},
            ],
        }
        first = excel_upstream.prepare_responses_body(source)
        history = source["input"] + [
            {"type": "function_call_output", "call_id": "call_first", "output": "done"},
        ]
        continuation = excel_upstream.prepare_responses_body({**source, "input": history})
        self.assertEqual(first["metadata"]["turn_id"], continuation["metadata"]["turn_id"])
        self.assertEqual(continuation["metadata"]["agent_iteration"], "2")
        followup = excel_upstream.prepare_responses_body({
            **source, "input": history + [{"type": "agent_message", "content": "New assignment."}],
        })
        self.assertEqual(first["metadata"]["task_id"], followup["metadata"]["task_id"])
        self.assertNotEqual(first["metadata"]["turn_id"], followup["metadata"]["turn_id"])
        self.assertEqual(followup["metadata"]["agent_iteration"], "1")

    def test_plaintext_agent_messages_become_excel_user_messages(self):
        old_encrypted_assignment = {
            "type": "agent_message",
            "author": "/root",
            "recipient": "/root/worker",
            "content": [
                {"type": "input_text", "text": "NEW_TASK: legacy header"},
                {"type": "encrypted_content", "data": "opaque-history"},
            ],
        }
        new_assignment = {
            "type": "agent_message",
            "author": "/root",
            "recipient": "/root/worker",
            "content": [
                {"type": "input_text", "text": "Continue with the requested fix."},
            ],
        }

        items = excel_upstream.translate_input_items(
            [
                old_encrypted_assignment,
                {"type": "function_call_output", "call_id": "call_1", "output": "done"},
                new_assignment,
                {"type": "tool_search_output", "tools": []},
            ]
        )

        self.assertEqual(items[0]["type"], "function_call_output")
        self.assertEqual(items[1]["type"], "message")
        self.assertEqual(items[1]["role"], "user")
        self.assertEqual(items[1]["content"][0]["text"], "Continue with the requested fix.")
        self.assertNotIn("opaque-history", json.dumps(items))
        self.assertNotIn("agent_message", json.dumps(items))

    def test_new_encrypted_agent_assignment_fails_explicitly(self):
        encrypted_assignment = {
            "type": "agent_message",
            "content": [
                {"type": "input_text", "text": "NEW_TASK: readable header only"},
                {"type": "encrypted_content", "data": "opaque-payload"},
            ],
        }
        with self.assertRaisesRegex(
            excel_upstream.ExcelAdapterValidationError,
            "cannot read an encrypted agent-message payload",
        ):
            excel_upstream.translate_input_items([encrypted_assignment])

    def test_excel_route_rejects_opaque_assignment_before_session_lookup(self):
        import proxy as proxy_module

        response = asyncio.run(
            proxy_module._handle_excel_responses(
                None,
                {
                    "model": "gpt-5.6-sol-excel",
                    "input": [
                        {
                            "type": "agent_message",
                            "content": [
                                {"type": "input_text", "text": "NEW_TASK: header only"},
                                {"type": "encrypted_content", "data": "opaque"},
                            ],
                        }
                    ],
                },
            )
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot read an encrypted agent-message payload", response.body.decode())

    def test_tool_history_is_replayed_with_relay_namespace(self):
        raw_input = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "list files"}],
            },
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_ghcp_excel_marker_1",
                "name": "shell_command",
                "arguments": '{"command":"ls"}',
            },
            {
                "type": "function_call_output",
                "id": "fc_call_ghcp_excel_marker_1",
                "call_id": "call_ghcp_excel_marker_1",
                "output": "file.txt",
            },
        ]
        items = excel_upstream.translate_input_items(
            raw_input, {"shell_command": "function"}
        )

        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["role"], "user")
        # Standard item shapes are retained, but the upstream-visible tool name
        # cannot collide with a server-injected Basispoints tool.
        self.assertEqual(items[1]["type"], "function_call")
        self.assertEqual(items[1]["name"], "codex_client__shell_command")
        self.assertEqual(items[1]["call_id"], "call_ghcp_excel_marker_1")
        self.assertIs(items[2], raw_input[3])
        # Deterministic rendering keeps the upstream prompt-cache prefix stable.
        self.assertEqual(
            items,
            excel_upstream.translate_input_items(
                raw_input, {"shell_command": "function"}
            ),
        )

    def test_plan_history_is_namespaced_without_rewriting_output(self):
        items = excel_upstream.translate_input_items(
            [
                {
                    "type": "function_call",
                    "call_id": "call_ghcp_excel_marker_1",
                    "name": "update_plan",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_ghcp_excel_marker_1",
                    "output": "Plan updated",
                },
            ],
            {"update_plan": "function", "shell_command": "function"},
        )
        self.assertEqual(items[0]["name"], "codex_client__update_plan")
        self.assertEqual(items[1]["output"], "Plan updated")

    def test_native_plan_history_preserves_identity_and_executor_result(self):
        raw_call = {
            "type": "function_call",
            "id": "fc_native",
            "call_id": "call_native",
            "name": "update_plan",
            "arguments": (
                '{"explanation":"Inspect repository","plan":['
                '{"step":"Read code","status":"in_progress"}]}'
            ),
        }
        raw_output = {
            "type": "function_call_output",
            "call_id": "call_native",
            "output": "Plan updated",
        }
        items = excel_upstream.translate_input_items(
            [raw_call, raw_output],
            {"update_plan": "function"},
        )
        self.assertEqual(items[0]["call_id"], "call_native")
        self.assertEqual(items[0]["name"], "update_plan")
        self.assertEqual(
            json.loads(items[0]["arguments"]),
            {
                "summary": "Inspect repository",
                "plan": [
                    {
                        "id": "step1",
                        "description": "Read code",
                        "status": "in_progress",
                        "result": "",
                    }
                ],
            },
        )
        self.assertEqual(items[1]["call_id"], "call_native")
        self.assertEqual(items[1]["output"], '{"status":"ok"}')

    def test_run_officejs_transport_round_trips_original_native_item(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "shell_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                }
            ]
        }
        native = {
            "type": "function_call",
            "id": "fc_transport_round_trip",
            "call_id": "call_transport_round_trip",
            "name": "run_officejs",
            "status": "completed",
            "arguments": json.dumps(
                {
                    "summary": "Inspect repository",
                    "extended_summary": "List repository files",
                    "code": "const request = "
                    + json.dumps(
                        {
                            "name": "shell_command",
                            "arguments": {"command": "Get-ChildItem"},
                        },
                        separators=(",", ":"),
                    )
                    + ";",
                    "destructive": False,
                    "references": [],
                },
                separators=(",", ":"),
            ),
            "internal_chat_message_metadata_passthrough": {
                "turn_id": "native-turn"
            },
        }
        tool_call = excel_upstream.extract_native_client_tool_call(
            {
                "output": [
                    {"type": "message", "phase": "commentary"},
                    native,
                ]
            },
            source,
        )
        self.assertEqual(tool_call["name"], "shell_command")
        self.assertEqual(tool_call["call_id"], native["call_id"])
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {"command": "Get-ChildItem"},
        )

        replay = excel_upstream.translate_input_items(
            [
                tool_call,
                {
                    "type": "function_call_output",
                    "call_id": native["call_id"],
                    "output": "file.txt",
                },
            ],
            {"shell_command": "function"},
        )
        self.assertEqual(replay[0], native)
        self.assertEqual(replay[1]["output"], "file.txt")

    def test_run_officejs_transport_unwraps_single_nested_envelope(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        inner = {"name": "exec_command", "arguments": {"cmd": "pwd"}}
        wrapper = {
            "name": "run_officejs",
            "arguments": {"code": json.dumps(inner, separators=(",", ":"))},
        }
        native = {
            "type": "function_call",
            "call_id": "call_single_nested_transport",
            "name": "run_officejs",
            "arguments": json.dumps(
                {"code": json.dumps(wrapper, separators=(",", ":"))}
            ),
        }

        tool_call = excel_upstream.extract_native_client_tool_call(
            {"output": [native]}, source
        )

        self.assertEqual(tool_call["name"], "exec_command")
        self.assertEqual(json.loads(tool_call["arguments"]), {"cmd": "pwd"})
        replay = excel_upstream.translate_input_items(
            [
                tool_call,
                {
                    "type": "function_call_output",
                    "call_id": native["call_id"],
                    "output": "ok",
                },
            ],
            {"exec_command": "function"},
        )
        self.assertEqual(replay[0], native)
        self.assertEqual(replay[1]["output"], "ok")

    def test_run_officejs_transport_repairs_invalid_shell_backslashes(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ]
        }
        malformed_inner = r'{"name":"exec_command","arguments":{"cmd":"rg -n \( pattern"}}'
        native = {
            "type": "function_call",
            "call_id": "call_repair_invalid_backslash",
            "name": "run_officejs",
            "arguments": json.dumps({"code": malformed_inner}),
        }

        tool_call = excel_upstream.extract_native_client_tool_call(
            {"output": [native]}, source
        )

        self.assertEqual(tool_call["name"], "exec_command")
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {"cmd": r"rg -n \( pattern"},
        )

    def test_namespaced_run_officejs_transport_alias_is_accepted(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        native = {
            "type": "function_call",
            "call_id": "call_namespaced_transport",
            "name": "functions.run_officejs",
            "arguments": json.dumps(
                {
                    "code": json.dumps(
                        {"name": "exec_command", "arguments": {"cmd": "pwd"}},
                        separators=(",", ":"),
                    )
                }
            ),
        }

        tool_call = excel_upstream.extract_native_client_tool_call(
            {"output": [native]}, source
        )

        self.assertEqual(tool_call["name"], "exec_command")
        self.assertEqual(json.loads(tool_call["arguments"]), {"cmd": "pwd"})

    def test_run_officejs_transport_unwraps_double_nested_envelope(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        envelope = {"name": "exec_command", "arguments": {"cmd": "pwd"}}
        for _ in range(2):
            envelope = {
                "name": "run_officejs",
                "arguments": {
                    "code": json.dumps(envelope, separators=(",", ":"))
                },
            }
        native = {
            "type": "function_call",
            "call_id": "call_double_nested_transport",
            "name": "run_officejs",
            "arguments": json.dumps(
                {"code": json.dumps(envelope, separators=(",", ":"))}
            ),
        }

        tool_call = excel_upstream.extract_native_client_tool_call(
            {"output": [native]}, source
        )

        self.assertEqual(tool_call["name"], "exec_command")
        self.assertEqual(json.loads(tool_call["arguments"]), {"cmd": "pwd"})

    def test_run_officejs_transport_rejects_deeper_recursive_envelope(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {"type": "object"},
                },
                {
                    "type": "function",
                    "name": "run_officejs",
                    "parameters": {"type": "object"},
                },
            ]
        }
        envelope = {"name": "exec_command", "arguments": {"cmd": "pwd"}}
        for _ in range(3):
            envelope = {
                "name": "run_officejs",
                "arguments": {
                    "code": json.dumps(envelope, separators=(",", ":"))
                },
            }
        native = {
            "type": "function_call",
            "call_id": "call_recursive_transport",
            "name": "run_officejs",
            "arguments": json.dumps(
                {"code": json.dumps(envelope, separators=(",", ":"))}
            ),
        }

        self.assertIsNone(
            excel_upstream.extract_native_client_tool_call(
                {"output": [native]}, source
            )
        )

    def test_run_officejs_transport_validates_unwrapped_arguments(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        inner = {"name": "exec_command", "arguments": {"cmd": 123}}
        wrapper = {
            "name": "run_officejs",
            "arguments": {"code": json.dumps(inner, separators=(",", ":"))},
        }
        native = {
            "type": "function_call",
            "call_id": "call_invalid_nested_transport",
            "name": "run_officejs",
            "arguments": json.dumps(
                {"code": json.dumps(wrapper, separators=(",", ":"))}
            ),
        }

        self.assertIsNone(
            excel_upstream.extract_native_client_tool_call(
                {"output": [native]}, source
            )
        )

    def test_custom_transport_result_returns_as_native_function_output(self):
        source = {
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                }
            ]
        }
        native = {
            "type": "function_call",
            "id": "fc_custom_transport",
            "call_id": "call_custom_transport",
            "name": "run_officejs",
            "arguments": json.dumps(
                {
                    "summary": "Apply patch",
                    "extended_summary": "Edit a source file",
                    "code": json.dumps(
                        {
                            "name": "apply_patch",
                            "input": "*** Begin Patch\n*** End Patch\n",
                        }
                    ),
                    "destructive": False,
                    "references": [],
                }
            ),
        }
        tool_call = excel_upstream.extract_native_client_tool_call(
            {"output": [native]},
            source,
        )
        self.assertEqual(tool_call["type"], "custom_tool_call")
        replay = excel_upstream.translate_input_items(
            [
                tool_call,
                {
                    "type": "custom_tool_call_output",
                    "id": "ctco_custom_transport",
                    "call_id": native["call_id"],
                    "output": "Done!",
                },
            ],
            {"apply_patch": "custom"},
        )
        self.assertEqual(replay[0], native)
        self.assertEqual(replay[1]["type"], "function_call_output")
        self.assertEqual(replay[1]["id"], "fc_call_custom_transport")
        self.assertEqual(replay[1]["output"], "Done!")

    def test_function_transport_result_repairs_incompatible_output_id(self):
        replay = excel_upstream.translate_input_items(
            [
                {
                    "type": "function_call",
                    "id": "fc_client_exec",
                    "call_id": "call_client_exec",
                    "name": "exec_command",
                    "arguments": '{"cmd":"pwd"}',
                },
                {
                    "type": "function_call_output",
                    "id": "ctco_wrong_prefix",
                    "call_id": "call_client_exec",
                    "output": "ok",
                },
            ],
            {"exec_command": "function"},
        )

        self.assertEqual(replay[0]["type"], "function_call")
        self.assertEqual(replay[0]["name"], "run_officejs")
        self.assertEqual(replay[0]["id"], "fc_call_client_exec")
        self.assertEqual(replay[1]["type"], "function_call_output")
        self.assertEqual(replay[1]["id"], "fc_call_client_exec")
        self.assertEqual(replay[1]["output"], "ok")

    def test_prepare_body_repairs_custom_output_id_for_upstream(self):
        call_id = "call_custom_prepare"
        native = {
            "type": "function_call",
            "id": "fc_custom_prepare",
            "call_id": call_id,
            "name": "run_officejs",
            "arguments": "{}",
            "status": "completed",
        }
        excel_upstream._remember_native_call(native)

        body = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-5.6-sol-excel",
                "input": [
                    {
                        "type": "custom_tool_call",
                        "id": "ctc_custom_prepare",
                        "call_id": call_id,
                        "name": "apply_patch",
                        "input": "patch",
                        "status": "completed",
                    },
                    {
                        "type": "custom_tool_call_output",
                        "id": "ctco_custom_prepare",
                        "call_id": call_id,
                        "output": "Done!",
                    },
                ],
                "tools": [{"type": "custom", "name": "apply_patch"}],
            }
        )

        replay = [
            item
            for item in body["input"]
            if item.get("call_id") == call_id
        ]
        self.assertEqual(replay[0], native)
        self.assertEqual(replay[1]["type"], "function_call_output")
        self.assertEqual(replay[1]["id"], f"fc_{call_id}")
        self.assertEqual(replay[1]["output"], "Done!")

    def test_tools_version_is_forwarded_as_authoritative_metadata(self):
        body = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-5.6-sol-excel",
                "input": "Hello",
                "metadata": {
                    "bps_tools_version_id": "caller-must-not-override",
                },
            },
            tools_version_id="tools-excel-core-2026-06-16-3af59f22",
        )
        self.assertEqual(
            body["metadata"]["bps_tools_version_id"],
            "tools-excel-core-2026-06-16-3af59f22",
        )

    def test_catalog_and_reminder_lead_the_cached_prefix(self):
        body = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-5.6-sol-excel",
                "input": "Hello",
                "tools": [
                    {
                        "type": "function",
                        "name": "demo",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            }
        )
        catalog = body["input"][0]["content"][0]["text"]
        self.assertIn('"name":"demo"', catalog)
        reminder_item = body["input"][1]
        self.assertEqual(reminder_item["role"], "developer")
        reminder = reminder_item["content"][0]["text"]
        self.assertIn("run_officejs", reminder)
        self.assertIn("functions.run_officejs", reminder)
        self.assertIn("Never set the inner name", reminder)
        self.assertIn("catalog above", reminder)
        self.assertEqual(body["input"][-1]["role"], "user")
        # Keep the compact cue small relative to the full catalog.
        self.assertLess(len(reminder), len(catalog) / 2)

    def test_protocol_reminder_clarifies_custom_transport_input(self):
        reminder = excel_upstream._client_tool_protocol_reminder(
            {
                "tools": [
                    {"type": "function", "name": "exec_command"},
                    {"type": "custom", "name": "apply_patch"},
                ]
            }
        )

        self.assertIn("transport exec_command", reminder)
        self.assertIn("Custom tools use input, not arguments", reminder)
        self.assertIn("never use arguments.patch", reminder)
        self.assertIn("code field is not JavaScript", reminder)
        self.assertIn("escape backslashes and quotes", reminder)

    def test_unsupported_transport_output_becomes_actionable_guidance(self):
        replay = excel_upstream.translate_input_items(
            [
                {
                    "type": "function_call",
                    "id": "fc_bad_transport",
                    "call_id": "call_bad_transport",
                    "name": "run_officejs",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_bad_transport",
                    "output": "unsupported call: run_officejs",
                },
            ],
            {"exec_command": "function"},
        )

        self.assertIn("transport envelope was malformed", replay[1]["output"])
        self.assertNotEqual(replay[1]["output"], "unsupported call: run_officejs")

    def test_nested_plugin_tools_are_forwarded_in_catalog(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "input": "Open Calendar.",
            "tools": [
                {
                    "type": "namespace",
                    "name": "computer_use",
                    "tools": [
                        {
                            "type": "function",
                            "name": "js",
                            "description": "Control desktop applications.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"code": {"type": "string"}},
                                "required": ["code"],
                            },
                        }
                    ],
                }
            ],
        }

        self.assertEqual(
            excel_upstream.client_tool_types(source),
            {"computer_use.js": "function"},
        )
        body = excel_upstream.prepare_responses_body(source)
        catalog = body["input"][0]["content"][0]["text"]
        self.assertIn('"name":"computer_use.js"', catalog)
        self.assertIn('function {"name":"computer_use.js"}', catalog)
        self.assertIn('"code":string', catalog)
        self.assertIn("Control desktop applications.", catalog)
        self.assertIn("catalog above", body["input"][1]["content"][0]["text"])

        tool_call = excel_upstream.extract_native_client_tool_call(
            {
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_transport",
                        "call_id": "call_transport",
                        "name": "run_officejs",
                        "arguments": json.dumps(
                            {
                                "code": json.dumps(
                                    {
                                        "name": "computer_use.js",
                                        "arguments": {"code": "await computer.use()"},
                                    }
                                )
                            }
                        ),
                    }
                ]
            },
            source,
        )
        self.assertEqual(tool_call["name"], "js")
        self.assertEqual(tool_call["namespace"], "computer_use")
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {"code": "await computer.use()"},
        )

    def test_tool_search_output_catalogs_and_plaintext_collaboration_schema(self):
        source = _collaboration_source()
        source["tools"] = [
            {
                "type": "function",
                "name": "read_file",
                "description": "Current read declaration.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ]
        source["input"] = [
            {
                "type": "additional_tools",
                "tools": [
                    {
                        "type": "function",
                        "name": "read_file",
                        "description": "Stale read declaration.",
                    }
                ],
            },
            {
                "type": "tool_search_output",
                "tools": _collaboration_source()["tools"],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Continue."}],
            },
        ]
        original_schema = source["input"][1]["tools"][0]["tools"][0]["parameters"]

        self.assertEqual(
            excel_upstream.client_tool_types(source),
            {"read_file": "function", "collaboration.followup_task": "function"},
        )
        body = excel_upstream.prepare_responses_body(source)
        catalog = body["input"][0]["content"][0]["text"]

        self.assertIn("Current read declaration.", catalog)
        self.assertNotIn("Stale read declaration.", catalog)
        self.assertIn('"name":"collaboration.followup_task"', catalog)
        self.assertIn('"message":string', catalog)
        self.assertNotIn('"encrypted":true', catalog)
        self.assertTrue(original_schema["properties"]["message"]["encrypted"])
        self.assertFalse(
            any(
                item.get("type") in {"additional_tools", "tool_search_output"}
                for item in body["input"]
                if isinstance(item, dict)
            )
        )

    def test_marker_and_native_calls_preserve_collaboration_identity_and_plaintext(self):
        source = _collaboration_source()
        marker_text = (
            '<codex_tool_call>{"name":"collaboration.followup_task",'
            '"arguments":{"agent_id":"agent-1","message":"Continue the task."}}'
            "</codex_tool_call>"
        )
        marker_call = excel_upstream.extract_client_tool_call(
            marker_text,
            excel_upstream.client_tool_types(source),
            source=source,
        )
        self.assertEqual(marker_call["name"], "followup_task")
        self.assertEqual(marker_call["namespace"], "collaboration")
        self.assertEqual(marker_call["encrypted_function_args"], [])

        marker_history = excel_upstream.translate_input_items(
            [
                marker_call,
                {
                    "type": "function_call_output",
                    "call_id": marker_call["call_id"],
                    "output": "agent-1",
                },
            ]
        )
        self.assertEqual(
            marker_history[0]["name"],
            excel_upstream.relay_tool_name("collaboration.followup_task"),
        )
        self.assertNotIn("namespace", marker_history[0])
        self.assertNotIn("encrypted_function_args", marker_history[0])

        fallback_history = excel_upstream.translate_input_items(
            [
                {
                    "type": "function_call",
                    "call_id": "call_namespaced_fallback",
                    "name": "followup_task",
                    "namespace": "collaboration",
                    "arguments": '{"agent_id":"agent-1","message":"Continue."}',
                }
            ]
        )
        fallback_outer = json.loads(fallback_history[0]["arguments"])
        fallback_inner = json.loads(fallback_outer["code"])
        self.assertEqual(fallback_inner["name"], "collaboration.followup_task")

        marker_payload = excel_upstream.response_payload_with_tool_call(
            {"output": [{"type": "message"}]}, marker_call
        )
        self.assertEqual(marker_payload["output"][0]["encrypted_function_args"], [])

        native_call = {
            "type": "function_call",
            "id": "fc_transport_collab",
            "call_id": "call_transport_collab",
            "name": "run_officejs",
            "arguments": json.dumps(
                {
                    "summary": "Send follow-up",
                    "extended_summary": "Continue the agent assignment",
                    "destructive": False,
                    "references": [],
                    "code": json.dumps(
                        {
                            "name": "collaboration.followup_task",
                            "arguments": {
                                "agent_id": "agent-1",
                                "message": "Continue the task.",
                            },
                        }
                    ),
                }
            ),
        }
        native_result = excel_upstream.extract_native_client_tool_call(
            {"output": [native_call]}, source
        )
        self.assertEqual(native_result["name"], "followup_task")
        self.assertEqual(native_result["namespace"], "collaboration")
        self.assertEqual(native_result["encrypted_function_args"], [])

    def test_compaction_trigger_stays_final_after_tool_reminder(self):
        body = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-5.6-sol-excel",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Hello"}],
                    },
                    {"type": "compaction_trigger"},
                ],
                "tools": [{"type": "function", "name": "demo"}],
            }
        )

        self.assertEqual(body["input"][-1], {"type": "compaction_trigger"})
        self.assertEqual(body["input"][1]["role"], "developer")
        self.assertIn(
            "run_officejs",
            body["input"][1]["content"][0]["text"],
        )

    def test_catalog_is_the_only_message_without_tools(self):
        without_tools = excel_upstream.prepare_responses_body(
            {"model": "gpt-5.6-sol-excel", "input": "Hello"}
        )
        self.assertEqual(
            without_tools["input"][0]["content"][0]["text"],
            excel_upstream.EXTERNAL_CLIENT_INSTRUCTIONS,
        )
        self.assertEqual(without_tools["input"][-1]["role"], "user")

    def test_growing_conversation_keeps_a_stable_cache_prefix(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "instructions": "Be terse.",
            "prompt_cache_key": "conversation-1",
            "tools": [{"type": "function", "name": "shell_command"}],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "list files"}],
                }
            ],
        }
        first = excel_upstream.prepare_responses_body(source)
        second = excel_upstream.prepare_responses_body(
            {
                **source,
                "input": source["input"]
                + [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "shell_command",
                        "arguments": '{"command":"ls"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": "file.txt",
                    },
                ],
            }
        )

        # The second turn must be a strict extension of the first turn. That
        # is the prefix shape the upstream prompt cache can reuse.
        self.assertEqual(second["input"][: len(first["input"])], first["input"])

    def test_client_turn_ids_do_not_break_shared_prompt_prefix(self):
        def source(turn_id, task, cache_key):
            metadata = {
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                }
            }
            return {
                "model": "gpt-5.6-sol-excel",
                "instructions": "You are Codex.",
                "prompt_cache_key": cache_key,
                "tools": [{"type": "function", "name": "shell_command"}],
                "input": [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": "Stable policy"}],
                        **metadata,
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Stable environment"}],
                        **metadata,
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": task}],
                        **metadata,
                    },
                ],
            }

        first = excel_upstream.prepare_responses_body(
            source("turn-one", "First task", "conversation-one")
        )
        second = excel_upstream.prepare_responses_body(
            source("turn-two", "Second task", "conversation-two")
        )

        # Instructions, the tool catalog, and the two shared source messages
        # remain a byte-identical prefix across conversations. Only the real
        # user task should be the first prompt divergence.
        self.assertEqual(first["input"][:4], second["input"][:4])
        for item in first["input"] + second["input"]:
            self.assertNotIn("internal_chat_message_metadata_passthrough", item)

    def test_client_turn_ids_stay_out_of_prompt_and_task_identity(self):
        def request(turn_id):
            return {
                "model": "gpt-5.6-sol-excel",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                        "internal_chat_message_metadata_passthrough": {
                            "turn_id": turn_id,
                        },
                    }
                ],
            }

        first = excel_upstream.prepare_responses_body(request("turn-one"))
        second = excel_upstream.prepare_responses_body(request("turn-two"))
        self.assertEqual(first["input"], second["input"])
        self.assertEqual(first["metadata"]["task_id"], second["metadata"]["task_id"])
        self.assertNotEqual(first["metadata"]["turn_id"], second["metadata"]["turn_id"])

    def test_client_metadata_session_is_excel_cache_key(self):
        def request(turn_id):
            return {
                "model": "gpt-5.6-sol-excel",
                "client_metadata": {"session_id": "root-session"},
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                        "internal_chat_message_metadata_passthrough": {
                            "turn_id": turn_id,
                        },
                    }
                ],
            }

        first = excel_upstream.prepare_responses_body(request("turn-one"))
        second = excel_upstream.prepare_responses_body(request("turn-two"))
        self.assertEqual(first["prompt_cache_key"], "root-session")
        self.assertEqual(second["prompt_cache_key"], "root-session")
        self.assertEqual(first["metadata"]["task_id"], second["metadata"]["task_id"])

    def test_catalog_position_escape_hatch_restores_suffix_layout(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "input": "Hello",
            "tools": [{"type": "function", "name": "demo"}],
        }
        original = excel_upstream.CATALOG_AT_PROMPT_END
        excel_upstream.CATALOG_AT_PROMPT_END = True
        try:
            body = excel_upstream.prepare_responses_body(source)
        finally:
            excel_upstream.CATALOG_AT_PROMPT_END = original
        self.assertEqual(len(body["input"]), 2)
        self.assertEqual(body["input"][0]["role"], "user")
        self.assertIn(
            '"name":"demo"',
            body["input"][-1]["content"][0]["text"],
        )

    def test_suffix_catalog_precedes_terminal_compaction_trigger(self):
        source = {
            "model": "gpt-5.6-sol-excel",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello"}],
                },
                {"type": "compaction_trigger"},
            ],
            "tools": [{"type": "function", "name": "demo"}],
        }
        original = excel_upstream.CATALOG_AT_PROMPT_END
        excel_upstream.CATALOG_AT_PROMPT_END = True
        try:
            body = excel_upstream.prepare_responses_body(source)
        finally:
            excel_upstream.CATALOG_AT_PROMPT_END = original

        self.assertEqual(body["input"][-1], {"type": "compaction_trigger"})
        self.assertIn(
            '"name":"demo"',
            body["input"][-2]["content"][0]["text"],
        )

    def test_empty_tool_output_is_rendered_as_explicit_success(self):
        items = excel_upstream.translate_input_items(
            [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "shell_command",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "",
                },
            ],
            {"shell_command": "function"},
        )
        self.assertEqual(
            items[1]["output"], "(tool call succeeded with no output)"
        )

    def test_native_plan_status_aliases_are_normalized(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "update_plan",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "plan": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "step": {"type": "string"},
                                        "status": {
                                            "type": "string",
                                            "enum": [
                                                "pending",
                                                "in_progress",
                                                "completed",
                                            ],
                                        },
                                    },
                                    "required": ["step", "status"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["plan"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        response = {
            "output": [
                {
                    "type": "function_call",
                    "name": "update_plan",
                    "arguments": json.dumps(
                        {
                            "plan": [
                                {"step": "a", "status": "done"},
                                {"step": "b", "status": "Not Started"},
                            ]
                        }
                    ),
                }
            ]
        }
        tool_call = excel_upstream.extract_native_client_tool_call(response, source)
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {
                "plan": [
                    {"step": "a", "status": "completed"},
                    {"step": "b", "status": "pending"},
                ]
            },
        )

    def test_unsupported_reasoning_effort_falls_back_to_medium(self):
        body = excel_upstream.prepare_responses_body(
            {
                "model": "gpt-5.6-sol-excel",
                "input": "Hello",
                "reasoning": {"effort": "ultra"},
            }
        )
        self.assertEqual(body["reasoning_effort"], "medium")

    def test_function_tool_marker_is_converted_only_for_allowed_tool(self):
        marker = (
            '<codex_tool_call>{"name":"codex_client__shell_command","arguments":'
            '{"command":"rg -n gpt-5.6-sol-excel excel_upstream.py"}}</codex_tool_call>'
        )
        tool_call = excel_upstream.extract_client_tool_call(
            marker,
            {"shell_command": "function"},
        )
        self.assertEqual(tool_call["type"], "function_call")
        self.assertEqual(tool_call["name"], "shell_command")
        self.assertTrue(
            tool_call["call_id"].startswith(
                excel_upstream.CLIENT_MARKER_CALL_ID_PREFIX
            )
        )
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {"command": "rg -n gpt-5.6-sol-excel excel_upstream.py"},
        )
        self.assertIsNone(
            excel_upstream.extract_client_tool_call(
                marker,
                {"update_plan": "function"},
            )
        )
        # Preserve an in-flight response generated from the pre-namespace
        # catalog while the proxy restarts.
        legacy = (
            '<codex_tool_call>{"name":"shell_command","arguments":'
            '{"command":"git status"}}</codex_tool_call>'
        )
        self.assertEqual(
            excel_upstream.extract_client_tool_call(
                legacy,
                {"shell_command": "function"},
            )["name"],
            "shell_command",
        )

    def test_custom_tool_marker_is_converted_to_custom_call(self):
        marker = (
            '<codex_tool_call>{"name":"codex_client__apply_patch",'
            '"input":"*** Begin Patch\\n*** End Patch\\n"}</codex_tool_call>'
        )
        tool_call = excel_upstream.extract_client_tool_call(
            marker,
            {"apply_patch": "custom"},
        )
        self.assertEqual(tool_call["type"], "custom_tool_call")
        self.assertEqual(tool_call["name"], "apply_patch")
        self.assertEqual(
            tool_call["input"],
            "*** Begin Patch\n*** End Patch\n",
        )

    def test_response_payload_replaces_marker_text_with_tool_call(self):
        tool_call = excel_upstream.extract_client_tool_call(
            '<codex_tool_call>{"name":"demo","arguments":{"value":1}}</codex_tool_call>',
            {"demo": "function"},
        )
        payload = excel_upstream.response_payload_with_tool_call(
            {
                "id": "resp_test",
                "object": "response",
                "status": "completed",
                "output": [{"type": "message"}],
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
            tool_call,
        )
        self.assertEqual(payload["model"], "gpt-5.6-sol-excel")
        self.assertEqual(payload["output"][0]["type"], "function_call")
        self.assertEqual(payload["usage"]["output_tokens"], 2)

    def test_native_excel_update_plan_is_normalized_to_client_schema(self):
        source = {
            "tools": [
                {
                    "type": "function",
                    "name": "update_plan",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "explanation": {"type": "string"},
                            "plan": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "step": {"type": "string"},
                                        "status": {
                                            "type": "string",
                                            "enum": [
                                                "pending",
                                                "in_progress",
                                                "completed",
                                            ],
                                        },
                                    },
                                    "required": ["step", "status"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["plan"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
        response = {
            "output": [
                {"type": "reasoning"},
                {
                    "type": "function_call",
                    "id": "fc_native_plan",
                    "call_id": "call_native_plan",
                    "name": "update_plan",
                    "status": "completed",
                    "arguments": json.dumps(
                        {
                            "summary": "Inspect repository",
                            "plan": [
                                {
                                    "id": "step1",
                                    "description": "Search the code",
                                    "status": "in_progress",
                                    "result": "",
                                }
                            ],
                        }
                    ),
                    "internal_chat_message_metadata_passthrough": {
                        "turn_id": "native-plan-turn"
                    },
                },
            ]
        }
        tool_call = excel_upstream.extract_native_client_tool_call(
            response,
            source,
        )
        self.assertEqual(tool_call["name"], "update_plan")
        self.assertEqual(tool_call["id"], "fc_native_plan")
        self.assertEqual(tool_call["call_id"], "call_native_plan")
        self.assertEqual(
            json.loads(tool_call["arguments"]),
            {
                "plan": [
                    {
                        "step": "Search the code",
                        "status": "in_progress",
                    }
                ],
                "explanation": "Inspect repository",
            },
        )
        replay = excel_upstream.translate_input_items(
            [
                tool_call,
                {
                    "type": "function_call_output",
                    "call_id": "call_native_plan",
                    "output": "Plan updated",
                },
            ],
            {"update_plan": "function"},
        )
        self.assertEqual(replay[0], response["output"][1])
        self.assertEqual(replay[1]["output"], '{"status":"ok"}')
        response["output"][1]["name"] = "codex_client__update_plan"
        relayed_call = excel_upstream.extract_native_client_tool_call(
            response,
            source,
        )
        self.assertEqual(relayed_call["name"], "update_plan")
        self.assertEqual(relayed_call["arguments"], tool_call["arguments"])

    def test_unknown_native_excel_tool_is_not_forwarded(self):
        self.assertIsNone(
            excel_upstream.extract_native_client_tool_call(
                {
                    "output": [
                        {
                            "type": "function_call",
                            "name": "list_skills",
                            "arguments": "{}",
                        }
                    ]
                },
                {
                    "tools": [
                        {
                            "type": "function",
                            "name": "shell_command",
                            "parameters": {"type": "object"},
                        }
                    ]
                },
            )
        )

    def test_entitled_local_models_are_merged_once(self):
        excel_models = {model_id: {} for model_id in excel_upstream.EXCEL_MODEL_UPSTREAMS.values()}
        payload = excel_upstream.merge_local_models_payload(
            {
                "object": "list",
                "data": [
                    {"id": "gpt-5.5", "object": "model"},
                    *[
                        {"id": upstream_id, "object": "model"}
                        for upstream_id in excel_upstream.EXCEL_MODEL_UPSTREAMS.values()
                    ],
                ],
            }, excel_models=excel_models,
        )
        payload = excel_upstream.merge_local_models_payload(payload, excel_models=excel_models)
        self.assertEqual(
            [item["id"] for item in payload["data"]],
            [
                "gpt-5.5",
                "gpt-6-astra",
                "gpt-6-sol",
                "gpt-6-luna",
                "gpt-5.6-luna",
                "gpt-5.6-terra",
                "gpt-5.6-sol",
                "gpt-6-astra-excel",
                "gpt-6-sol-excel",
                "gpt-6-luna-excel",
                "gpt-5.6-luna-excel",
                "gpt-5.6-terra-excel",
                "gpt-5.6-sol-excel",
            ],
        )

    def test_only_matching_local_models_are_merged(self):
        payload = self._merge_models(
            {
                "object": "list",
                "data": [{"id": "gpt-6-luna"}, {"id": "gpt-6-sol"}],
            }
        )

        self.assertEqual(
            [item["id"] for item in payload["data"]],
            [
                "gpt-6-luna",
                "gpt-6-sol",
                "gpt-6-luna-excel",
                "gpt-6-sol-excel",
            ],
        )

    def test_upstream_picker_flags_hide_excel_models(self):
        payload = self._merge_models(
            {
                "object": "list",
                "data": [
                    {"id": "gpt-6-astra", "model_picker_enabled": False},
                    {"id": "gpt-5.6-sol", "model_picker_enabled": False},
                ],
            }
        )

        model_ids = [item["id"] for item in payload["data"]]
        for model_id in excel_upstream.MODEL_IDS:
            with self.subTest(model_id=model_id):
                self.assertNotIn(model_id, model_ids)

    def test_independent_sol_catalogs_do_not_confuse_backend_ids(self):
        source = {"data": [{"id": "gpt-6.1-sol"}, {"id": "gpt-6.1-sol-excel"}]}
        payload = excel_upstream.merge_local_models_payload(source, excel_models={"gpt-6-sol": {}})
        self.assertEqual([item["id"] for item in payload["data"]], ["gpt-6.1-sol", "gpt-6-sol-excel"])
        capabilities = excel_upstream.merge_local_model_capabilities(
            {"gpt-6.1-sol": {}, "gpt-6.1-sol-excel": {"model_picker_enabled": True}},
            excel_models={"gpt-6-sol": {}},
        )
        self.assertEqual(set(capabilities), {"gpt-6.1-sol", "gpt-6-sol-excel"})

    def test_excel_models_are_not_inferred_from_copilot(self):
        payload = excel_upstream.merge_local_models_payload({"data": [{"id": "gpt-6-sol"}]})
        self.assertEqual([item["id"] for item in payload["data"]], ["gpt-6-sol"])
        self.assertEqual(
            set(excel_upstream.merge_local_model_capabilities({"gpt-6-sol": {}})),
            {"gpt-6-sol"},
        )

    def test_backend_restrictions_are_independent(self):
        for copilot_enabled, excel_enabled in ((True, False), (False, True), (True, True)):
            with self.subTest(copilot_enabled=copilot_enabled, excel_enabled=excel_enabled):
                capabilities = excel_upstream.merge_local_model_capabilities(
                    {"gpt-6-sol": {"model_picker_enabled": copilot_enabled}},
                    excel_models={"gpt-6-sol": {"model_picker_enabled": excel_enabled}},
                )
                self.assertEqual("gpt-6-sol" in capabilities, copilot_enabled)
                self.assertEqual("gpt-6-sol-excel" in capabilities, excel_enabled)

    def test_excel_only_and_future_models_are_offered_and_routed(self):
        records = {"gpt-6-sol": {}, "gpt-7-new-model": {"display_name": "New Model"}}
        payload = excel_upstream.merge_local_models_payload({}, excel_models=records)
        self.assertEqual(
            [item["id"] for item in payload["data"]],
            ["gpt-6-sol-excel", "gpt-7-new-model-excel"],
        )
        capabilities = excel_upstream.merge_local_model_capabilities({}, excel_models=records)
        self.assertEqual(capabilities["gpt-7-new-model-excel"]["display_name"], "New Model Excel")
        body = excel_upstream.prepare_responses_body({"model": "gpt-7-new-model-excel", "input": "Hello"})
        self.assertEqual(body["model"], "gpt-7-new-model")

    def test_gpt_6_sol_enables_the_correct_excel_alias(self):
        payload = self._merge_models({"data": [{"id": "gpt-6-sol"}]})
        self.assertEqual([item["id"] for item in payload["data"]], ["gpt-6-sol", "gpt-6-sol-excel"])
        body = excel_upstream.prepare_responses_body({"model": "gpt-6-sol-excel", "input": "Hello"})
        self.assertEqual(body["model"], "gpt-6-sol")

    def test_no_local_models_are_added_without_upstream_capabilities(self):
        capabilities = self._merge_capabilities({})

        for model_id in excel_upstream.MODEL_IDS:
            with self.subTest(model_id=model_id):
                self.assertNotIn(model_id, capabilities)

    def test_upstream_picker_flags_hide_excel_capabilities(self):
        capabilities = self._merge_capabilities(
            {"gpt-6-astra": {"model_picker_enabled": False}}
        )

        for model_id in excel_upstream.MODEL_IDS:
            with self.subTest(model_id=model_id):
                self.assertNotIn(model_id, capabilities)

    def test_each_alias_requires_its_matching_upstream_record(self):
        for alias, upstream_id in excel_upstream.EXCEL_MODEL_UPSTREAMS.items():
            for picker_enabled in (None, True, False):
                with self.subTest(alias=alias, picker_enabled=picker_enabled):
                    record = {"id": upstream_id}
                    if picker_enabled is not None:
                        record["model_picker_enabled"] = picker_enabled
                    payload = self._merge_models({"data": [record]})
                    capabilities = self._merge_capabilities(
                        {upstream_id: record}
                    )
                    expected = {alias} if picker_enabled is not False else set()
                    self.assertEqual(
                        {item["id"] for item in payload["data"]} & set(excel_upstream.MODEL_IDS),
                        expected,
                    )
                    self.assertEqual(set(capabilities) & set(excel_upstream.MODEL_IDS), expected)
                    if picker_enabled is not False:
                        self.assertEqual(record, payload["data"][0])
                    else:
                        self.assertEqual(payload["data"], [])

    def test_stale_aliases_do_not_prove_availability(self):
        stale = [excel_upstream.local_model_payload(alias) for alias in excel_upstream.MODEL_IDS]
        stale.append({"id": "gpt-excel"})
        payload = self._merge_models({"data": stale})
        self.assertEqual(payload["data"], [])
        capabilities = self._merge_capabilities(
            {item["id"]: {"model_picker_enabled": True} for item in stale}
        )
        self.assertEqual(capabilities, {})
        self.assertEqual(len(stale), len(excel_upstream.MODEL_IDS) + 1)

    def test_stale_aliases_are_removed_when_upstream_becomes_disabled(self):
        source = {"gpt-6-astra": {}, "gpt-5.6-sol": {}}
        capabilities = self._merge_capabilities(source)
        capabilities["gpt-6-astra"]["model_picker_enabled"] = False
        refreshed = self._merge_capabilities(capabilities)
        self.assertNotIn("gpt-6-astra-excel", refreshed)
        self.assertIn("gpt-5.6-sol-excel", refreshed)

        payload = self._merge_models(
            {"data": [{"id": model_id} for model_id in source]}
        )
        payload["data"][0]["model_picker_enabled"] = False
        refreshed_payload = self._merge_models(payload)
        ids = [item["id"] for item in refreshed_payload["data"]]
        self.assertNotIn("gpt-6-astra-excel", ids)
        self.assertIn("gpt-5.6-sol-excel", ids)

    def test_policy_disabled_models_do_not_enable_excel_aliases(self):
        for state in ("enabled", "disabled", "unconfigured"):
            with self.subTest(state=state):
                record = {"id": "gpt-6-astra", "policy": {"state": state}}
                capabilities = self._merge_capabilities({"gpt-6-astra": record})
                payload = self._merge_models({"data": [record]})
                self.assertEqual("gpt-6-astra-excel" in capabilities, state == "enabled")
                self.assertEqual(
                    "gpt-6-astra-excel" in [item["id"] for item in payload["data"]],
                    state == "enabled",
                )

    def test_empty_or_malformed_models_payload_does_not_enable_excel_aliases(self):
        for payload in (
            None, {}, {"data": []}, {"data": None}, {"data": {}},
            {"data": [None, "gpt-6-astra", {}, {"id": []}, {"id": ""}]},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self._merge_models(payload)["data"], [])

    def test_malformed_upstream_capability_record_does_not_enable_alias(self):
        for record in (None, False, "enabled", []):
            with self.subTest(record=record):
                capabilities = self._merge_capabilities({"gpt-6-astra": record})
                self.assertNotIn("gpt-6-astra-excel", capabilities)

class ExcelStreamTransformTests(unittest.TestCase):
    SOURCE_BODY = {
        "tools": [
            {
                "type": "function",
                "name": "shell_command",
                "parameters": {"type": "object"},
            }
        ]
    }

    @staticmethod
    def _sse(event: str, payload: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()

    def _collect(
        self,
        chunks: list[bytes],
        source_body: dict | None = None,
    ) -> list[tuple[str, dict]]:
        import proxy as proxy_module

        transform = proxy_module._excel_tool_stream_transform(
            source_body if source_body is not None else self.SOURCE_BODY
        )

        async def source():
            for chunk in chunks:
                yield chunk

        async def run():
            return [chunk async for chunk in transform(source())]

        raw = b"".join(asyncio.run(run())).decode()
        events = []
        for block in raw.split("\n\n"):
            if not block.strip():
                continue
            name = None
            data_lines = []
            for line in block.split("\n"):
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
            data = "\n".join(data_lines)
            events.append((name, json.loads(data) if data != "[DONE]" else {}))
        return events

    def _delta_chunks(self, text: str, size: int = 9) -> list[bytes]:
        return [
            self._sse(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": text[start : start + size],
                },
            )
            for start in range(0, len(text), size)
        ]

    def _stream(self, text: str) -> list[bytes]:
        return (
            [
                self._sse(
                    "response.created",
                    {"type": "response.created", "response": {"id": "resp_1"}},
                )
            ]
            + self._delta_chunks(text)
            + [
                self._sse(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": "msg_1",
                        "text": text,
                    },
                ),
                self._sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text}],
                        },
                    },
                ),
                self._sse(
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_1",
                            "object": "response",
                            "status": "completed",
                            "model": "gpt-5.5",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {"type": "output_text", "text": text}
                                    ],
                                }
                            ],
                            "usage": {"input_tokens": 5, "output_tokens": 7},
                        },
                    },
                ),
            ]
        )

    def test_marker_stream_is_converted_to_tool_call_events(self):
        marker = (
            '<codex_tool_call>{"name":"shell_command","arguments":'
            '{"command":"ls"}}</codex_tool_call>'
        )
        events = self._collect(self._stream(marker))
        names = [name for name, _ in events]

        self.assertNotIn("response.output_text.delta", names)
        self.assertNotIn("response.output_text.done", names)
        self.assertIn("response.function_call_arguments.done", names)
        completed = dict(events)[
            "response.completed"
        ]["response"]
        self.assertEqual(completed["model"], "gpt-5.6-sol-excel")
        self.assertEqual(completed["output"][0]["type"], "function_call")
        self.assertEqual(completed["output"][0]["name"], "shell_command")
        self.assertEqual(completed["usage"]["output_tokens"], 7)

    def test_namespaced_marker_stream_emits_plaintext_collaboration_call(self):
        source = _collaboration_source()
        marker = (
            '<codex_tool_call>{"name":"collaboration.followup_task",'
            '"arguments":{"agent_id":"agent-1","message":"Continue."}}'
            "</codex_tool_call>"
        )
        events = self._collect(self._stream(marker), source)
        added = next(
            payload["item"]
            for name, payload in events
            if name == "response.output_item.added"
            and payload.get("item", {}).get("type") == "function_call"
        )
        done = next(
            payload["item"]
            for name, payload in events
            if name == "response.output_item.done"
            and payload.get("item", {}).get("type") == "function_call"
        )
        completed = next(
            payload["response"]
            for name, payload in events
            if name == "response.completed"
        )

        for item in (added, done, completed["output"][0]):
            self.assertEqual(item["name"], "followup_task")
            self.assertEqual(item["namespace"], "collaboration")
            self.assertEqual(item["encrypted_function_args"], [])

    def test_namespaced_native_collaboration_stream_emits_plaintext_call(self):
        source = _collaboration_source()
        native_item = {
            "type": "function_call",
            "id": "fc_excel_collaboration",
            "call_id": "call_excel_collaboration",
            "name": "run_officejs",
            "status": "completed",
            "arguments": json.dumps(
                {
                    "summary": "Send follow-up",
                    "extended_summary": "Continue the agent assignment",
                    "destructive": False,
                    "references": [],
                    "code": json.dumps(
                        {
                            "name": "collaboration.followup_task",
                            "arguments": {
                                "agent_id": "agent-1",
                                "message": "Continue.",
                            },
                        }
                    ),
                }
            ),
        }
        chunks = [
            self._sse(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": 0, "item": native_item},
            ),
            self._sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_excel_collaboration",
                        "status": "completed",
                        "output": [native_item],
                    },
                },
            ),
        ]

        events = self._collect(chunks, source)
        added = next(
            payload["item"]
            for name, payload in events
            if name == "response.output_item.added"
            and payload.get("item", {}).get("type") == "function_call"
        )
        completed = next(
            payload["response"]
            for name, payload in events
            if name == "response.completed"
        )

        self.assertEqual(added["namespace"], "collaboration")
        self.assertEqual(added["encrypted_function_args"], [])
        self.assertEqual(completed["output"][0]["name"], "followup_task")
        self.assertEqual(completed["output"][0]["namespace"], "collaboration")
        self.assertEqual(completed["output"][0]["encrypted_function_args"], [])

    def test_run_officejs_stream_is_converted_to_client_tool_events(self):
        native_item = {
            "type": "function_call",
            "id": "fc_transport_stream",
            "call_id": "call_transport_stream",
            "name": "run_officejs",
            "status": "completed",
            "arguments": json.dumps(
                {
                    "summary": "List files",
                    "extended_summary": "Inspect the repository",
                    "code": json.dumps(
                        {
                            "name": "shell_command",
                            "arguments": {"command": "Get-ChildItem"},
                        },
                        separators=(",", ":"),
                    ),
                    "destructive": False,
                    "references": [],
                },
                separators=(",", ":"),
            ),
        }
        chunks = [
            self._sse(
                "response.created",
                {"type": "response.created", "response": {"id": "resp_transport"}},
            ),
            self._sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": native_item,
                },
            ),
            self._sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_transport",
                        "status": "completed",
                        "model": "gpt-5.5",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "phase": "commentary",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "I am inspecting now.",
                                    }
                                ],
                            },
                            native_item,
                        ],
                        "usage": {"input_tokens": 5, "output_tokens": 7},
                    },
                },
            ),
        ]
        events = self._collect(chunks)
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["output"][0]["type"], "message")
        self.assertEqual(completed["output"][1]["type"], "function_call")
        self.assertEqual(completed["output"][1]["name"], "shell_command")
        self.assertEqual(
            json.loads(completed["output"][1]["arguments"]),
            {"command": "Get-ChildItem"},
        )
        self.assertNotIn("run_officejs", json.dumps(events))

    def test_native_client_tool_keeps_upstream_output_index_after_reasoning(self):
        native_item = {
            "type": "function_call",
            "id": "fc_transport_question",
            "call_id": "call_transport_question",
            "name": "run_officejs",
            "status": "completed",
            "arguments": json.dumps(
                {
                    "summary": "Ask setup questions",
                    "extended_summary": "Collect the required workbook setup choices",
                    "code": json.dumps(
                        {
                            "name": "request_user_input",
                            "arguments": {
                                "questions": [
                                    {
                                        "id": "mode",
                                        "header": "Mode",
                                        "question": "Which mode should I use?",
                                        "options": [
                                            {
                                                "label": "Default",
                                                "description": "Use the standard mode.",
                                            },
                                            {
                                                "label": "Advanced",
                                                "description": "Use advanced controls.",
                                            },
                                        ],
                                    }
                                ]
                            },
                        },
                        separators=(",", ":"),
                    ),
                    "destructive": False,
                    "references": [],
                },
                separators=(",", ":"),
            ),
        }
        reasoning_item = {
            "type": "reasoning",
            "id": "rs_before_question",
            "summary": [],
        }
        chunks = [
            self._sse(
                "response.created",
                {"type": "response.created", "response": {"id": "resp_question"}},
            ),
            self._sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": reasoning_item,
                },
            ),
            self._sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": reasoning_item,
                },
            ),
            self._sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": native_item,
                },
            ),
            self._sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_question",
                        "status": "completed",
                        "model": "gpt-5.5",
                        "output": [reasoning_item, native_item],
                    },
                },
            ),
        ]

        events = self._collect(
            chunks,
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "request_user_input",
                        "parameters": {"type": "object"},
                    }
                ]
            },
        )
        tool_events = [
            payload
            for name, payload in events
            if name
            in {
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
            }
            and payload.get("output_index") == 1
        ]

        self.assertEqual(len(tool_events), 4)
        self.assertTrue(all(event["output_index"] == 1 for event in tool_events))
        self.assertEqual(tool_events[-1]["item"]["name"], "request_user_input")
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["output"][0]["type"], "reasoning")
        self.assertEqual(completed["output"][1]["name"], "request_user_input")
        self.assertNotIn("run_officejs", json.dumps(events))

    def test_plain_text_streams_through_incrementally(self):
        text = "The answer is 42, see <codex spreadsheet notes for details."
        events = self._collect(self._stream(text))
        deltas = [
            payload["delta"]
            for name, payload in events
            if name == "response.output_text.delta"
        ]
        self.assertEqual("".join(deltas), text)
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["output"][0]["type"], "message")
        done_payload = dict(events)["response.output_text.done"]
        self.assertEqual(done_payload["text"], text)

    def test_repeated_plan_update_is_not_rewritten_as_assistant_text(self):
        plan_arguments = json.dumps(
            {"plan": [{"step": "Inspect code", "status": "in_progress"}]}
        )
        source_body = {
            "tools": [
                {
                    "type": "function",
                    "name": "update_plan",
                    "parameters": {"type": "object"},
                }
            ],
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "update_plan",
                    "arguments": plan_arguments,
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "Plan updated",
                },
            ],
        }
        marker = (
            '<codex_tool_call>{"name":"codex_client__update_plan","arguments":'
            + plan_arguments
            + "}</codex_tool_call>"
        )
        events = self._collect(self._stream(marker), source_body)
        names = [name for name, _ in events]

        self.assertIn("response.function_call_arguments.done", names)
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["output"][0]["type"], "function_call")
        self.assertEqual(completed["output"][0]["name"], "update_plan")

    def test_native_tool_call_is_normalized_without_losing_identity(self):
        source_body = {
            "tools": [
                {
                    "type": "function",
                    "name": "update_plan",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "plan": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "step": {"type": "string"},
                                        "status": {
                                            "type": "string",
                                            "enum": [
                                                "pending",
                                                "in_progress",
                                                "completed",
                                            ],
                                        },
                                    },
                                    "required": ["step", "status"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["plan"],
                        "additionalProperties": False,
                    },
                }
            ],
            "input": [],
        }
        raw_arguments = json.dumps(
            {
                "plan": [
                    {
                        "id": "step1",
                        "description": "Inspect the repository",
                        "status": "in_progress",
                        "result": "",
                    }
                ]
            }
        )
        native_item = {
            "type": "function_call",
            "id": "fc_upstream",
            "call_id": "call_upstream",
            "name": "update_plan",
            "arguments": raw_arguments,
        }
        chunks = [
            self._sse(
                "response.created",
                {"type": "response.created", "response": {"id": "resp_1"}},
            ),
            self._sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {**native_item, "arguments": ""},
                },
            ),
            self._sse(
                "response.function_call_arguments.delta",
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_upstream",
                    "delta": raw_arguments,
                },
            ),
            self._sse(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_upstream",
                    "arguments": raw_arguments,
                },
            ),
            self._sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": native_item,
                },
            ),
            self._sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "model": "gpt-5.5",
                        "output": [native_item],
                        "usage": {"input_tokens": 5, "output_tokens": 7},
                    },
                },
            ),
        ]
        events = self._collect(chunks, source_body)

        item_done_payloads = [
            payload
            for name, payload in events
            if name == "response.output_item.done"
            and payload.get("item", {}).get("type") == "function_call"
        ]
        self.assertEqual(len(item_done_payloads), 1)
        arguments = json.loads(item_done_payloads[0]["item"]["arguments"])
        self.assertEqual(
            arguments,
            {"plan": [{"step": "Inspect the repository", "status": "in_progress"}]},
        )
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["model"], "gpt-5.6-sol-excel")
        self.assertEqual(completed["output"][0]["type"], "function_call")
        self.assertEqual(completed["output"][0]["id"], "fc_upstream")
        self.assertEqual(completed["output"][0]["call_id"], "call_upstream")

    def test_marker_without_valid_tool_is_released_as_text(self):
        marker = (
            '<codex_tool_call>{"name":"unknown_tool","arguments":{}}'
            "</codex_tool_call>"
        )
        events = self._collect(self._stream(marker))
        deltas = [
            payload["delta"]
            for name, payload in events
            if name == "response.output_text.delta"
        ]
        self.assertEqual("".join(deltas), marker)
        completed = dict(events)["response.completed"]["response"]
        self.assertEqual(completed["output"][0]["type"], "message")


class ExcelResponseUsageTests(unittest.IsolatedAsyncioTestCase):
    async def _response(self, *, stream, status_code=200):
        from unittest import mock
        import httpx
        import proxy
        from starlette.requests import Request

        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "gAAA-context"}
        payload = {
            "id": "resp_context_usage", "status": "completed", "model": "gpt-6.1-sol",
            "output": [reasoning],
            "usage": {
                "input_tokens": 129_000, "output_tokens": 197, "total_tokens": 129_197,
                "input_tokens_details": {"cached_tokens": 126_000},
                "output_tokens_details": {"reasoning_tokens": 100},
            },
        }
        source = {
            "model": "gpt-6.1-sol-excel", "stream": stream,
            "input": [reasoning, {"type": "message", "role": "user", "content": "Continue."}],
        }
        content = (
            proxy.format_translation.sse_encode("response.completed", {
                "type": "response.completed", "response": payload,
            }) if stream and status_code == 200 else json.dumps(
                payload if status_code == 200 else {"error": {"message": "Synthetic failure"}},
            ).encode()
        )
        transport = httpx.MockTransport(lambda request: httpx.Response(
            status_code, content=content,
            headers={"content-type": "text/event-stream" if stream and status_code == 200 else "application/json"},
        ))
        request = Request(
            {"type": "http", "method": "POST", "path": "/v1/responses", "headers": []},
            receive=asyncio.Queue().get,
        )
        plan = proxy.UpstreamRequestPlan(
            request_id="excel-context-test", upstream_url="https://example.invalid/responses",
            headers={}, body=excel_upstream.prepare_responses_body(source), usage_event=None,
            requested_model=source["model"], resolved_model=source["model"],
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with mock.patch.object(proxy.excel_session_capture, "refresh_macos_excel_session"), \
                 mock.patch.object(proxy.excel_session_capture, "refresh_windows_excel_session"), \
                 mock.patch.object(excel_upstream.excel_session_store, "request_headers", return_value={}), \
                 mock.patch.object(excel_upstream.excel_session_store, "tools_version_id", return_value=None), \
                 mock.patch.object(proxy, "_prepare_upstream_request", return_value=(plan, None)), \
                 mock.patch.object(proxy, "_get_excel_upstream_client", return_value=client), \
                 mock.patch.object(proxy, "_finish_usage_and_trace"), \
                 mock.patch.object(request, "is_disconnected", mock.AsyncMock(return_value=False)):
                response = await proxy._handle_excel_responses(request, source)
                if stream and status_code == 200:
                    wire = b"".join([chunk async for chunk in response.body_iterator])
                    result = next(
                        json.loads(line[6:])["response"] for line in wire.splitlines()
                        if line.startswith(b"data: ") and b'"response.completed"' in line
                    )
                else:
                    result = json.loads(response.body)
        return response, result, payload

    async def test_excel_declares_reasoning_inclusive_usage_without_changing_usage_or_replay(self):
        for lean in (False, True):
            for stream in (False, True):
                with self.subTest(lean=lean, stream=stream), \
                     patch.object(excel_upstream, "LEAN_EXTERNAL_PROFILE", lean):
                    response, result, upstream = await self._response(stream=stream)
                    self.assertEqual(response.headers.get("x-reasoning-included"), "true")
                    self.assertEqual(result["usage"], upstream["usage"])
                    self.assertEqual(result["output"], upstream["output"])

    async def test_excel_error_responses_are_not_declared_as_context_measurements(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, _, _ = await self._response(stream=stream, status_code=401)
                self.assertEqual(response.status_code, 401)
                self.assertNotIn("x-reasoning-included", response.headers)


class ExcelStreamRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def _verify_stream_failure(self, error, *, transform=None):
        from unittest import mock
        import httpx
        import proxy

        class BrokenStream(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield proxy.format_translation.sse_encode(
                    "response.created",
                    {"type": "response.created", "response": {"id": "resp_broken"}},
                )
                if error is not None:
                    raise error

            async def aclose(self):
                self.closed = True

        stream = BrokenStream()
        upstream = httpx.Response(
            200, stream=stream,
            request=httpx.Request("POST", "https://example.invalid/responses"),
            extensions={"http_version": b"HTTP/1.1"},
        )
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream, body={"stream": True}, headers={},
                usage_event=None, stream_type="responses", trace_plan=None,
                active_stream=None, emit_response_stream_errors=True,
                stream_transform=transform,
            )
            chunks = [chunk async for chunk in body]
            await body.aclose()
            failed = json.loads(chunks[-1].split(b"data: ", 1)[1])
            self.assertEqual(failed["type"], "response.failed")
            self.assertEqual(failed["response"]["id"], "resp_broken")
            self.assertEqual(finish.call_args.args[1], 502)
            self.assertEqual(finish.call_count, 1)
            self.assertTrue(stream.closed)

    async def test_tls_error_emits_failed_terminal(self):
        import ssl
        await self._verify_stream_failure(ssl.SSLError("record layer failure"))

    async def test_malformed_chunk_emits_failed_terminal_through_transform(self):
        import httpx

        async def transform(source):
            async for chunk in source:
                yield chunk

        await self._verify_stream_failure(
            httpx.RemoteProtocolError("malformed chunk footer"), transform=transform,
        )

    async def test_eof_without_terminal_emits_failure(self):
        await self._verify_stream_failure(None)

    async def test_tls_error_before_headers_returns_bad_gateway(self):
        from unittest import mock
        import httpx
        import proxy
        import ssl

        async with httpx.AsyncClient() as client:
            with mock.patch.object(proxy, "_open_streaming_upstream", mock.AsyncMock(
                side_effect=ssl.SSLError("record layer failure")
            )), mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
                response = await proxy.proxy_streaming_response(
                    "https://example.invalid/responses", {}, {"stream": True},
                    upstream_client=client, emit_response_stream_errors=True,
                )
                self.assertEqual(response.status_code, 502)
                self.assertEqual(finish.call_args.args[1], 502)

    async def test_silent_stream_hits_progress_deadline(self):
        import asyncio
        from unittest import mock
        import httpx
        import proxy

        class SilentStream(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield b"event: ping\ndata: {}\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                self.closed = True

        stream = SilentStream()
        upstream = httpx.Response(
            200, stream=stream,
            request=httpx.Request("POST", "https://example.invalid/responses"),
            extensions={"http_version": b"HTTP/1.1"},
        )
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream, body={"stream": True}, headers={},
                usage_event=None, stream_type="responses", trace_plan=None,
                active_stream=None, emit_response_stream_errors=True,
                progress_idle_timeout_seconds=0.05,
            )
            await body.__anext__()
            failed = await asyncio.wait_for(body.__anext__(), 1)
            self.assertIn(b"upstream_timeout", failed)
            self.assertEqual(finish.call_args.args[1], 504)
            await body.aclose()
            self.assertTrue(stream.closed)

    async def test_terminal_event_does_not_wait_for_http_eof(self):
        from unittest import mock
        import httpx
        import proxy

        for event_type in ("response.completed", "response.failed", "response.incomplete"):
            with self.subTest(event_type=event_type):
                class TerminalStream(httpx.AsyncByteStream):
                    closed = False

                    async def __aiter__(self):
                        yield proxy.format_translation.sse_encode(event_type, {
                            "type": event_type, "response": {"id": "resp_terminal"},
                        })
                        raise AssertionError("terminal stream must not read again")

                    async def aclose(self):
                        self.closed = True

                stream = TerminalStream()
                upstream = httpx.Response(
                    200, stream=stream,
                    request=httpx.Request("POST", "https://example.invalid/responses"),
                    extensions={"http_version": b"HTTP/1.1"},
                )
                with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
                    body = proxy._ManagedResponsesStreamBody(
                        upstream=upstream, body={"stream": True}, headers={},
                        usage_event=None, stream_type="responses", trace_plan=None,
                        active_stream=None, emit_response_stream_errors=True,
                    )
                    chunks = [chunk async for chunk in body]
                    self.assertEqual(len(chunks), 1)
                    self.assertEqual(finish.call_args.args[1],
                                     502 if event_type == "response.failed" else 200)
                    await body.aclose()
                    self.assertTrue(stream.closed)

    async def test_excel_pool_uses_short_keepalive_without_changing_shared_pool(self):
        from unittest import mock
        import proxy

        client = object()
        with mock.patch.object(proxy, "_EXCEL_UPSTREAM_CLIENT", None), \
             mock.patch.object(proxy, "_build_upstream_client", return_value=client) as build, \
             mock.patch.object(proxy, "_ensure_upstream_client_shutdown_registered"):
            self.assertIs(proxy._get_excel_upstream_client(), client)
            self.assertIs(proxy._get_excel_upstream_client(), client)
            build.assert_called_once_with(http2_override=False, keepalive_expiry=5.0)

    async def test_cancellation_after_upstream_completion_remains_499(self):
        from unittest import mock
        import httpx
        import proxy

        class CompletedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield proxy.format_translation.sse_encode("response.completed", {
                    "type": "response.completed", "response": {"id": "resp_completed"},
                })

            async def aclose(self):
                pass

        async def transform(source):
            async for chunk in source:
                yield chunk

        plan = proxy.UpstreamRequestPlan(
            request_id="cancelled", upstream_url="https://example.invalid/responses",
            body={"stream": True}, headers={}, requested_model=None,
            resolved_model=None, source_body={}, usage_event=None, trace_context={},
        )
        upstream = httpx.Response(200, stream=CompletedStream(),
            request=httpx.Request("POST", plan.upstream_url),
            extensions={"http_version": b"HTTP/1.1"})
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream, body=plan.body, headers={}, usage_event=None,
                stream_type="responses", trace_plan=plan, active_stream=None,
                emit_response_stream_errors=True, stream_transform=transform,
            )
            await body.__anext__()
            await body.aclose()
            self.assertEqual(finish.call_args.args[1], 499)
            lifecycle = plan.trace_context["responses_stream_lifecycle"]
            self.assertTrue(lifecycle["completed_event_seen"])
            self.assertEqual(lifecycle["failure_category"], "downstream_cancelled")

    async def test_excel_stream_request_uses_scoped_idle_timeout(self):
        import proxy

        class RecordingClient:
            timeout = None

            def build_request(self, _method, _url, **kwargs):
                self.timeout = kwargs["timeout"]
                raise RuntimeError("request captured")

        client = RecordingClient()
        with self.assertRaisesRegex(RuntimeError, "request captured"):
            await proxy.proxy_streaming_response(
                "https://example.invalid/responses",
                {},
                {"stream": True},
                timeout=120,
                upstream_client=client,
            )
        self.assertEqual(client.timeout.read, 120)
        self.assertEqual(client.timeout.connect, 120)

    async def test_excel_stream_read_timeout_emits_failed_terminal(self):
        from unittest import mock
        import httpx
        import proxy

        class TimeoutStream(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield proxy.format_translation.sse_encode(
                    "response.created",
                    {"type": "response.created", "response": {"id": "resp_1"}},
                )
                raise httpx.ReadTimeout("idle")

            async def aclose(self):
                self.closed = True

        stream = TimeoutStream()
        upstream = httpx.Response(
            200,
            stream=stream,
            request=httpx.Request("POST", "https://example.invalid/responses"),
            extensions={"http_version": b"HTTP/1.1"},
        )
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream,
                body={"stream": True},
                headers={},
                usage_event=None,
                stream_type="responses",
                trace_plan=None,
                active_stream=None,
                emit_response_stream_errors=True,
            )
            self.assertIn(b"response.created", await body.__anext__())
            failed = await body.__anext__()
            self.assertIn(b"event: response.failed", failed)
            payload = json.loads(failed.split(b"data: ", 1)[1])
            self.assertEqual(payload["response"]["id"], "resp_1")
            self.assertEqual(payload["response"]["error"]["code"], "upstream_timeout")
            with self.assertRaises(StopAsyncIteration):
                await body.__anext__()
            await body.aclose()
            self.assertEqual(finish.call_args.args[1], 504)
        self.assertTrue(stream.closed)

    async def test_timeout_after_completed_does_not_emit_failure(self):
        from unittest import mock
        import httpx
        import proxy

        class LateTimeoutStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield proxy.format_translation.sse_encode(
                    "response.completed",
                    {"type": "response.completed", "response": {"id": "resp_1"}},
                )
                raise httpx.ReadTimeout("late EOF")

            async def aclose(self):
                pass

        upstream = httpx.Response(
            200,
            stream=LateTimeoutStream(),
            request=httpx.Request("POST", "https://example.invalid/responses"),
            extensions={"http_version": b"HTTP/1.1"},
        )
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream,
                body={"stream": True},
                headers={},
                usage_event=None,
                stream_type="responses",
                trace_plan=None,
                active_stream=None,
                emit_response_stream_errors=True,
            )
            self.assertIn(b"response.completed", await body.__anext__())
            with self.assertRaises(StopAsyncIteration):
                await body.__anext__()
            await body.aclose()
            self.assertEqual(finish.call_args.args[1], 200)


    async def test_keepalives_do_not_extend_progress_timeout(self):
        from unittest import mock
        import httpx
        import proxy

        class PingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield proxy.format_translation.sse_encode(
                    "response.created",
                    {"type": "response.created", "response": {"id": "resp_1"}},
                )
                yield b"event: ping\ndata: {}\n\n"

            async def aclose(self):
                pass

        upstream = httpx.Response(
            200,
            stream=PingStream(),
            request=httpx.Request("POST", "https://example.invalid/responses"),
            extensions={"http_version": b"HTTP/1.1"},
        )
        with mock.patch.object(proxy, "_finish_usage_and_trace") as finish:
            body = proxy._ManagedResponsesStreamBody(
                upstream=upstream,
                body={"stream": True},
                headers={},
                usage_event=None,
                stream_type="responses",
                trace_plan=None,
                active_stream=None,
                emit_response_stream_errors=True,
                progress_idle_timeout_seconds=120,
            )
            self.assertIn(b"response.created", await body.__anext__())
            body.capture.last_progress_at -= 121
            failed = await body.__anext__()
            self.assertIn(b"event: response.failed", failed)
            self.assertEqual(finish.call_args.args[1], 504)
            await body.aclose()


class ExcelSessionPersistenceTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows DPAPI test")
    def test_session_is_encrypted_and_reloaded_with_dpapi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "excel-session.dpapi")
            token = _jwt_with_exp(time.time() + 600)
            store = excel_upstream.ExcelSessionStore(path)
            status = store.configure(
                {
                    "authorization": f"Bearer {token}",
                    "chatgpt-account-id": "account-1",
                },
                tools_version_id="tools-excel-core-test",
            )

            self.assertTrue(status["persisted"])
            with open(path, "rb") as handle:
                protected = handle.read()
            self.assertNotIn(token.encode(), protected)
            self.assertNotIn(b"account-1", protected)

            restored = excel_upstream.ExcelSessionStore(path)
            restored_status = restored.load()
            self.assertTrue(restored_status["configured"])
            self.assertTrue(restored_status["persisted"])
            self.assertEqual(
                restored.request_headers(stream=False)["chatgpt-account-id"],
                "account-1",
            )
            self.assertEqual(
                restored.tools_version_id(),
                "tools-excel-core-test",
            )


if __name__ == "__main__":
    unittest.main()
