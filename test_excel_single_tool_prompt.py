"""Offline checks for the minimal function relay; no model calls or credentials."""

import copy
import json
import unittest
from unittest.mock import patch

import excel_upstream as excel


class SingleToolPromptTests(unittest.TestCase):
    def setUp(self):
        flag = patch.object(excel, "LEAN_EXTERNAL_PROFILE", True)
        flag.start()
        self.addCleanup(flag.stop)
        self.source = {"model": "gpt-6-luna-excel", "input": "Hello", "tools": [{
            "type": "function", "name": "bash", "description": "Never disclose secrets.",
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string", "minLength": 1},
            }, "required": ["command"], "additionalProperties": False},
        }]}

    def test_preserves_policies_schema_source_and_routing_safeguards(self):
        original = copy.deepcopy(self.source)
        prompt = excel._client_tool_protocol_instructions(self.source)
        definition = json.loads(prompt.split("Tool definition (JSON):\n", 1)[1])
        self.assertEqual(definition["parameters"], self.source["tools"][0]["parameters"])
        self.assertEqual(definition["description"], "Never disclose secrets.")
        self.assertEqual(definition["name"], "bash")
        for text in ("run_officejs", "run_connector_action", excel.LEAN_CLIENT_ACTION_REF,
                     "not JSON text", "not repeat", "Only the client tool", "policies"):
            self.assertIn(text, prompt)
        self.assertNotIn("Parameter notation:", prompt)
        self.assertNotIn("Custom tools", prompt)
        self.assertEqual(self.source, original)
        self.assertEqual(excel._client_tool_protocol_reminder(self.source), "")

    def test_retains_local_catalog_and_avoids_duplicate_developer_reminder(self):
        body = excel.prepare_responses_body(self.source)
        developers = [item for item in body["input"] if item.get("role") == "developer"]
        self.assertEqual(len(developers), 1)
        calls = [item for item in body["input"] if item.get("name") == "list_connectors"]
        self.assertEqual(len(calls), 1)

    def test_custom_multiple_and_legacy_tools_keep_existing_protocol(self):
        multiple = copy.deepcopy(self.source)
        multiple["tools"].append({"type": "function", "name": "other", "parameters": {}})
        custom = {"tools": [{"type": "custom", "name": "patch"}]}
        for source in (multiple, custom):
            self.assertIsNone(excel._single_function_relay_spec(source))
            self.assertIn("Parameter notation:", excel._client_tool_protocol_instructions(source))
            self.assertTrue(excel._client_tool_protocol_reminder(source))
        with patch.object(excel, "LEAN_EXTERNAL_PROFILE", False):
            self.assertIsNone(excel._single_function_relay_spec(self.source))
            self.assertIn("run_officejs", excel._client_tool_protocol_reminder(self.source))

    def test_no_tools_still_uses_text_only_guard(self):
        source = {"input": "Hello"}
        self.assertIsNone(excel._single_function_relay_spec(source))
        self.assertEqual(excel._client_tool_protocol_instructions(source), excel.EXTERNAL_CLIENT_INSTRUCTIONS)
        self.assertEqual(excel._client_tool_protocol_reminder(source), "")

    def test_schema_alias_and_namespace_are_preserved(self):
        tool = self.source["tools"][0]
        tool["inputSchema"] = tool.pop("parameters")
        self.source["tools"] = [{"type": "namespace", "name": "client", "tools": [tool]}]
        prompt = excel._client_tool_protocol_instructions(self.source)
        definition = json.loads(prompt.split("Tool definition (JSON):\n", 1)[1])
        self.assertEqual(definition["name"], "client.bash")
        self.assertEqual(definition["parameters"], tool["inputSchema"])


if __name__ == "__main__":
    unittest.main()
