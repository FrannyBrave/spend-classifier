import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from classifier import CATEGORIES, SYSTEM_PROMPT, TOOL_SCHEMA, classify_line, validate_classification
from config import OPENAI_MODEL
import openai_provider


def response(arguments='{"category":"MRO","confidence":0.8,"reason":"Equipment upkeep."}', finish="tool_calls", name="record_classification", refusal=None, count=1, call_type="function"):
    call = NS(type=call_type, function=NS(name=name, arguments=arguments))
    return NS(usage=NS(prompt_tokens=120, completion_tokens=20),
              choices=[NS(finish_reason=finish, message=NS(tool_calls=[call]*count, refusal=refusal))])


class ProviderTests(unittest.TestCase):
    def invoke(self, output):
        with patch.object(openai_provider, "_get_client") as client, patch.dict(os.environ, {"SPEND_CLASSIFIER_DISABLE_LIVE":"0"}):
            create = client.return_value.chat.completions.create
            create.return_value = output
            result = classify_line("Supplier", "Machine repair", 100, OPENAI_MODEL)
            self.assertEqual(create.call_count, 1)
            kwargs = create.call_args.kwargs
            self.assertEqual(kwargs["model"], OPENAI_MODEL)
            self.assertEqual(kwargs["messages"][0]["content"], SYSTEM_PROMPT)
            self.assertEqual(kwargs["tools"][0]["function"]["parameters"], TOOL_SCHEMA["input_schema"])
            self.assertTrue(kwargs["tools"][0]["function"]["strict"])
            self.assertEqual(kwargs["tool_choice"]["function"]["name"], "record_classification")
            self.assertFalse(kwargs["parallel_tool_calls"])
            self.assertFalse(kwargs["store"])
            return result

    def test_success(self):
        r = self.invoke(response())
        self.assertEqual(r["category"], "MRO")
        self.assertEqual(r["confidence"], 0.8)
        self.assertEqual((r["input_tokens"], r["output_tokens"]), (120, 20))

    def test_observed_stop_with_complete_function(self):
        r = self.invoke(response('{"category":"MRO","confidence":1.0,"reason":"CNC machine preventive maintenance is equipment upkeep."}', finish="stop"))
        self.assertEqual(r["category"], "MRO")
        self.assertEqual(r["confidence"], 1.0)

    def test_invalid_outputs(self):
        for r in [response("bad json"), response('{"category":"unknown","confidence":0.8,"reason":"x"}'),
                  response('{"category":"MRO","confidence":2,"reason":"x"}'),
                  response('{"category":"MRO","confidence":true,"reason":"x"}'),
                  response(finish="length"), response(finish="content_filter"), response(count=0), response(count=2),
                  response(finish="stop", count=0), response(finish="stop", count=2),
                  response(finish="stop", refusal="refused"), response(call_type="custom"),
                  response(name="wrong"), response(refusal="refused")]:
            with self.subTest(r=r):
                self.assertEqual(self.invoke(r)["category"], "error")

    def test_live_lock(self):
        with patch.dict(os.environ, {"SPEND_CLASSIFIER_DISABLE_LIVE":"1"}), patch.object(openai_provider, "_get_client") as client:
            with self.assertRaises(RuntimeError):
                classify_line("Supplier", "Machine repair", 100, OPENAI_MODEL)
            client.assert_not_called()

    def test_shared_validator(self):
        for value in [float("nan"), float("inf"), -0.1, 1.1, True, "0.9"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_classification({"category":"MRO", "confidence":value, "reason":"x"})
        for category in CATEGORIES:
            self.assertEqual(validate_classification({"category":category,"confidence":0.0,"reason":"x"})[0], category)

    def test_claude_contract(self):
        import classifier
        output = NS(stop_reason="tool_use", content=[NS(type="tool_use", name="record_classification", input={"category":"MRO","confidence":0.8,"reason":"x"})],
                    usage=NS(input_tokens=100,output_tokens=20))
        with patch.object(classifier, "_get_client") as client, patch.dict(os.environ, {"SPEND_CLASSIFIER_DISABLE_LIVE":"0"}):
            client.return_value.messages.create.return_value = output
            result = classify_line("Supplier","Machine repair",100,"claude-test")
            self.assertEqual(result["category"],"MRO")
            self.assertEqual(result["input_tokens"],100)


if __name__ == "__main__":
    unittest.main()
