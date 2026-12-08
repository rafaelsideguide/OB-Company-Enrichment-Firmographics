"""Offline test of the firecrawl-mcp tool loop with a fake MCP client and a fake OpenAI client."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any

from harness.adapters import firecrawl
from harness.firecrawl_mcp import McpCall
from harness.models import Company
from harness.tool_base import OurFailure

NAMES = ("firecrawl_search", "firecrawl_scrape", "alexandria_library_search", "alexandria_library_read")
ANSWER = {
    "legal_name": "Stripe, Inc.", "primary_domain": "stripe.com", "hq_country": "United States",
    "hq_city": "South San Francisco", "founded_year": 2010, "industry": "Financial Services",
    "industries": ["Financial Services"], "linkedin_url": "https://www.linkedin.com/company/stripe",
    "headcount_min": 5001, "headcount_max": 10000, "sources": ["https://stripe.com/about"],
}


class FakeMcp:
    def __init__(self, http_status: int = 200, error: str | None = None) -> None:
        self.http_status, self.error, self.calls = http_status, error, []

    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        return [{"type": "function", "name": n, "parameters": {}} for n in NAMES if allow_fetch or n != "firecrawl_scrape"]

    def system_instructions(self) -> str:
        return "Find a task's data source first."

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.calls.append((name, arguments))
        text = "" if self.error else json.dumps({"data": {"web": [{"url": "https://stripe.com/about"}]}})
        return McpCall(name, arguments, text, bool(self.error), self.http_status, 12, error=self.error)


def function_call(call_id: str, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=json.dumps(arguments))


def turn(output: list[SimpleNamespace], text: str = "") -> SimpleNamespace:
    return SimpleNamespace(output=output, output_text=text, status="completed",
                           usage=SimpleNamespace(input_tokens=100, output_tokens=20))


class FakeOpenAI:
    """Returns the scripted turns in order and keeps every request."""

    def __init__(self, turns: list[SimpleNamespace]) -> None:
        self.turns, self.requests = list(turns), []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        return self.turns.pop(0)


def adapter(mcp: FakeMcp, openai: FakeOpenAI, **settings: Any) -> firecrawl.FirecrawlMcp:
    spec = {"settings": {"mcp": True, "extractor": {"model": "test-model", "reasoning_effort": "low"}, **settings}}
    built = firecrawl.build("firecrawl-mcp", spec, ["FIRECRAWL_API_KEY", "OPENAI_API_KEY"])
    built.mcp, built.openai = mcp, openai
    return built


class FirecrawlMcpTest(unittest.TestCase):
    def test_build_picks_the_class_by_the_mcp_setting(self) -> None:
        self.assertIsInstance(firecrawl.build("firecrawl-agent", {"settings": {"model": "spark-2"}}, []), firecrawl.FirecrawlAgent)
        self.assertIsInstance(firecrawl.build("firecrawl-mcp", {"settings": {"mcp": True}}, []), firecrawl.FirecrawlMcp)

    def test_one_search_then_the_answer(self) -> None:
        mcp = FakeMcp()
        openai = FakeOpenAI([
            turn([function_call("c1", "firecrawl_search", {"query": "Stripe", "objective": "profile"})]),
            turn([SimpleNamespace(type="message")], json.dumps(ANSWER)),
        ])
        answer = adapter(mcp, openai).lookup(Company("stripe.com", "Stripe"))
        self.assertEqual(answer.status, "ok")
        self.assertEqual(answer.fields["founded_year"], 2010)
        self.assertEqual(answer.fields["sources"], ["https://stripe.com/about"])
        self.assertEqual((answer.cost_units, answer.cost_unit), (1, "firecrawl_mcp_call"))
        self.assertEqual(mcp.calls, [("firecrawl_search", {"query": "Stripe", "objective": "profile"})])
        self.assertEqual([c["tool"] for c in answer.raw["calls"]], ["firecrawl_search"])
        self.assertEqual(answer.raw["calls"][0]["status"], "ok")
        self.assertEqual(answer.raw["model"]["turns"], 2)
        self.assertEqual(answer.raw["model"]["usage"], {"input_tokens": 200, "output_tokens": 40})
        first, second = openai.requests
        self.assertEqual([t["name"] for t in first["tools"]], list(NAMES))
        self.assertEqual(first["text"]["format"]["name"], "company_enrichment")
        self.assertIn("up to 8 data calls", first["input"][0]["content"])
        output = second["input"][-1]
        self.assertEqual((output["type"], output["call_id"]), ("function_call_output", "c1"))
        self.assertEqual(json.loads(output["output"])["budget"], "1 of 8 data calls and 0 of 4 scrapes used")

    def test_budget_refusal_drops_the_tools(self) -> None:
        mcp = FakeMcp()
        openai = FakeOpenAI([
            turn([function_call("c1", "firecrawl_search", {"query": "a"})]),
            turn([function_call("c2", "alexandria_library_search", {"command": "ls"}),
                  function_call("c3", "firecrawl_search", {"query": "b"})]),
            turn([], json.dumps(ANSWER)),
        ])
        answer = adapter(mcp, openai, max_tool_calls=1, max_fetches=0).lookup(Company("stripe.com", "Stripe"))
        self.assertEqual(answer.status, "ok")
        self.assertEqual(answer.cost_units, 1)
        self.assertEqual([c["status"] for c in answer.raw["calls"]], ["ok", "ok", "refused"])
        self.assertEqual(len(mcp.calls), 2)
        self.assertNotIn("firecrawl_scrape", [t["name"] for t in openai.requests[0]["tools"]])
        self.assertEqual(openai.requests[2]["tools"], [])
        refused = json.loads(openai.requests[2]["input"][-1]["output"])
        self.assertIn("budget exhausted", refused["error"])

    def test_tool_error_is_shown_and_not_charged(self) -> None:
        mcp = FakeMcp(error="scrape failed: 404")
        openai = FakeOpenAI([
            turn([function_call("c1", "firecrawl_scrape", {"url": "https://stripe.com/nope"})]),
            turn([], json.dumps({**ANSWER, "founded_year": None, "industry": None, "industries": [],
                                 "hq_city": None, "hq_country": None, "linkedin_url": None,
                                 "headcount_min": None, "headcount_max": None, "sources": []})),
        ])
        answer = adapter(mcp, openai).lookup(Company("stripe.com", "Stripe"))
        self.assertEqual((answer.status, answer.cost_units), ("not_found", 0))
        self.assertEqual(json.loads(openai.requests[1]["input"][-1]["output"]), {"tool": "firecrawl_scrape", "error": "scrape failed: 404"})

    def test_account_refusal_is_our_failure(self) -> None:
        mcp = FakeMcp(http_status=402, error="MCP error (HTTP 402): out of credits")
        openai = FakeOpenAI([turn([function_call("c1", "firecrawl_search", {"query": "a"})])])
        with self.assertRaises(OurFailure):
            adapter(mcp, openai).lookup(Company("stripe.com", "Stripe"))

    def test_model_failure_is_our_failure(self) -> None:
        openai = FakeOpenAI([turn([], "not json")])
        with self.assertRaises(OurFailure):
            adapter(FakeMcp(), openai).lookup(Company("stripe.com", "Stripe"))


if __name__ == "__main__":
    unittest.main()
