"""Offline test of the firecrawl-mcp tool loop with a fake MCP client and a fake OpenAI client."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from harness import firecrawl_mcp
from harness.adapters import firecrawl
from harness.firecrawl_mcp import McpCall
from harness.models import Company
from harness.tool_base import OurFailure

YAML = Path(__file__).resolve().parents[2] / "tools" / "firecrawl.yaml"
NAMES = ("firecrawl_search", "firecrawl_scrape", "people_company_search", "people_company_enrich",
         "alexandria_library_search", "alexandria_library_read")
ANSWER = {
    "legal_name": "Stripe, Inc.", "primary_domain": "stripe.com", "hq_country": "United States",
    "hq_city": "South San Francisco", "founded_year": 2010, "industry": "Financial Services",
    "industries": ["Financial Services"], "linkedin_url": "https://www.linkedin.com/company/stripe",
    "headcount_min": 5001, "headcount_max": 10000, "sources": ["https://stripe.com/about"],
}
EMPTY = {**ANSWER, "founded_year": None, "industry": None, "industries": [], "hq_city": None, "hq_country": None,
         "linkedin_url": None, "headcount_min": None, "headcount_max": None, "sources": []}
SEARCH_REPLY = json.dumps({"creditsUsed": 7, "data": {"web": [{"url": "https://stripe.com/about"}]}})


class FakeMcp:
    """Answers every call with `text` (or the next scripted reply) and keeps the calls it got."""

    def __init__(self, text: str = SEARCH_REPLY, http_status: int = 200, error: str | None = None,
                 replies: list[McpCall] | None = None) -> None:
        self.text, self.http_status, self.error, self.replies, self.calls = text, http_status, error, replies, []
        self.instruction_args: list[bool] = []

    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        return [{"type": "function", "name": n, "parameters": {}} for n in NAMES if allow_fetch or n != "firecrawl_scrape"]

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        self.instruction_args.append(allow_fetch)
        return "Find a task's data source first."

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.calls.append((name, arguments))
        if self.replies:
            return self.replies.pop(0)
        text = "" if self.error else self.text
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


def answered(mcp: FakeMcp, *calls: list[SimpleNamespace], **settings: Any) -> tuple[Any, FakeOpenAI]:
    """Run the loop over the scripted tool-call turns, then a final answer turn."""
    openai = FakeOpenAI([*(turn(c) for c in calls), turn([], json.dumps(ANSWER))])
    return adapter(mcp, openai, **settings).lookup(Company("stripe.com", "Stripe")), openai


STRIPE = Company("stripe.com", "Stripe")


class FirecrawlMcpTest(unittest.TestCase):
    def test_build_picks_the_class_by_the_mcp_setting(self) -> None:
        self.assertIsInstance(firecrawl.build("firecrawl-agent", {"settings": {"model": "spark-2"}}, []), firecrawl.FirecrawlAgent)
        self.assertIsInstance(firecrawl.build("firecrawl-mcp", {"settings": {"mcp": True}}, []), firecrawl.FirecrawlMcp)

    def test_config_exposes_the_waterfall_and_alexandria_tools_at_the_credit_price(self) -> None:
        setup = yaml.safe_load(YAML.read_text())["setups"]["firecrawl-mcp"]
        self.assertEqual(tuple(setup["settings"]["tools"]), NAMES)
        self.assertEqual(setup["endpoint"], "POST https://mcp.firecrawl.dev/v2/mcp")
        self.assertEqual((setup["pricing"]["usd"], setup["pricing"]["unit"]), (0.00083, "credit"))
        self.assertTrue(setup["note"].startswith("Firecrawl MCP (Scout + Alexandria)"))

    def test_one_search_then_the_answer_priced_from_the_reported_credits(self) -> None:
        mcp = FakeMcp()
        answer, openai = answered(mcp, [function_call("c1", "firecrawl_search", {"query": "Stripe", "objective": "profile"})])
        self.assertEqual(answer.status, "ok")
        self.assertEqual(answer.fields["founded_year"], 2010)
        self.assertEqual(answer.fields["sources"], ["https://stripe.com/about"])
        self.assertEqual((answer.cost_units, answer.cost_unit), (7, "firecrawl_credit"))
        usd = yaml.safe_load(YAML.read_text())["setups"]["firecrawl-mcp"]["pricing"]["usd"]
        self.assertAlmostEqual(answer.cost_units * usd, 0.00581)
        self.assertEqual(mcp.calls, [("firecrawl_search", {"query": "Stripe", "objective": "profile"})])
        self.assertEqual([(c["tool"], c["status"], c["credits"]) for c in answer.raw["calls"]], [("firecrawl_search", "ok", 7)])
        self.assertEqual(answer.raw["model"]["turns"], 2)
        self.assertEqual(answer.raw["model"]["usage"], {"input_tokens": 200, "output_tokens": 40})
        first, second = openai.requests
        self.assertEqual([t["name"] for t in first["tools"]], list(NAMES))
        self.assertEqual(first["text"]["format"]["name"], "company_enrichment")
        output = second["input"][-1]
        self.assertEqual((output["type"], output["call_id"]), ("function_call_output", "c1"))
        self.assertEqual(json.loads(output["output"])["budget"], "1 of 8 data calls and 0 of 4 scrapes used")

    def test_system_messages_are_prompt_then_server_instructions_then_budget_rule(self) -> None:
        mcp = FakeMcp()
        _, openai = answered(mcp)
        prompt, instructions, budget, user = openai.requests[0]["input"]
        self.assertEqual([m["role"] for m in (prompt, instructions, budget)], ["system"] * 3)
        self.assertIn("Research the company identified by this website: stripe.com", prompt["content"])
        self.assertNotIn("data calls", prompt["content"])
        self.assertEqual(instructions["content"], "Find a task's data source first.")
        self.assertIn("up to 8 data calls (firecrawl_search, people_company_search, people_company_enrich, "
                      "alexandria_library_read)", budget["content"])
        self.assertIn("up to 4 scrapes (firecrawl_scrape)", budget["content"])
        self.assertIn("Catalogue lookups (alexandria_library_search) are free", budget["content"])
        self.assertIn("same turn alongside paid calls, and are capped at 8 per run", budget["content"])
        self.assertEqual(json.loads(user["content"]), {"company_name": "Stripe", "company_domain": "stripe.com"})
        self.assertEqual(mcp.instruction_args, [True])

    def test_no_fetch_budget_hides_the_scrape_tool(self) -> None:
        mcp = FakeMcp()
        _, openai = answered(mcp, max_fetches=0)
        tools, budget = openai.requests[0]["tools"], openai.requests[0]["input"][2]["content"]
        self.assertEqual([t["name"] for t in tools], [n for n in NAMES if n != "firecrawl_scrape"])
        self.assertNotIn("scrape", budget)
        self.assertEqual(mcp.instruction_args, [False])

    def test_alexandria_read_sums_the_credits_of_each_provider_call(self) -> None:
        reply = json.dumps({"data": {"alexandria": [{"provider": "a", "creditsCost": 5}, {"provider": "b", "credits": 3}]}})
        answer, _ = answered(FakeMcp(text=reply), [function_call("c1", "alexandria_library_read", {"calls": []})])
        self.assertEqual((answer.cost_units, answer.raw["calls"][0]["credits"]), (8, 8))

    def test_mcp_credits_reads_each_reported_shape_and_falls_back_to_list_prices(self) -> None:
        credits = firecrawl._mcp_credits
        self.assertEqual(credits(json.dumps({"results": [], "credits": 12}), "people_company_search"), 12)
        self.assertEqual(credits(json.dumps({"providers": [{"credits": 3}, {"credits": 4}]}), "people_company_search"), 7)
        self.assertEqual(credits(json.dumps({"companies": [], "credits_used": 9}), "people_company_enrich"), 9)
        self.assertEqual(credits("summary text", "people_company_search", raw={"structuredContent": {"credits": 6}}), 6)
        self.assertEqual(credits("not json", "firecrawl_search"), 2)
        self.assertEqual(credits("not json", "firecrawl_scrape"), 1)
        self.assertEqual(credits("not json", "alexandria_library_read"), 0)

    def test_paid_budget_refusal_drops_the_tools(self) -> None:
        mcp = FakeMcp()
        answer, openai = answered(
            mcp,
            [function_call("c1", "firecrawl_search", {"query": "a"})],
            [function_call("c2", "alexandria_library_search", {"command": "ls"}), function_call("c3", "firecrawl_search", {"query": "b"})],
            max_tool_calls=1, max_fetches=0,
        )
        self.assertEqual((answer.status, answer.cost_units), ("ok", 7))
        self.assertEqual([c["status"] for c in answer.raw["calls"]], ["ok", "ok", "refused"])
        self.assertEqual(len(mcp.calls), 2)
        self.assertEqual(openai.requests[2]["tools"], [])
        self.assertIn("data call budget exhausted", json.loads(openai.requests[2]["input"][-1]["output"])["error"])

    def test_free_lookups_are_unpriced_capped_and_allowed_beside_a_paid_call(self) -> None:
        mcp = FakeMcp()
        answer, openai = answered(
            mcp,
            [function_call("c1", "alexandria_library_search", {"command": "ls"}),
             function_call("c2", "alexandria_library_search", {"command": "cat"}),
             function_call("c3", "firecrawl_search", {"query": "a"})],
            max_tool_calls=1,
        )
        self.assertEqual([c["status"] for c in answer.raw["calls"]], ["ok", "refused", "ok"])
        self.assertEqual([c["credits"] for c in answer.raw["calls"]], [0, 0, 7])
        self.assertEqual(answer.cost_units, 7)
        self.assertIn("catalogue budget exhausted", json.loads(openai.requests[1]["input"][-2]["output"])["error"])

    def test_tool_error_is_shown_and_not_charged(self) -> None:
        mcp = FakeMcp(error="scrape failed: 404")
        openai = FakeOpenAI([turn([function_call("c1", "firecrawl_scrape", {"url": "https://stripe.com/nope"})]),
                             turn([], json.dumps(EMPTY))])
        answer = adapter(mcp, openai).lookup(STRIPE)
        self.assertEqual((answer.status, answer.cost_units), ("not_found", 0))
        self.assertEqual(json.loads(openai.requests[1]["input"][-1]["output"]), {"tool": "firecrawl_scrape", "error": "scrape failed: 404"})

    def test_account_refusal_by_status_is_our_failure(self) -> None:
        mcp = FakeMcp(http_status=402, error="MCP error (HTTP 402): out of credits")
        openai = FakeOpenAI([turn([function_call("c1", "firecrawl_search", {"query": "a"})])])
        with self.assertRaises(OurFailure):
            adapter(mcp, openai).lookup(STRIPE)

    def test_revoked_key_on_http_200_is_our_failure(self) -> None:
        mcp = FakeMcp(http_status=200, error="API key is invalid or revoked")
        openai = FakeOpenAI([turn([function_call("c1", "firecrawl_search", {"query": "a"})])])
        with self.assertRaises(OurFailure) as raised:
            adapter(mcp, openai).lookup(STRIPE)
        self.assertIn("revoked", str(raised.exception))
        self.assertEqual(len(mcp.calls), 1)

    def test_model_failure_is_our_failure(self) -> None:
        openai = FakeOpenAI([turn([], "not json")])
        with self.assertRaises(OurFailure):
            adapter(FakeMcp(), openai).lookup(STRIPE)

    def test_long_tool_description_is_capped_and_its_tail_lands_in_the_instructions(self) -> None:
        tail = "TAIL_MARKER " * 20
        mcp = firecrawl_mcp.FirecrawlMcp(api_key="k", tools=("firecrawl_search", "firecrawl_scrape"))
        mcp.instructions = "Base server instructions."
        mcp._specs = [
            {"name": "firecrawl_search", "description": "word " * 300 + tail, "inputSchema": {"type": "object"}},
            {"name": "firecrawl_scrape", "description": "scrape " * 300 + "FETCH_TAIL", "inputSchema": {"type": "object"}},
        ]
        specs = mcp.tool_specs(allow_fetch=False)
        self.assertEqual([s["name"] for s in specs], ["firecrawl_search"])
        self.assertLessEqual(len(specs[0]["description"]), firecrawl_mcp.MAX_TOOL_DESCRIPTION)
        self.assertNotIn("TAIL_MARKER", specs[0]["description"])
        instructions = mcp.system_instructions(allow_fetch=False)
        self.assertTrue(instructions.startswith("Base server instructions."))
        self.assertIn("firecrawl_search (continued):", instructions)
        self.assertIn("TAIL_MARKER", instructions)
        self.assertNotIn("FETCH_TAIL", instructions)
        self.assertIn("FETCH_TAIL", mcp.system_instructions(allow_fetch=True))


if __name__ == "__main__":
    unittest.main()
