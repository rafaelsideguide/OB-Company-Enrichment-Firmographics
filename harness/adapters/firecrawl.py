"""Firecrawl, in two forms.

The agent setup (firecrawl-agent) runs one agent per company at POST /v2/agent with the shared research instruction and
the shared output schema, the same input every web-research tool gets. The call usually answers synchronously; under
load it returns a job id, which is polled at GET /v2/agent/<id> until the run completes. Firecrawl bills credits per run
(reported as `creditsUsed`); `maxCredits` caps one run so a single company cannot run away with the budget.

The MCP setup (firecrawl-mcp, `settings.mcp: true`) hands the harness's own extraction model Firecrawl's hosted MCP
tools (web search, page scrape, Alexandria library search and read) in a small tool loop over the OpenAI Responses API,
and the model picks which to call. Each data call (search, library read) counts against `max_tool_calls`, each scrape
against `max_fetches`, and free catalogue browsing is capped at `max_tool_calls`; a refused call tells the model to
answer, and the next turn offers no tools. The model's final message is the shared output schema.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from harness import firecrawl_mcp, http_client, llm
from harness.models import Answer, Company
from harness.tool_base import OUR_ACCOUNT, Adapter, OurFailure
from harness.web_research import OUTPUT_SCHEMA, company_record, has_scored_value, instruction, parse_structured_value

URL = "https://api.firecrawl.dev/v2/agent"
COST_UNIT = "firecrawl_credit"
MCP_COST_UNIT = "firecrawl_mcp_call"
# A tool reply handed to the model is cut here; a scraped page or a provider record can run far longer.
MCP_RESULT_CHARS = 24000
MCP_TOOLS_NOTE = """

You have tools: search the web, scrape a page, browse the Alexandria data library with
alexandria_library_search and read a provider's records with alexandria_library_read.
Prefer a provider record when one covers the company; it is typed and sourced. Cite the
URLs or the provider/capability you used in sources. You may make up to {calls} data calls
(search or library read) and {fetches} scrapes; catalogue browsing is free but also capped
at {calls} calls. When a call is refused, answer with what you have."""
# A run still unfinished after this long is recorded as an error. The funding benchmark measured a 57 s median and a
# tail past 180 s, so the cutoff sits far above it.
DEADLINE_S = 600
POLL_S = 1
# A "completed" reply often lacks creditsUsed, or reports 0; the count lands in the same job a moment later. Read the
# finished job again for up to this long before keeping what it gave. Firecrawl keeps a finished job for about 24 hours,
# so a count still missing here can be read from the saved job_id after the run.
CREDITS_WAIT_S = 10


def unwrap(data: Any) -> Any:
    """Some agent responses nest the object under one key named after the schema; take it out when the flat fields
    are absent."""
    if isinstance(data, dict) and len(data) == 1 and not any(k in data for k in OUTPUT_SCHEMA["properties"]):
        inner = next(iter(data.values()))
        if isinstance(inner, dict):
            return inner
    return data


class FirecrawlAgent(Adapter):
    def request_body(self, company: Company) -> dict[str, Any]:
        return {
            "prompt": instruction(company.name, company.domain),
            "model": self.settings.get("model", "spark-2"),
            "schema": OUTPUT_SCHEMA,
            "maxCredits": int(self.settings.get("max_credits", 1500)),
        }

    def lookup(self, company: Company) -> Answer:
        headers = {"Authorization": f"Bearer {self.key('FIRECRAWL_API_KEY')}", "Content-Type": "application/json"}
        connect_before = http_client.connect_ms()
        started = time.monotonic()
        request_body = self.request_body(company)
        body = http_client.request_json("POST", URL, headers=headers, json=request_body, timeout=DEADLINE_S).body
        job_id = body.get("id") or body.get("jobId")
        while True:
            status = body.get("status")
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"Firecrawl agent {status}: {body.get('error') or body.get('message')}")
            if status == "completed" or body.get("data") is not None:
                break
            if not job_id:
                raise ValueError(f"Firecrawl returned no data and no job id (status {status!r})")
            if time.monotonic() - started > DEADLINE_S:
                raise TimeoutError(f"Firecrawl agent {job_id} did not finish within {DEADLINE_S} s")
            time.sleep(POLL_S)
            response = http_client.request("GET", f"{URL}/{job_id}", headers=headers, timeout=60)
            if response.status == 404:  # the job is not always queryable the instant its id comes back
                continue
            if not response.ok:
                raise http_client.HTTPError(response, f"{URL}/{job_id}")
            body = response.body
        # Firecrawl gives no run timestamps, so the time is our own clock less our connection setup. Polls are 1 s
        # apart, so a run that went async can read up to 1 s long.
        latency_ms = round((time.monotonic() - started) * 1000 - (http_client.connect_ms() - connect_before))
        credits = body.get("creditsUsed")
        credit_polls = 0
        waited_from = time.monotonic()
        while not (isinstance(credits, (int, float)) and credits > 0) and job_id \
                and time.monotonic() - waited_from < CREDITS_WAIT_S:
            time.sleep(POLL_S)
            credit_polls += 1
            response = http_client.request("GET", f"{URL}/{job_id}", headers=headers, timeout=60)
            if response.ok and isinstance(response.body, dict) and isinstance(response.body.get("creditsUsed"), (int, float)):
                credits = response.body["creditsUsed"]
        units = credits if isinstance(credits, (int, float)) else None
        raw = {"request": {k: v for k, v in request_body.items() if k != "schema"}, "response": body, "job_id": job_id,
               "credits_used": credits, "credit_polls": credit_polls}
        value = parse_structured_value(unwrap(body.get("data")))
        if not has_scored_value(value):
            return self.answer(company, "not_found", latency_ms=latency_ms, cost_units=units, cost_unit=COST_UNIT, raw=raw)
        return self.answer(
            company, "ok", {**company_record(value).fields(), "sources": value["sources"]},
            latency_ms=latency_ms, cost_units=units, cost_unit=COST_UNIT, raw=raw,
        )


class FirecrawlMcp(Adapter):
    def __init__(self, setup: str, spec: dict[str, Any], env: list[str]) -> None:
        super().__init__(setup, spec, env)
        self.max_tool_calls = int(self.settings.get("max_tool_calls", 8))
        self.max_fetches = int(self.settings.get("max_fetches", 4))
        self.extractor: dict[str, Any] = self.settings.get("extractor") or {}
        # Both are opened on the first lookup, so building the adapter needs no key; a test sets fakes.
        self.mcp: Any = None
        self.openai: Any = None
        self._lock = threading.Lock()

    def clients(self) -> tuple[Any, Any]:
        with self._lock:
            if self.mcp is None:
                self.key("FIRECRAWL_API_KEY")
                mcp = firecrawl_mcp.FirecrawlMcp.from_env(tools=self.settings.get("tools"))
                try:
                    mcp.connect()
                except RuntimeError as exc:
                    status = re.search(r"HTTP (\d+)", str(exc))
                    if status and int(status.group(1)) in OUR_ACCOUNT:
                        raise OurFailure(f"our Firecrawl MCP account: {exc}") from exc
                    raise
                self.mcp = mcp
            if self.openai is None:
                self.openai = llm._client().with_options(timeout=180, max_retries=0)
        return self.mcp, self.openai

    def dispatch(self, mcp: Any, name: str, arguments: dict[str, Any], used: dict[str, int],
                 calls: list[dict[str, Any]]) -> str:
        """Run one tool call within the budgets and return the JSON text the model gets back. A failed call is shown
        to the model and not charged; a refusal of our account ends the lookup as our failure."""
        kind = "fetch" if mcp.is_fetch(name) else "free" if mcp.is_free(name) else "paid"
        limit = self.max_fetches if kind == "fetch" else self.max_tool_calls
        if used[kind] >= limit:
            calls.append({"tool": name, "arguments": arguments, "status": "refused", "elapsed_ms": 0, "chars": 0})
            what = {"paid": "data call", "fetch": "scrape", "free": "catalogue"}[kind]
            return json.dumps({"tool": name, "error": f"{what} budget exhausted ({limit} of {limit} used); answer now"})
        call = mcp.call(name, arguments)
        if call.error and call.http_status in OUR_ACCOUNT:
            raise OurFailure(f"our Firecrawl MCP account: {call.error}")
        calls.append({"tool": name, "arguments": arguments, "status": "error" if call.error else "ok",
                      "elapsed_ms": call.elapsed_ms, "chars": len(call.text)})
        if call.error:
            return json.dumps({"tool": name, "error": call.error})
        used[kind] += 1
        budget = f"{used['paid']} of {self.max_tool_calls} data calls and {used['fetch']} of {self.max_fetches} scrapes used"
        return json.dumps({"tool": name, "budget": budget, "result": call.text[:MCP_RESULT_CHARS]})

    def lookup(self, company: Company) -> Answer:
        mcp, openai = self.clients()
        model = self.extractor.get("model", "gpt-5.6-terra")
        effort = self.extractor.get("reasoning_effort", "medium")
        conversation: list[Any] = [
            {"role": "system", "content": instruction(company.name, company.domain)
             + MCP_TOOLS_NOTE.format(calls=self.max_tool_calls, fetches=self.max_fetches)},
            # The server's own instructions follow, as an MCP client adds them.
            *([{"role": "system", "content": mcp.system_instructions()}] if mcp.system_instructions() else []),
            {"role": "user", "content": json.dumps({"company_name": company.name, "company_domain": company.domain})},
        ]
        tools = mcp.tool_specs(allow_fetch=self.max_fetches > 0)
        used = {"paid": 0, "fetch": 0, "free": 0}
        calls: list[dict[str, Any]] = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        turns = 0
        started = time.perf_counter()
        while True:
            turns += 1
            try:
                response = openai.responses.create(
                    model=model, reasoning={"effort": effort}, input=conversation, tools=tools,
                    include=["reasoning.encrypted_content"], max_output_tokens=4000, store=False,
                    text={"format": {"type": "json_schema", "name": "company_enrichment", "strict": True,
                                     "schema": OUTPUT_SCHEMA}},
                )
                requests = [(item.call_id, item.name, json.loads(item.arguments or "{}"))
                            for item in response.output if item.type == "function_call"]
                if not requests:
                    if response.status != "completed":
                        raise ValueError(f"model turn did not complete: {response.status}")
                    value = parse_structured_value(json.loads(response.output_text))
            except Exception as exc:
                raise OurFailure(f"our extraction model: {type(exc).__name__}: {exc}") from exc
            for key in usage:
                usage[key] += getattr(response.usage, key, 0) or 0
            if not requests:
                break
            conversation += response.output
            for call_id, name, arguments in requests:
                output = self.dispatch(mcp, name, arguments, used, calls)
                conversation.append({"type": "function_call_output", "call_id": call_id, "output": output})
            if any(call["status"] == "refused" for call in calls[-len(requests):]):
                tools = []
        # Our own clock over the whole loop: the model's turns and the tool calls, each MCP call with its own
        # connection setup (the client opens one per call). Unlike the Nimble and Seltz search setups, the model's
        # time is inside the latency here, as there is no vendor call apart from it.
        latency_ms = round((time.perf_counter() - started) * 1000)
        raw = {"calls": calls, "model": {"model": model, "reasoning_effort": effort, "turns": turns, "usage": usage},
               "answer": value}
        # Every call that returned data costs Firecrawl credits (search 2, scrape 1, library read 1 to 15); only
        # catalogue browsing is free.
        cost_units = used["paid"] + used["fetch"]
        if not has_scored_value(value):
            return self.answer(company, "not_found", latency_ms=latency_ms, cost_units=cost_units,
                               cost_unit=MCP_COST_UNIT, raw=raw)
        return self.answer(
            company, "ok", {**company_record(value).fields(), "sources": value["sources"]},
            latency_ms=latency_ms, cost_units=cost_units, cost_unit=MCP_COST_UNIT, raw=raw,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    if (spec.get("settings") or {}).get("mcp"):
        return FirecrawlMcp(setup, spec, env)
    return FirecrawlAgent(setup, spec, env)
