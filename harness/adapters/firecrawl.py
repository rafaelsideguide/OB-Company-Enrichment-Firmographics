"""Firecrawl, in two forms.

The agent setup (firecrawl-agent) runs one agent per company at POST /v2/agent with the shared research instruction and
the shared output schema, the same input every web-research tool gets. The call usually answers synchronously; under
load it returns a job id, which is polled at GET /v2/agent/<id> until the run completes. Firecrawl bills credits per run
(reported as `creditsUsed`); `maxCredits` caps one run so a single company cannot run away with the budget.

The MCP setup (firecrawl-mcp, `settings.mcp: true`, "Firecrawl MCP (Scout + Alexandria)") hands the harness's own
extraction model Firecrawl's hosted MCP tools (web search, page scrape, people and company search and enrich, Alexandria
library search and read) in a small tool loop over the OpenAI Responses API, and the model picks which to call. Each
paid data call counts against `max_tool_calls`, each scrape against `max_fetches` (and scrape is only offered when that
allows it); catalogue browsing is free, capped at `max_tool_calls`, and may run in the same turn as a paid call. A
refused call tells the model to answer, and the next turn offers no tools. Each call is charged the credits its reply
reports, so the cost is in Firecrawl credits like the agent's. The model's final message is the shared output schema.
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
# A tool reply handed to the model is cut here; a scraped page or a provider record can run far longer.
MCP_RESULT_CHARS = 32_000
# A 200 reply can still refuse our key or plan; the server says so in the tool error text.
MCP_ACCOUNT_PHRASES = ("api key is invalid", "invalid api key", "revoked", "insufficient credits", "payment required",
                       "unauthorized")
# List prices for a reply that reports no credits: search 2, scrape 1, anything else 0.
MCP_FALLBACK_CREDITS = {"firecrawl_search": 2.0, "firecrawl_scrape": 1.0}
MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")
MCP_GUIDANCE = ("Prefer a provider record when one covers the company; it is typed and sourced. Cite the URLs or the "
                "provider/capability you used in sources. When a call is refused, answer with what you have.")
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


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    for container in (parsed, parsed.get("data") if isinstance(parsed.get("data"), dict) else None):
        if not isinstance(container, dict):
            continue
        for key in MCP_CREDIT_KEYS:
            val = container.get(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                return float(val)
    data = parsed.get("data")
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        total = 0.0
        found = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            for key in MCP_CREDIT_KEYS:
                val = item.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                    total += float(val)
                    found = True
                    break
        if found:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = item.get("credits")
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                total += float(val)
                found = True
        if found:
            return total
    return None


def _mcp_credits(text: str, tool_name: str, raw: Any = None) -> float:
    """Read exact Firecrawl credits reported in an MCP tool reply, falling back to list defaults."""
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found
    return MCP_FALLBACK_CREDITS.get(tool_name, 0.0)


def account_refusal(status: int, error: str) -> bool:
    """Our key, plan or pacing was refused: by HTTP status, or by a 200 reply whose error text says so."""
    return status in OUR_ACCOUNT or any(phrase in error.lower() for phrase in MCP_ACCOUNT_PHRASES)


def budget_note(mcp: Any, tools: list[dict[str, Any]], calls: int, fetches: int) -> str:
    """The budget rule for the model, from the tools it is offered: paid data calls, scrapes, free catalogue lookups."""
    names = [tool["name"] for tool in tools]
    free = [n for n in names if mcp.is_free(n)]
    fetch = [n for n in names if mcp.is_fetch(n)]
    paid = [n for n in names if n not in free and n not in fetch]
    note = f"You may make up to {calls} data calls ({', '.join(paid)}), each counting as one call"
    if fetch:
        note += f", and up to {fetches} scrapes ({', '.join(fetch)})"
    note += ". "
    if free:
        note += (f"Catalogue lookups ({', '.join(free)}) are free, do not consume the data-call budget, can run in the "
                 f"same turn alongside paid calls, and are capped at {calls} per run. ")
    return note + MCP_GUIDANCE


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
                    if account_refusal(int(status.group(1)) if status else 0, str(exc)):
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
            calls.append({"tool": name, "arguments": arguments, "status": "refused", "elapsed_ms": 0, "chars": 0,
                          "credits": 0.0})
            what = {"paid": "data call", "fetch": "scrape", "free": "catalogue"}[kind]
            return json.dumps({"tool": name, "error": f"{what} budget exhausted ({limit} of {limit} used); answer now"})
        call = mcp.call(name, arguments)
        if call.error and account_refusal(call.http_status, call.error):
            raise OurFailure(f"our Firecrawl MCP account: {name} (HTTP {call.http_status}): {call.error}")
        credits = 0.0 if call.error or kind == "free" else _mcp_credits(call.text, name, raw=call.raw)
        calls.append({"tool": name, "arguments": arguments, "status": "error" if call.error else "ok",
                      "elapsed_ms": call.elapsed_ms, "chars": len(call.text), "credits": credits})
        if call.error:
            return json.dumps({"tool": name, "error": call.error})
        used[kind] += 1
        budget = f"{used['paid']} of {self.max_tool_calls} data calls and {used['fetch']} of {self.max_fetches} scrapes used"
        return json.dumps({"tool": name, "budget": budget, "result": call.text[:MCP_RESULT_CHARS]})

    def lookup(self, company: Company) -> Answer:
        mcp, openai = self.clients()
        model = self.extractor.get("model", "gpt-5.6-terra")
        effort = self.extractor.get("reasoning_effort", "medium")
        allow_fetch = self.max_fetches > 0
        tools = mcp.tool_specs(allow_fetch=allow_fetch)
        # The server's own instructions follow the harness prompt, as an MCP client adds them; then the budget rule.
        instructions = mcp.system_instructions(allow_fetch=allow_fetch)
        conversation: list[Any] = [
            {"role": "system", "content": instruction(company.name, company.domain)},
            *([{"role": "system", "content": instructions}] if instructions else []),
            {"role": "system", "content": budget_note(mcp, tools, self.max_tool_calls, self.max_fetches)},
            {"role": "user", "content": json.dumps({"company_name": company.name, "company_domain": company.domain})},
        ]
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
        cost_units = sum(call["credits"] for call in calls)
        if not has_scored_value(value):
            return self.answer(company, "not_found", latency_ms=latency_ms, cost_units=cost_units, cost_unit=COST_UNIT,
                               raw=raw)
        return self.answer(
            company, "ok", {**company_record(value).fields(), "sources": value["sources"]},
            latency_ms=latency_ms, cost_units=cost_units, cost_unit=COST_UNIT, raw=raw,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    if (spec.get("settings") or {}).get("mcp"):
        return FirecrawlMcp(setup, spec, env)
    return FirecrawlAgent(setup, spec, env)
