"""OpenAI-compatible bench path (litellm / vLLM / any /v1/chat/completions).

Unlike llama.cpp native /completion, these servers emit no inline timings —
all metrics are computed CLIENT-SIDE from SSE chunk arrival times, with
`stream_options: {"include_usage": true}` for authoritative token counts.

TTFT  = wall time to the first chunk of any stream payload (reasoning
models emit reasoning first — delta key `reasoning` on vLLM,
`reasoning_content` on tabbyAPI; that latency is real user-facing
latency).

Decode tps resolution — most-authoritative source wins:
  1. usage.completion_tokens_per_sec  (server-accounted generation rate)
  2. usage.completion_tokens / usage.completion_time
  3. client-side TOKEN rate: usage.completion_tokens over the first-to-last
     payload span, only when that span is at least _MIN_CLIENT_SPAN_S.
     Counting SSE chunks instead undercounts speculative-decoding servers
     (vLLM/DFlash2 packs several tokens into one chunk: a 410 t/s stream
     measured as 94 chunks/s in run #267). Chunk count is only a fallback
     when the server reports no token count. Below the span floor the
     server burst-flushed the stream (SSE coalescing): chunk arrival
     measures socket drain, not decode (this produced a 15054 t/s artifact
     on run 17).

n_predict (2026-10-26): the point is ONE streaming request asking for
exactly ``max_tokens`` (= n_predict) tokens, with ``ignore_eos: true`` in
the body. Servers that honor the cap decode exactly n_predict tokens and
end with finish_reason "length" (llama.cpp does; Strata/Maya engines once
they honor it). A server that still stops at EOS decodes fewer — the
shortfall is recorded honestly: the stored point carries n_predict beside
output_tokens, so a short decode is visible in the store, never silent.

Prefill tps ≈ prompt_tokens / ttft (an estimate; flagged as such).
"""

from __future__ import annotations

import json
import time
import urllib.request as urlreq
import urllib.error as uerr

from dataclasses import dataclass

# Client-side chunk timing below this span means the server burst-flushed
# the stream (SSE coalescing): chunk arrival measures socket drain, not
# decode. Run 17 recorded 15054 t/s from a 17 ms span this way.
_MIN_CLIENT_SPAN_S = 0.25


@dataclass
class OpenAIBenchPoint:
    target_tokens: int
    model: str
    ttft_ms: float | None
    decode_tps: float | None  # resolved: server-authoritative > client
    decode_tps_client: float | None  # raw client token rate (usage tokens / span; chunk fallback)
    decode_tps_server: float | None  # usage.completion_tokens_per_sec
    completion_time_s: float | None  # usage.completion_time
    prefill_tps_estimate: float | None  # derived, not server-authoritative
    wall_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    stop_reason: str | None
    mtp_draft_n: int | None = None
    mtp_accepted: int | None = None
    error: str | None = None


def _normalize_base(url: str) -> str:
    url = url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def run_openai_stream_point(base_url: str, model: str, messages: list,
                            api_key: str | None = None,
                            max_tokens: int = 128,
                            timeout_s: float = 300.0,
                            abort=None) -> OpenAIBenchPoint:
    """One streaming request for ``max_tokens`` tokens; measure the decode.

    ``ignore_eos: true`` rides the body so cap-honoring servers decode
    exactly n_predict tokens instead of stopping at the model's EOS
    (module docstring). A server that stops early finishes the point
    short — recorded honestly via the stored n_predict/output_tokens
    pair, never papered over with extra requests.
    """
    body = {
        "model": model, "messages": messages,
        "max_tokens": max_tokens, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urlreq.Request(
        _normalize_base(base_url) + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers=headers)
    t_start = time.monotonic()
    ttft_ms = None
    first_payload_t = None
    last_payload_t = None
    decode_tps_server = None
    completion_time_s = None
    completion_tokens = None
    prompt_tokens = None
    stop_reason = None
    mtp_draft_n = None
    mtp_accepted = None
    err = None
    payload_chunk_count = 0
    try:
        with urlreq.urlopen(req, timeout=timeout_s) as resp:
            for line in resp:
                # Mid-stream abort (ADR 006): a stop requested while the
                # stream is decoding raises here — the point is abandoned
                # (its partial counts are NOT stored as a completed point;
                # only whole points land in the store).
                if abort is not None:
                    abort.check()
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta", {})
                    now = time.monotonic()
                    # TTFT = first chunk of ANY stream payload — reasoning
                    # models emit reasoning before content, and that latency
                    # is real user-facing latency. The reasoning delta key
                    # varies by server: `reasoning` (vLLM) vs
                    # `reasoning_content` (tabbyAPI).
                    reasoning = (delta.get("reasoning")
                                 or delta.get("reasoning_content"))
                    if ttft_ms is None and (reasoning or delta.get("content")):
                        ttft_ms = (now - t_start) * 1000.0
                    if reasoning or delta.get("content"):
                        payload_chunk_count += 1
                        if first_payload_t is None:
                            first_payload_t = now
                        last_payload_t = now
                    fr = choices[0].get("finish_reason")
                    if fr:
                        stop_reason = fr
                usage = chunk.get("usage") or {}
                if usage:
                    completion_tokens = usage.get("completion_tokens",
                                                  completion_tokens)
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    cps = usage.get("completion_tokens_per_sec")
                    if cps:
                        decode_tps_server = round(float(cps), 2)
                    ctime = usage.get("completion_time")
                    if ctime is not None:
                        completion_time_s = float(ctime)
                    # MTP / speculative-decoding acceptance (tabbyAPI):
                    # accepted_prediction_tokens / rejected_prediction_tokens
                    # in the final usage chunk. draft_n = accepted + rejected;
                    # absent fields stay None (honest nulls).
                    acc = usage.get("completion_tokens_details", {}) or {}
                    accepted = acc.get("accepted_prediction_tokens")
                    rejected = acc.get("rejected_prediction_tokens")
                    if accepted is not None and rejected is not None:
                        mtp_accepted = int(accepted)
                        mtp_draft_n = int(accepted) + int(rejected)
    except (uerr.URLError, OSError) as e:
        return OpenAIBenchPoint(
            target_tokens=max_tokens, model=model, ttft_ms=None,
            decode_tps=None, decode_tps_client=None,
            decode_tps_server=None, completion_time_s=None,
            prefill_tps_estimate=None,
            wall_s=time.monotonic() - t_start,
            prompt_tokens=None, completion_tokens=None,
            stop_reason=None, error=str(e))
    wall_s = time.monotonic() - t_start
    decode_tps_client = None
    if (first_payload_t is not None and last_payload_t is not None
            and last_payload_t > first_payload_t):
        gen_span = last_payload_t - first_payload_t
        # Count TOKENS, not SSE chunks: speculative-decoding servers
        # (vLLM/DFlash2) pack several tokens into one delta, so chunk
        # arrival undercounts decode by the acceptance length (run #267:
        # 94 chunks/s for a 410 token/s stream). Usage is authoritative
        # for the count; only fall back to chunks when it is absent.
        if gen_span >= _MIN_CLIENT_SPAN_S:
            if completion_tokens and completion_tokens > 1:
                decode_tps_client = round(
                    (completion_tokens - 1) / gen_span, 2)
            else:
                decode_tps_client = round(payload_chunk_count / gen_span, 2)
    # Resolution order: server per-sec > server tokens/time > client rate.
    decode_tps = decode_tps_server
    if (decode_tps is None and completion_time_s is not None
            and completion_time_s > 0 and completion_tokens):
        decode_tps = round(completion_tokens / completion_time_s, 2)
    if decode_tps is None:
        decode_tps = decode_tps_client
    prefill_est = None
    if ttft_ms is not None and prompt_tokens is not None:
        prefill_est = round(prompt_tokens / (ttft_ms / 1000.0), 1)
    return OpenAIBenchPoint(
        target_tokens=max_tokens, model=model,
        ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
        decode_tps=decode_tps,
        decode_tps_client=decode_tps_client,
        decode_tps_server=decode_tps_server,
        completion_time_s=completion_time_s,
        prefill_tps_estimate=prefill_est,
        wall_s=round(wall_s, 3),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        mtp_draft_n=mtp_draft_n,
        mtp_accepted=mtp_accepted,
        stop_reason=stop_reason, error=err)
