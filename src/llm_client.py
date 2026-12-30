"""Unified Groq + Gemini LLM client with disk caching, rate-limit pacing, and cost logging.

Key safeguards:
- Reads keys from Settings (.env); scrubs secrets from all exceptions.
- Passes Gemini key via 'x-goog-api-key' header (never in URL query string).
- Tracks Groq x-ratelimit-* headers to pace before hitting 8K TPM limits and backs
  off exponentially with jitter on HTTP 429, 500, 502, 503, and 504.
- Logs real prompt, completion, and reasoning/thinking tokens on every attempt
  (including failed/retried calls) so cost accounting is 100% honest.
"""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Literal
import httpx

from src.cache import DiskCache
from src.config import Settings, compute_call_cost_usd, validate_allowed_model
from src.models import CallCostRecord


def estimate_token_count(text: str) -> int:
    """Conservative heuristic (~3.6 chars/token for English + JSON punctuation)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.6) + 8)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON object cleanly even if wrapped in markdown fences or returned as a bare JSON list."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"candidates": parsed, "verdicts": parsed, "audits": parsed}
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for opener in ("{", "["):
        idx = cleaned.find(opener)
        if idx != -1:
            try:
                parsed, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(parsed, dict):
                    return parsed
                if isinstance(parsed, list):
                    return {"candidates": parsed, "verdicts": parsed, "audits": parsed}
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("Could not extract valid JSON object or array", cleaned, 0)


def salvage_partial_verdicts_json(raw_text: str) -> dict[str, Any]:
    """Extract all complete verdict dicts emitted before a max-tokens stream truncation."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return {"verdicts": [], "_truncated": True}

    start_search = 0
    v_key = cleaned.find('"verdicts"')
    if v_key != -1:
        arr_open = cleaned.find("[", v_key)
        if arr_open != -1:
            start_search = arr_open + 1

    decoder = json.JSONDecoder()
    salvaged: list[dict[str, Any]] = []
    pos = start_search
    n = len(cleaned)
    while pos < n:
        brace = cleaned.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end_offset = decoder.raw_decode(cleaned[brace:])
            if isinstance(obj, dict) and "index" in obj:
                salvaged.append(obj)
            pos = brace + max(1, end_offset)
        except json.JSONDecodeError:
            # Reached the truncated trailing object
            break
    return {"verdicts": salvaged, "_truncated": True}


class LLMClient:
    """Synchronous HTTP client for Groq and Gemini with disk cache and rate-limit awareness."""

    CACHE_SCHEMA_VERSION = "v1"

    def __init__(
        self,
        settings: Settings,
        cache: DiskCache | None = None,
        max_retries: int = 4,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache or DiskCache(settings.cache_dir, enabled=True)
        self.max_retries = max_retries
        self._client = http_client or httpx.Client(timeout=httpx.Timeout(140.0, connect=10.0))
        self._owns_client = http_client is None
        # Track per-model remaining tokens/min reported by Groq headers
        self._groq_remaining_tpm: dict[str, int] = {}
        self._groq_reset_sec: dict[str, float] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _scrub(self, text: str) -> str:
        out = str(text)
        for secret in (
            self.settings.groq_api_key,
            self.settings.gemini_api_key,
            self.settings.turso_auth_token,
        ):
            if secret and len(secret) > 5:
                out = out.replace(secret, "[REDACTED]")
        return out

    @staticmethod
    def _parse_duration_seconds(raw: str | None) -> float:
        """Parse Groq reset header strings like '2.085s' or '1m12.4s'."""
        if not raw:
            return 0.0
        total = 0.0
        m_min = re.search(r"(\d+)m(?!s)", raw)
        m_sec = re.search(r"(\d+(?:\.\d+)?)s", raw)
        m_ms = re.search(r"(\d+(?:\.\d+)?)ms", raw)
        if m_min:
            total += float(m_min.group(1)) * 60.0
        if m_sec:
            total += float(m_sec.group(1))
        if m_ms and not m_sec:
            total += float(m_ms.group(1)) / 1000.0
        return total

    @staticmethod
    def detect_provider(model_id: str) -> Literal["groq", "gemini"]:
        clean = model_id.removeprefix("models/").lower()
        if clean.startswith("gemini-"):
            return "gemini"
        return "groq"

    def complete_json(
        self,
        *,
        stage: Literal["generate", "verify", "eval_judge"],
        model: str,
        prompt: str,
        ledger: list[CallCostRecord],
        temperature: float = 0.0,
        max_output_tokens: int = 2200,
        use_cache: bool = True,
        allow_eval_judge: bool = False,
    ) -> dict[str, Any]:
        """Execute a structured JSON call, logging every attempt into `ledger`."""
        validate_allowed_model(model, allow_eval_judge=allow_eval_judge)
        clean_model = model.removeprefix("models/")
        provider = self.detect_provider(clean_model)

        cache_key = {
            "v": self.CACHE_SCHEMA_VERSION,
            "provider": provider,
            "model": clean_model,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "prompt": prompt,
        }
        if use_cache and self.cache.enabled:
            cached = self.cache.get("llm", cache_key)
            if cached is not None:
                # Preserve exact historical token counts so cost/1000 facts stays accurate on cached runs,
                # while marking cache_hit=True so live spend vs modelled paid cost are distinguishable.
                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider=provider,
                        model=clean_model,
                        attempt=1,
                        cache_hit=True,
                        prompt_tokens=int(cached.get("prompt_tokens", 0)),
                        completion_tokens=int(cached.get("completion_tokens", 0)),
                        reasoning_tokens=int(cached.get("reasoning_tokens", 0)),
                        total_tokens=int(cached.get("total_tokens", 0)),
                        latency_ms=float(cached.get("latency_ms", 0.0)),
                        paid_cost_usd=compute_call_cost_usd(
                            clean_model,
                            int(cached.get("prompt_tokens", 0)),
                            int(cached.get("completion_tokens", 0)),
                        ),
                        succeeded=True,
                    )
                )
                return cached["parsed_json"]

        if provider == "groq":
            result = self._call_groq_with_retry(
                stage=stage,
                model=clean_model,
                prompt=prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                ledger=ledger,
            )
        else:
            result = self._call_gemini_with_retry(
                stage=stage,
                model=clean_model,
                prompt=prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                ledger=ledger,
            )

        if use_cache and self.cache.enabled and not result.get("parsed_json", {}).get("_truncated"):
            self.cache.set("llm", cache_key, result)
        return result["parsed_json"]

    def _pace_groq_if_needed(self, model: str, est_tokens: int) -> None:
        rem = self._groq_remaining_tpm.get(model)
        if rem is not None and rem < max(est_tokens + 400, 2200):
            wait_s = min(max(self._groq_reset_sec.get(model, 6.0) + 1.0, 2.0), 45.0)
            time.sleep(wait_s)

    def _update_groq_headers(self, model: str, headers: httpx.Headers) -> None:
        rem_tok = headers.get("x-ratelimit-remaining-tokens")
        rst_tok = headers.get("x-ratelimit-reset-tokens")
        if rem_tok is not None and rem_tok.isdigit():
            self._groq_remaining_tpm[model] = int(rem_tok)
        if rst_tok is not None:
            self._groq_reset_sec[model] = self._parse_duration_seconds(rst_tok)

    def _call_groq_with_retry(
        self,
        *,
        stage: Literal["generate", "verify", "eval_judge"],
        model: str,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        ledger: list[CallCostRecord],
    ) -> dict[str, Any]:
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing from environment / .env.")

        est_total = estimate_token_count(prompt) + 900
        self._pace_groq_if_needed(model, est_total)

        payload: dict[str, Any] = {
            "model": model,
            # Per Groq GPT-OSS docs: put full instructions in user message for cleanest adherence
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_completion_tokens": max_output_tokens,
        }
        if "gpt-oss" in model:
            payload["reasoning_effort"] = "low"
            payload["reasoning_format"] = "parsed"
        elif "qwen" in model:
            payload["reasoning_effort"] = "none"

        effective_retries = max(self.max_retries, 8) if stage == "eval_judge" else self.max_retries
        last_err = "unknown_error"
        for attempt in range(1, effective_retries + 1):
            t0 = time.perf_counter()
            p_tok = c_tok = r_tok = t_tok = 0
            try:
                resp = self._client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.settings.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._update_groq_headers(model, resp.headers)

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"http_{resp.status_code}"
                    ledger.append(
                        CallCostRecord(
                            stage=stage,
                            provider="groq",
                            model=model,
                            attempt=attempt,
                            latency_ms=latency_ms,
                            succeeded=False,
                            error_type=last_err,
                        )
                    )
                    retry_after = float(resp.headers.get("retry-after") or 0.0)
                    rst = self._parse_duration_seconds(resp.headers.get("x-ratelimit-reset-tokens"))
                    backoff = max(retry_after, rst, (2 ** attempt) + random.uniform(0.3, 1.2))
                    if attempt < self.max_retries:
                        time.sleep(min(backoff, 35.0))
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                r_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))
                choice0 = body["choices"][0]
                content = (choice0.get("message") or {}).get("content") or ""
                finish_reason = choice0.get("finish_reason") or ""
                try:
                    parsed = extract_json_object(content)
                except json.JSONDecodeError:
                    if stage == "verify" and (finish_reason == "length" or '"verdicts"' in content or not content.strip()):
                        parsed = salvage_partial_verdicts_json(content)
                    else:
                        raise

                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="groq",
                        model=model,
                        attempt=attempt,
                        cache_hit=False,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        latency_ms=latency_ms,
                        paid_cost_usd=compute_call_cost_usd(model, p_tok, c_tok),
                        succeeded=True,
                    )
                )
                return {
                    "parsed_json": parsed,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "total_tokens": t_tok,
                    "latency_ms": latency_ms,
                }
            except (json.JSONDecodeError, KeyError) as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_err = f"invalid_json:{type(exc).__name__}"
                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="groq",
                        model=model,
                        attempt=attempt,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        paid_cost_usd=compute_call_cost_usd(model, p_tok, c_tok) if (p_tok or c_tok) else 0.0,
                        latency_ms=latency_ms,
                        succeeded=False,
                        error_type=last_err,
                    )
                )
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                raise RuntimeError(f"Groq JSON parse failed after {attempt} attempts.") from exc
            except httpx.HTTPError as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_err = self._scrub(f"httpx:{type(exc).__name__}")
                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="groq",
                        model=model,
                        attempt=attempt,
                        latency_ms=latency_ms,
                        succeeded=False,
                        error_type=last_err,
                    )
                )
                if attempt < self.max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.2, 1.0))
                    continue
                raise RuntimeError(f"Groq request failed: {self._scrub(str(exc))}") from None

        raise RuntimeError(f"Groq call exhausted retries ({last_err}).")

    def _call_gemini_with_retry(
        self,
        *,
        stage: Literal["generate", "verify", "eval_judge"],
        model: str,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        ledger: list[CallCostRecord],
    ) -> dict[str, Any]:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is missing from environment / .env.")

        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "responseMimeType": "application/json",
            "maxOutputTokens": max_output_tokens,
        }
        # Keep thinking overhead controlled on Gemini 3.8 judge; gemini-3.5-flash-lite emits 0 thinking tokens by default
        if "gemini-3.8" in model:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

        effective_retries = max(self.max_retries, 8) if stage == "eval_judge" else self.max_retries
        last_err = "unknown_error"
        for attempt in range(1, effective_retries + 1):
            if attempt == 1:
                # Gentle free-tier RPM pacing (~15 RPM cap on Google AI Studio Free Tier), outside latency timer
                time.sleep(3.0)
            t0 = time.perf_counter()
            p_tok = c_tok = r_tok = t_tok = 0
            try:
                resp = self._client.post(
                    url,
                    json=payload,
                    headers={
                        "x-goog-api-key": self.settings.gemini_api_key,
                        "Content-Type": "application/json",
                    },
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"http_{resp.status_code}"
                    ledger.append(
                        CallCostRecord(
                            stage=stage,
                            provider="gemini",
                            model=model,
                            attempt=attempt,
                            latency_ms=latency_ms,
                            succeeded=False,
                            error_type=last_err,
                        )
                    )
                    retry_after = float(resp.headers.get("retry-after") or 0.0)
                    backoff = max(retry_after, min(30.0, (2 ** attempt) + random.uniform(0.5, 2.0)))
                    if attempt < effective_retries:
                        time.sleep(backoff)
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                body = resp.json()
                meta = body.get("usageMetadata") or {}
                p_tok = int(meta.get("promptTokenCount", 0))
                vis_tok = int(meta.get("candidatesTokenCount", 0))
                r_tok = int(meta.get("thoughtsTokenCount", 0))
                # Gemini Paid Tier bills output + thinking tokens together at the output rate
                c_tok = vis_tok + r_tok
                t_tok = int(meta.get("totalTokenCount", p_tok + c_tok))
                parts = (body.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                finish_reason = (body.get("candidates") or [{}])[0].get("finishReason") or ""
                text_out = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                try:
                    parsed = extract_json_object(text_out)
                except json.JSONDecodeError:
                    if stage == "verify" and ("MAX_TOKENS" in str(finish_reason) or '"verdicts"' in text_out or not text_out.strip()):
                        parsed = salvage_partial_verdicts_json(text_out)
                    else:
                        raise

                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="gemini",
                        model=model,
                        attempt=attempt,
                        cache_hit=False,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        latency_ms=latency_ms,
                        paid_cost_usd=compute_call_cost_usd(model, p_tok, c_tok),
                        succeeded=True,
                    )
                )
                return {
                    "parsed_json": parsed,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "total_tokens": t_tok,
                    "latency_ms": latency_ms,
                }
            except (json.JSONDecodeError, KeyError, IndexError) as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_err = f"invalid_json:{type(exc).__name__}"
                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="gemini",
                        model=model,
                        attempt=attempt,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        paid_cost_usd=compute_call_cost_usd(model, p_tok, c_tok) if (p_tok or c_tok) else 0.0,
                        latency_ms=latency_ms,
                        succeeded=False,
                        error_type=last_err,
                    )
                )
                if attempt < effective_retries:
                    time.sleep(1.5 * attempt)
                    continue
                raise RuntimeError(f"Gemini JSON parse failed after {attempt} attempts.") from exc
            except httpx.HTTPError as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_err = self._scrub(f"httpx:{type(exc).__name__}")
                ledger.append(
                    CallCostRecord(
                        stage=stage,
                        provider="gemini",
                        model=model,
                        attempt=attempt,
                        latency_ms=latency_ms,
                        succeeded=False,
                        error_type=last_err,
                    )
                )
                retry_cap = 2 if isinstance(exc, httpx.TimeoutException) else effective_retries
                if attempt < retry_cap:
                    time.sleep(min(20.0, (2 ** attempt) + random.uniform(0.5, 1.5)))
                    continue
                raise RuntimeError(f"Gemini request failed: {self._scrub(str(exc))}") from None

        raise RuntimeError(f"Gemini call exhausted retries ({last_err}).")
