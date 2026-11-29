"""Training reward and held-out evaluation verifier for diff-grounded PR reviews.

Pass the PR diff and its trusted metadata to evaluate_pr_review. Metadata uses
valid_lines and expected_bugs, as in the baseline evaluator. A judgeable bug
also needs audited cwe and root_cause fields. An anchor may be a single line
(line) or an inclusive span (line_start, line_end).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from statistics import fmean, pstdev
from threading import Event, Lock
import time
from typing import Callable
from urllib import error, request

from scripts.eval_prompt_matched_baseline import (
    canonicalize_relative_path,
    strict_json_loads,
)

JUDGE_PROMPT = Path(__file__).with_name("prompts") / "verifier_v3_judge.txt"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GROQ_OPENAI_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
_NON_CHAT_MODEL_TOKENS: tuple[str, ...] = (
    "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
    "embed", "moderation", "rerank", "audio", "speech", "allam",
    "openrouter/free", "openrouter/auto",
)
_DISCOVERED_FREE_CACHE: dict[tuple[str, tuple[str, ...]], list[str]] = {}
_DISCOVERED_FREE_OPENROUTER_IDS: set[str] = set()
DEFAULT_GEMINI_JUDGE_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_EVAL_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
)
DEFAULT_GROQ_EVAL_MODEL = DEFAULT_GROQ_EVAL_MODELS[0]
DEFAULT_OPENROUTER_FREE_EVAL_MODELS: tuple[str, ...] = (
    "meta-llama/llama-3.3-70b-instruct:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
    "deepseek/deepseek-r1-0528:free",
)
REWARD_CHANNELS = ("R_format", "R_ground", "R_semantic", "R_abstain")
LINE_TOLERANCE = 3
FINDING_FIELDS = {"file", "line_start", "line_end", "cwe", "root_cause", "fix"}
COMPLETION_PATTERN = re.compile(r"\A\s*<think>(.*?)</think>(.*)\Z", re.DOTALL)
HARMONY_PATTERN = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>.*?<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|\Z)",
    re.DOTALL,
)
CWE_PATTERN = re.compile(r"CWE-[1-9][0-9]*")
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_BACKOFF_DELAYS: tuple[float, ...] = (2.0, 6.0, 15.0)
_MODAL_FALLBACK_WARNED = False


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive_line(value: object) -> bool:
    return type(value) is int and value > 0


def _valid_span(start: object, end: object) -> bool:
    return _positive_line(start) and _positive_line(end) and start <= end


@dataclass(frozen=True)
class JudgeRubric:
    audit_reasoning: str
    cwe_match: int
    root_cause_accurate: int
    hallucinated_mechanism: bool
    fix_valid: int
    essential_pass: int

    def __post_init__(self) -> None:
        if not _nonblank(self.audit_reasoning):
            raise ValueError("Judge audit_reasoning must be nonblank")
        if type(self.hallucinated_mechanism) is not bool:
            raise ValueError("Judge hallucinated_mechanism must be a boolean")
        for value in (self.cwe_match, self.root_cause_accurate, self.fix_valid, self.essential_pass):
            if type(value) is not int or value not in (0, 1):
                raise ValueError("Judge checklist values must be integers 0 or 1")

    @property
    def passes_essentials(self) -> bool:
        return bool(
            self.essential_pass and self.cwe_match and self.root_cause_accurate
            and not self.hallucinated_mechanism
        )

    @classmethod
    def from_json(cls, raw: str) -> JudgeRubric:
        parsed = strict_json_loads(raw)
        if not isinstance(parsed, dict) or parsed.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Judge response does not match JudgeRubric")
        return cls(**parsed)


Judge = Callable[[str, dict, dict], JudgeRubric]


class Gate2Cache:
    """Persist successful verdicts and coalesce duplicate requests concurrently."""

    def __init__(self, path: str | Path, *, namespace: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.namespace = [namespace, JUDGE_PROMPT.read_text(encoding="utf-8")]
        self.lock = Lock()
        self.db_lock = Lock()
        self.inflight: dict[tuple[str, str, str], Event] = {}
        self.memory: OrderedDict[tuple[str, str, str], JudgeRubric] = OrderedDict()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS gate2 (
                scope TEXT NOT NULL, pr_id TEXT NOT NULL, finding TEXT NOT NULL, verdict TEXT NOT NULL,
                PRIMARY KEY (scope, pr_id, finding)
            )""")

    def _read_db(self, key: tuple[str, str, str]) -> JudgeRubric | None:
        with self.db_lock, closing(sqlite3.connect(self.path, timeout=150)) as db:
            row = db.execute(
                "SELECT verdict FROM gate2 WHERE scope = ? AND pr_id = ? AND finding = ?", key
            ).fetchone()
            return JudgeRubric.from_json(row[0]) if row else None

    def _write_db(self, key: tuple[str, str, str], verdict: JudgeRubric) -> None:
        with self.db_lock, closing(sqlite3.connect(self.path, timeout=150)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO gate2 VALUES (?, ?, ?, ?)",
                (*key, json.dumps(asdict(verdict))),
            )

    def _load_or_judge(self, key: tuple[str, str, str], call: Callable[[], JudgeRubric]) -> JudgeRubric:
        cached = self._read_db(key)
        if cached is not None:
            return cached
        verdict = call()
        self._write_db(key, verdict)
        return verdict

    def judge(self, pr_id: str, diff: str, reference: dict, finding: dict, judge: Judge) -> JudgeRubric:
        normalized = dict(finding)
        for key in ("root_cause", "fix"):
            normalized[key] = re.sub(r"\s+", " ", finding[key].strip()).lower().rstrip(".;")
        scope = sha256(json.dumps(
            [self.namespace, diff, reference], sort_keys=True
        ).encode()).hexdigest()
        cache_key = (scope, pr_id, json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        while True:
            with self.lock:
                if cache_key in self.memory:
                    self.memory.move_to_end(cache_key)
                    return self.memory[cache_key]
                wait_event = self.inflight.get(cache_key)
                if wait_event is None:
                    my_event = Event()
                    self.inflight[cache_key] = my_event
                    break
            wait_event.wait()
        try:
            verdict = self._load_or_judge(cache_key, lambda: judge(diff, reference, finding))
            with self.lock:
                self.memory[cache_key] = verdict
                if len(self.memory) > 8192:
                    self.memory.popitem(last=False)
                self.memory.move_to_end(cache_key)
                return verdict
        finally:
            with self.lock:
                done = self.inflight.pop(cache_key, None)
                if done is not None:
                    done.set()


def model_family(model_name: str) -> str:
    """Classify a model identifier into a canonical family for SPEC §2.2 cross-family checks."""
    lower = (model_name or "").strip().lower()
    if "qwen" in lower:
        return "qwen"
    if "llama" in lower or "nemotron" in lower:
        return "llama"
    if "mistral" in lower or "ministral" in lower or "mixtral" in lower:
        return "mistral"
    if "gemini" in lower:
        return "gemini"
    if "gemma" in lower:
        return "gemma"
    if "gpt-oss" in lower or "openai" in lower or "gpt-" in lower:
        return "openai"
    if "claude" in lower or "anthropic" in lower:
        return "anthropic"
    if "deepseek" in lower:
        return "deepseek"
    return lower.split("/", 1)[0] if "/" in lower else lower


def _is_free_model(provider: str, model: str) -> bool:
    if provider in ("gemini", "groq"):
        return True
    cleaned = model.strip()
    return cleaned.endswith(":free") or cleaned in _DISCOVERED_FREE_OPENROUTER_IDS


def _is_zero_price(value: object) -> bool:
    try:
        return value is not None and float(str(value)) == 0.0
    except (TypeError, ValueError):
        return False


def _rank_discovered_model(model_id: str) -> tuple[int, int, str]:
    lower = model_id.lower()
    param_match = re.search(r"(\d+)b\b", lower)
    params = int(param_match.group(1)) if param_match else 0
    family_bonus = 0
    if any(tok in lower for tok in ("llama-4", "llama-3.3", "gpt-oss", "deepseek", "mistral-small", "mistral-large")):
        family_bonus = 2
    elif any(tok in lower for tok in ("llama-3.1", "llama-3", "mistral", "kimi", "glm")):
        family_bonus = 1
    return (family_bonus, params, lower)


def discover_live_free_models(
    provider: str,
    api_key: str,
    *,
    excluded_families: set[str] | frozenset[str] = frozenset(),
    limit: int = 8,
    timeout: float = 15.0,
) -> list[str]:
    """Query Groq or OpenRouter /models to auto-discover currently live $0 cross-family chat models."""
    cache_key = (provider, tuple(sorted(excluded_families)))
    if cache_key in _DISCOVERED_FREE_CACHE:
        return list(_DISCOVERED_FREE_CACHE[cache_key][:limit])

    if provider == "groq":
        url = GROQ_MODELS_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "halo-sec-reviewer/0.2",
        }
    elif provider == "openrouter":
        url = OPENROUTER_MODELS_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "halo-sec-reviewer/0.2",
            "HTTP-Referer": "https://github.com/NofilKhan26/halo-reviewer-showcase",
            "X-Title": "halo-sec-reviewer",
        }
    else:
        return []

    req = request.Request(url, headers=headers)
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[discover:{provider}] /models lookup failed ({exc}); using static defaults.", flush=True)
        return []

    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return []

    discovered: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("id") or "").strip()
        if not mid:
            continue
        lower = mid.lower()
        if any(tok in lower for tok in _NON_CHAT_MODEL_TOKENS):
            continue
        if provider == "groq" and entry.get("active") is False:
            continue
        if provider == "openrouter":
            pricing = entry.get("pricing")
            if not isinstance(pricing, dict):
                continue
            if not (_is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))):
                continue
        if model_family(mid) in excluded_families:
            continue
        discovered.append(mid)
        if provider == "openrouter":
            _DISCOVERED_FREE_OPENROUTER_IDS.add(mid)

    discovered.sort(key=_rank_discovered_model, reverse=True)
    _DISCOVERED_FREE_CACHE[cache_key] = discovered
    return list(discovered[:limit])


class _RateLimiter:
    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                time.sleep(self._next_at - now)
                now = time.monotonic()
            self._next_at = now + self.min_interval


def resolve_judge_config() -> tuple[str, str, str, str]:
    """Resolve (provider, url, api_key, model) from environment variables.

    Supports Google AI Studio (gemini), Groq free tier (groq), and OpenRouter (openrouter).
    """
    provider = os.environ.get("JUDGE_PROVIDER", "").strip().lower()
    if not provider:
        if os.environ.get("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("GROQ_API_KEY"):
            provider = "groq"
        else:
            provider = "openrouter"

    if provider == "gemini":
        url = os.environ.get("JUDGE_BASE_URL") or GEMINI_OPENAI_URL
        key = os.environ.get("JUDGE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        model = (
            os.environ.get("JUDGE_MODEL")
            or os.environ.get("GEMINI_JUDGE_MODEL")
            or DEFAULT_GEMINI_JUDGE_MODEL
        )
        if not key:
            raise ValueError("Set GEMINI_API_KEY (or JUDGE_API_KEY) for Gemini Gate 2")
        return provider, url, key, model

    if provider == "groq":
        url = os.environ.get("JUDGE_BASE_URL") or GROQ_OPENAI_URL
        key = os.environ.get("JUDGE_API_KEY") or os.environ.get("GROQ_API_KEY")
        model = (
            os.environ.get("JUDGE_MODEL")
            or os.environ.get("GROQ_EVAL_MODEL")
            or DEFAULT_GROQ_EVAL_MODEL
        )
        if not key:
            raise ValueError("Set GROQ_API_KEY (or JUDGE_API_KEY) for Groq Gate 2")
        return provider, url, key, model

    if provider == "openrouter":
        url = os.environ.get("JUDGE_BASE_URL") or OPENROUTER_URL
        key = os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        model = os.environ.get("JUDGE_MODEL") or os.environ.get("OPENROUTER_JUDGE_MODEL")
        if not model or not key:
            raise ValueError("Set OPENROUTER_JUDGE_MODEL and OPENROUTER_API_KEY for Gate 2")
        return provider, url, key, model

    raise ValueError(f"Unsupported JUDGE_PROVIDER: {provider!r} (use 'gemini', 'groq', or 'openrouter')")


def resolve_judge_chain(
    role: str,
    *,
    student_model: str = "",
    train_judge_model: str = "",
    allow_paid: bool = False,
    discover_live: bool = False,
) -> list[tuple[str, str, str, str]]:
    """Build an ordered, cross-family, $0.00-safe judge candidate list for 'train' or 'eval'."""
    if role not in ("train", "eval"):
        raise ValueError(f"Unsupported judge role: {role!r} (use 'train' or 'eval')")

    excluded: set[str] = set()
    if student_model:
        excluded.add(model_family(student_model))
    if "gemma" in excluded:
        excluded.add("gemini")
    if role == "eval":
        excluded.add("qwen")
        excluded.add("gemini")
        if train_judge_model:
            excluded.add(model_family(train_judge_model))

    candidates: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add_candidate(provider: str, url: str, key: str | None, model: str | None) -> None:
        if not key or not model:
            return
        model = model.strip()
        if not model:
            return
        if not allow_paid and not _is_free_model(provider, model):
            return
        family = model_family(model)
        if family in excluded:
            return
        pair = (provider, model)
        if pair not in seen:
            seen.add(pair)
            candidates.append((provider, url, key, model))

    gemini_key = os.environ.get("GEMINI_API_KEY")
    gemini_model = os.environ.get("GEMINI_JUDGE_MODEL") or DEFAULT_GEMINI_JUDGE_MODEL
    groq_key = os.environ.get("GROQ_API_KEY")
    groq_model = os.environ.get("GROQ_EVAL_MODEL") or DEFAULT_GROQ_EVAL_MODEL
    or_key = os.environ.get("OPENROUTER_API_KEY")
    or_eval_models_raw = os.environ.get("EVAL_OPENROUTER_MODELS") or os.environ.get("OPENROUTER_JUDGE_MODEL") or ""
    or_extra = [m.strip() for m in or_eval_models_raw.split(",") if m.strip()]

    live_groq = (
        discover_live_free_models("groq", groq_key, excluded_families=excluded)
        if (discover_live and groq_key)
        else []
    )
    live_or = (
        discover_live_free_models("openrouter", or_key, excluded_families=excluded)
        if (discover_live and or_key)
        else []
    )

    if role == "train":
        add_candidate("gemini", os.environ.get("GEMINI_BASE_URL") or GEMINI_OPENAI_URL, gemini_key, gemini_model)
        for model in (*live_groq, groq_model, *DEFAULT_GROQ_EVAL_MODELS):
            add_candidate("groq", GROQ_OPENAI_URL, groq_key, model)
        for model in (*live_or, *or_extra, *DEFAULT_OPENROUTER_FREE_EVAL_MODELS):
            add_candidate("openrouter", OPENROUTER_URL, or_key, model)
    else:
        # Prefer Groq free tier (1,000 RPD) over OpenRouter $0 account-wide 50 RPD cap when cross-family.
        for model in (*live_groq, groq_model, *DEFAULT_GROQ_EVAL_MODELS):
            add_candidate("groq", GROQ_OPENAI_URL, groq_key, model)
        for model in (*live_or, *or_extra, *DEFAULT_OPENROUTER_FREE_EVAL_MODELS):
            add_candidate("openrouter", OPENROUTER_URL, or_key, model)

    if not candidates:
        raise ValueError(
            f"No eligible cross-family {'free ' if not allow_paid else ''}judge configured for role={role!r} "
            f"(excluded families={sorted(excluded)}). Set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY."
        )
    return candidates


def make_judge(
    role: str,
    *,
    student_model: str = "",
    train_judge_model: str = "",
    allow_paid: bool = False,
    discover_live: bool = False,
    backoff_delays: tuple[float, ...] = DEFAULT_BACKOFF_DELAYS,
    openrouter_min_interval: float = 3.5,
    groq_min_interval: float = 2.1,
    gemini_min_interval: float = 0.0,
) -> tuple[Judge, list[tuple[str, str]]]:
    """Create a paced, retrying, cross-family Gate 2 judge callable and return its (provider, model) chain."""
    chain = resolve_judge_chain(
        role,
        student_model=student_model,
        train_judge_model=train_judge_model,
        allow_paid=allow_paid,
        discover_live=discover_live,
    )
    limiters = {
        "openrouter": _RateLimiter(openrouter_min_interval),
        "groq": _RateLimiter(groq_min_interval),
        "gemini": _RateLimiter(gemini_min_interval),
    }

    def judge_fn(diff: str, reference: dict, finding: dict) -> JudgeRubric:
        failures: list[str] = []
        last_exc: Exception | None = None
        for config in chain:
            provider, _, _, model = config
            try:
                return _request_judge_with_retry(
                    config,
                    diff,
                    reference,
                    finding,
                    limiter=limiters.get(provider),
                    backoff_delays=backoff_delays,
                )
            except (RuntimeError, ValueError) as exc:
                failures.append(f"{provider}:{model} -> {exc}")
                last_exc = exc
                print(
                    f"[judge:{role}] {provider}:{model} failed ({exc}); falling back...",
                    flush=True,
                )
        summary = "\n  - ".join(failures)
        raise RuntimeError(f"All Gate 2 judges failed for role={role!r}:\n  - {summary}") from last_exc

    return judge_fn, [(provider, model) for provider, _, _, model in chain]


def openrouter_judge(diff: str, reference: dict, finding: dict) -> JudgeRubric:
    """Call the configured Gate 2 structured-output judge (OpenRouter, Groq, or Gemini)."""
    config = resolve_judge_config()
    try:
        return _request_judge_with_retry(config, diff, reference, finding, backoff_delays=())
    except RuntimeError as exc:
        if config[0] != "gemini" or not os.environ.get("OPENROUTER_JUDGE_MODEL", "").endswith(":free"):
            raise
        if not isinstance(exc.__cause__, error.HTTPError) or exc.__cause__.code not in RETRYABLE_HTTP_CODES:
            raise
        model = os.environ["OPENROUTER_JUDGE_MODEL"]
        key = os.environ.get("OPENROUTER_API_KEY")
        if not model.endswith(":free") or "qwen" in model.lower() or not key:
            raise ValueError("Gemini backup requires a cross-family OpenRouter :free model and OPENROUTER_API_KEY")
        return _request_judge_with_retry(
            ("openrouter", OPENROUTER_URL, key, model), diff, reference, finding, backoff_delays=()
        )


def _request_judge_with_retry(
    config: tuple[str, str, str, str],
    diff: str,
    reference: dict,
    finding: dict,
    *,
    limiter: _RateLimiter | None = None,
    backoff_delays: tuple[float, ...] = DEFAULT_BACKOFF_DELAYS,
) -> JudgeRubric:
    delays = (0.0, *backoff_delays)
    last_exc: Exception | None = None
    for attempt, delay in enumerate(delays):
        if delay > 0.0:
            time.sleep(delay)
        if limiter is not None:
            limiter.wait()
        try:
            return _request_judge(config, diff, reference, finding)
        except RuntimeError as exc:
            cause = exc.__cause__
            retryable = (
                (isinstance(cause, error.HTTPError) and cause.code in RETRYABLE_HTTP_CODES)
                or (isinstance(cause, (error.URLError, TimeoutError)) and not isinstance(cause, error.HTTPError))
            )
            last_exc = exc
            if not retryable or attempt == len(delays) - 1:
                raise
    assert last_exc is not None
    raise last_exc


def _strip_judge_json_fence(raw: str) -> str:
    """Strip optional outer ```json fences or leading/trailing prose around a judge JSON object."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1].strip()
    return text


def _request_judge(config: tuple[str, str, str, str], diff: str, reference: dict, finding: dict) -> JudgeRubric:
    provider, url, key, model = config
    bit = {"type": "integer", "enum": [0, 1]}
    properties = {
        "audit_reasoning": {"type": "string"},
        "cwe_match": bit,
        "root_cause_accurate": bit,
        "hallucinated_mechanism": {"type": "boolean"},
        "fix_valid": bit,
        "essential_pass": bit,
    }
    judge_input = {
        "pr_diff": diff,
        "ground_truth": reference,
        "candidate_finding": finding,
    }
    is_free_or = provider == "openrouter" and (
        model.endswith(":free") or model in _DISCOVERED_FREE_OPENROUTER_IDS
    )
    use_json_object = provider == "groq" or is_free_or
    response_format: dict = (
        {"type": "json_object"}
        if use_json_object
        else {
            "type": "json_schema",
            "json_schema": {
                "name": "JudgeRubric",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }
    )
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT.read_text(encoding="utf-8")},
            {"role": "user", "content": json.dumps(judge_input)},
        ],
        "temperature": 0,
        "response_format": response_format,
    }
    if provider == "openrouter" and not is_free_or:
        payload["provider"] = {"require_parameters": True}
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-sec-reviewer/0.2",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/NofilKhan26/halo-reviewer-showcase"
        headers["X-Title"] = "halo-sec-reviewer"
    http_request = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with request.urlopen(http_request, timeout=60) as response:
            envelope = strict_json_loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"{provider} HTTP {exc.code} for model={model!r}: {detail}") from exc
    except (error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"{provider} network error for model={model!r}: {exc}") from exc
    try:
        content = envelope["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"{provider} returned no judge message") from exc
    if not _nonblank(content):
        raise ValueError(f"{provider} returned an empty judge message")
    return JudgeRubric.from_json(_strip_judge_json_fence(content))


def normalize_harmony_completion(completion: str) -> str:
    """Translate OpenAI Harmony analysis/final channels into <think>...</think>JSON."""
    if not isinstance(completion, str) or "<|channel|>" not in completion:
        return completion
    match = HARMONY_PATTERN.search(completion)
    if not match:
        return completion
    analysis, final = match.groups()
    return f"<think>{analysis.strip()}</think>{final.strip()}"


def parse_findings(completion: str, *, allow_harmony: bool = False) -> list[dict] | None:
    """Extract findings without access to the diff or ground truth."""
    if allow_harmony and isinstance(completion, str):
        completion = normalize_harmony_completion(completion)
    match = COMPLETION_PATTERN.fullmatch(completion) if isinstance(completion, str) else None
    if not match:
        return None
    reasoning, raw_findings = match.groups()
    if not reasoning.strip() or "<think>" in reasoning:
        return None
    try:
        findings = strict_json_loads(raw_findings)
    except (ValueError, RecursionError):
        return None
    if not isinstance(findings, list):
        return None
    for finding in findings:
        if not isinstance(finding, dict) or finding.keys() != FINDING_FIELDS:
            return None
        file = canonicalize_relative_path(finding["file"])
        if (
            file is None
            or not _valid_span(finding["line_start"], finding["line_end"])
            or not _nonblank(finding["cwe"])
            or not CWE_PATTERN.fullmatch(finding["cwe"])
            or not _nonblank(finding["root_cause"])
            or not _nonblank(finding["fix"])
        ):
            return None
        finding["file"] = file
    return findings


def modal_gate1_check(
    completion: str,
    valid_lines: dict[str, set[int]],
    bugs: list[dict],
    *,
    url: str | None = None,
    allow_harmony: bool = False,
    timeout: float = 10.0,
) -> dict | None:
    """Call optional Modal serverless Gate 1 worker using strictly minimal-exposure spans."""
    global _MODAL_FALLBACK_WARNED
    endpoint = (url if url is not None else os.environ.get("MODAL_GATE1_URL", "")).strip()
    if not endpoint:
        return None
    # SPEC §4.2 minimal-exposure invariant: strip cwe / root_cause / keywords before sending.
    payload = {
        "completion": completion,
        "valid_lines": {path: sorted(lines) for path, lines in valid_lines.items()},
        "bug_spans": [
            {"file": b["file"], "line_start": b["line_start"], "line_end": b["line_end"]}
            for b in bugs
        ],
        "allow_harmony": allow_harmony,
    }
    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return strict_json_loads(resp.read().decode("utf-8"))
    except Exception as exc:
        if not _MODAL_FALLBACK_WARNED:
            _MODAL_FALLBACK_WARNED = True
            print(f"Modal Gate 1 unavailable ({exc}); falling back to local Gate 1.", flush=True)
        return None


def _grounding_metadata(ground_truth: dict) -> tuple[dict[str, set[int]], list[dict]]:
    valid_lines = ground_truth.get("valid_lines")
    expected_bugs = ground_truth.get("expected_bugs")
    if not isinstance(valid_lines, dict) or not isinstance(expected_bugs, list):
        raise ValueError("Ground truth requires valid_lines and an explicit expected_bugs list")

    lines_by_file = {}
    for raw_file, lines in valid_lines.items():
        file = canonicalize_relative_path(raw_file)
        if file is None or file in lines_by_file:
            raise ValueError("Invalid or ambiguous path in valid_lines")
        if not isinstance(lines, (list, tuple, set, frozenset)) or not all(
            _positive_line(line) for line in lines
        ):
            raise ValueError("valid_lines must contain collections of positive integers")
        lines_by_file[file] = set(lines)

    bugs = []
    for bug in expected_bugs:
        if not isinstance(bug, dict):
            raise ValueError("expected_bugs entries must be objects")
        file = canonicalize_relative_path(bug.get("file"))
        start = bug.get("line_start", bug.get("line"))
        end = bug.get("line_end", start)
        if not _valid_span(start, end) or file not in lines_by_file:
            raise ValueError("Expected bug requires a valid file and line span")
        if start not in lines_by_file[file] or end not in lines_by_file[file]:
            raise ValueError("Expected bug span endpoints must be in valid_lines")
        bugs.append({**bug, "file": file, "line_start": start, "line_end": end})
    return lines_by_file, bugs


@dataclass(frozen=True)
class ReviewReward:
    R_format: float
    R_ground: float = 0.0
    R_semantic: float = 0.0
    R_abstain: float = 0.0
    M_format: int = 1
    M_essential: int = 0
    rubrics: tuple[JudgeRubric, ...] = ()

    @property
    def mask(self) -> int:
        return self.M_format * self.M_essential

    @property
    def score(self) -> float:
        penalties = min(0.0, self.R_format, self.R_ground, self.R_semantic, self.R_abstain)
        positive = max(0.0, self.R_semantic, self.R_abstain)
        return penalties + self.mask * min(1.0, positive)

    def channels(self) -> tuple[float, float, float, float]:
        return self.R_format, self.R_ground, self.R_semantic, self.R_abstain


def evaluate_pr_review(
    completion: str, ground_truth: dict, diff: str, *, judge: Judge = openrouter_judge,
    pr_id: str | None = None, cache: Gate2Cache | None = None, gate2: bool = True,
    allow_harmony: bool = False, modal_url: str | None = None,
) -> ReviewReward:
    """Compute raw MO-GRPO rewards and the gated scalar for a single completion."""
    valid_lines, bugs = _grounding_metadata(ground_truth)
    remote = modal_gate1_check(
        completion, valid_lines, bugs, url=modal_url, allow_harmony=allow_harmony
    )
    if isinstance(remote, dict) and "format_valid" in remote:
        if not remote["format_valid"]:
            return ReviewReward(R_format=-1.25, M_format=0)
        findings = remote.get("findings")
        matched_pairs = remote.get("matched_bug_indices")
        if not isinstance(findings, list) or not isinstance(matched_pairs, list):
            remote = None
    else:
        remote = None

    if remote is not None:
        if not bugs:
            if not findings:
                return ReviewReward(R_format=1.0, R_abstain=0.6, M_essential=1)
            return ReviewReward(R_format=1.0, R_abstain=-0.4)
        if not findings:
            return ReviewReward(R_format=1.0, R_abstain=-1.0)
        matched = [
            (findings[f_idx], [bugs[b_idx] for b_idx in b_indices])
            for f_idx, b_indices in matched_pairs
            if b_indices
        ]
    else:
        findings = parse_findings(completion, allow_harmony=allow_harmony)
        if findings is None:
            return ReviewReward(R_format=-1.25, M_format=0)
        if not bugs:
            if not findings:
                return ReviewReward(R_format=1.0, R_abstain=0.6, M_essential=1)
            return ReviewReward(R_format=1.0, R_abstain=-0.4)
        if not findings:
            return ReviewReward(R_format=1.0, R_abstain=-1.0)

        # Only coordinates enter the deterministic matcher.
        matched = []
        for finding in findings:
            file = finding["file"]
            start, end = finding["line_start"], finding["line_end"]
            file_lines = valid_lines.get(file, ())
            if start not in file_lines or end not in file_lines:
                continue
            nearby = [
                bug for bug in bugs
                if bug["file"] == file and start <= bug["line_end"] + LINE_TOLERANCE
                and end >= bug["line_start"] - LINE_TOLERANCE
            ]
            if nearby:
                matched.append((finding, nearby))

    ground = len(matched) / len(findings) if matched else -0.5
    if not gate2:
        return ReviewReward(R_format=1.0, R_ground=ground, M_essential=int(ground == 1.0))

    # Validate every reference before any paid requests.
    judge_inputs = []
    for finding, nearby in matched:
        references = []
        for bug in nearby:
            if not _nonblank(bug.get("cwe")) or not _nonblank(bug.get("root_cause")):
                raise ValueError("Gate 2 requires audited cwe and root_cause for each nearby bug")
            references.append({
                key: bug[key] for key in ("file", "line_start", "line_end", "cwe", "root_cause")
            })
        judge_inputs.append((finding, {"classification": "BUGGY", "expected_bugs": references}))

    if judge_inputs and cache is not None and not _nonblank(pr_id):
        raise ValueError("Gate 2 cache requires a stable pr_id")
    rubrics = tuple(
        judge(diff, references, finding) if cache is None
        else cache.judge(pr_id, diff, references, finding, judge)
        for finding, references in judge_inputs
    )
    essential = int(ground == 1.0 and all(r.passes_essentials for r in rubrics))
    if any(r.hallucinated_mechanism for r in rubrics):
        semantic = -0.75
    else:
        semantic = sum(
            (r.cwe_match + r.root_cause_accurate + r.fix_valid) / 3
            for r in rubrics if r.passes_essentials
        ) / len(findings)
    return ReviewReward(1.0, ground, semantic, M_essential=essential, rubrics=rubrics)


def evaluate_pr_review_batch(
    items: list[tuple[str, dict, str, str | None]],
    *,
    judge: Judge = openrouter_judge,
    cache: Gate2Cache | None = None,
    gate2: bool = True,
    allow_harmony: bool = False,
    modal_url: str | None = None,
    max_workers: int = 4,
) -> list[ReviewReward]:
    """Evaluate a rollout batch, parallelizing Gate 2 API calls while preserving order."""
    if not items:
        return []
    if not gate2 or max_workers <= 1 or len(items) == 1:
        return [
            evaluate_pr_review(
                comp, gt, diff, judge=judge, pr_id=pr_id, cache=cache,
                gate2=gate2, allow_harmony=allow_harmony, modal_url=modal_url,
            )
            for comp, gt, diff, pr_id in items
        ]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        futures = [
            pool.submit(
                evaluate_pr_review,
                comp, gt, diff, judge=judge, pr_id=pr_id, cache=cache,
                gate2=True, allow_harmony=allow_harmony, modal_url=modal_url,
            )
            for comp, gt, diff, pr_id in items
        ]
        return [future.result() for future in futures]


def group_advantages(rewards: list[ReviewReward], *, average: bool = True) -> list[float]:
    """Z-score each reward channel within one prompt group, then apply the RLR3 mask."""
    if not rewards:
        return []
    channels = list(zip(*(reward.channels() for reward in rewards)))
    means = [fmean(channel) for channel in channels]
    deviations = [pstdev(channel) for channel in channels]
    active_channels = max(1, sum(1 for deviation in deviations if deviation > 0.0))
    advantages = []
    for reward in rewards:
        normalized = (
            (value - mean) / deviation if deviation else 0.0
            for value, mean, deviation in zip(reward.channels(), means, deviations)
        )
        # Failed completions retain negative advantages only, including in all-fail groups.
        advantage = sum(
            min(value, 0.0) + reward.mask * max(value, 0.0)
            for value in normalized
        )
        if average:
            advantage /= active_channels
        advantages.append(max(-1.0, min(advantage, 1.0)))
    return advantages


def ping_judge_chain(
    role: str,
    *,
    student_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    train_judge_model: str = DEFAULT_GEMINI_JUDGE_MODEL,
) -> tuple[str, str]:
    """Run a 1-call live CPU healthcheck for the first working judge in a role's chain."""
    chain = resolve_judge_chain(
        role,
        student_model=student_model,
        train_judge_model=train_judge_model,
        discover_live=True,
    )
    print(
        f"[ping:{role}] Candidate chain ({len(chain)}): {[(p, m) for p, _, _, m in chain]}",
        flush=True,
    )
    sample_diff = "@@ -1,1 +1,2 @@\n+digest = hashlib.md5(password.encode()).hexdigest()\n"
    sample_ref = {
        "classification": "BUGGY",
        "expected_bugs": [
            {
                "file": "auth.py",
                "line_start": 1,
                "line_end": 1,
                "cwe": "CWE-328",
                "root_cause": "Uses unsalted MD5 for password hashing.",
            }
        ],
    }
    sample_finding = {
        "file": "auth.py",
        "line_start": 1,
        "line_end": 1,
        "cwe": "CWE-328",
        "root_cause": "Uses unsalted MD5 for password hashing.",
        "fix": "Use Argon2id or bcrypt with a random per-user salt.",
    }
    failures: list[str] = []
    for config in chain:
        provider, _, _, model = config
        try:
            rubric = _request_judge(config, sample_diff, sample_ref, sample_finding)
            print(
                f"[ping:{role}] OK via {provider}:{model} "
                f"(essential_pass={rubric.essential_pass}, cwe_match={rubric.cwe_match})",
                flush=True,
            )
            return provider, model
        except (RuntimeError, ValueError) as exc:
            failures.append(f"{provider}:{model} -> {exc}")
            print(f"[ping:{role}] FAIL {provider}:{model}: {exc}", flush=True)
    raise RuntimeError(
        f"No live Gate 2 judge reachable for role={role!r}:\n  - " + "\n  - ".join(failures)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verifier v3.0 utilities")
    parser.add_argument("--ping", action="store_true", help="Live-ping configured train and eval judges")
    parser.add_argument("--student-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    args = parser.parse_args()
    if args.ping:
        train_provider, train_model = ping_judge_chain("train", student_model=args.student_model)
        ping_judge_chain("eval", student_model=args.student_model, train_judge_model=train_model)
