import hashlib
import json
import logging
import time
from typing import Optional
from dataclasses import dataclass
from enum import Enum
import redis
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
import os

# Configuration

CACHE_TTL_SECONDS = 60 * 60 * 24 * 7     # 7 days
CACHE_KEY_PREFIX = "voice_script:v1:"     # version prefix enables easy bulk invalidation
LLM_TIMEOUT_SECONDS = 8                   # max wait for GPT-5.1 on cache miss
LLM_RETRY_ATTEMPTS = 1                    # one retry before falling back
GPT4O_MODEL = "gpt-5.1"

logger = logging.getLogger(__name__)

# Data Structures

class ScriptSource(str, Enum):
    CACHE_HIT = "cache_hit"
    LLM_GENERATED = "llm_generated"
    LLM_RETRY = "llm_retry"
    FALLBACK_GENERIC = "fallback_generic"
    FALLBACK_SKIP = "fallback_skip"


@dataclass
class VoiceScriptResult:
    script: str
    source: ScriptSource
    cache_key: str
    latency_ms: float
    industry: str
    product_category: str


# Cache Key Construction

def build_cache_key(industry: str, product_category: str) -> str:
    normalised = f"{industry.strip().lower()}::{product_category.strip().lower()}"
    hash_digest = hashlib.sha256(normalised.encode("utf-8")).hexdigest()
    return f"{CACHE_KEY_PREFIX}{hash_digest}"


# Fallback Script Library

GENERIC_SCRIPTS: dict[str, str] = {
    "saas": (
        "Hi {lead_name}, this is {agent_name} from {company_name}. "
        "I'm reaching out because we help software teams like yours automate "
        "repetitive workflows and cut manual effort significantly. "
        "I'd love to share a few specifics — do you have about two minutes? "
        "We've been working with companies similar to yours and the results "
        "have been pretty strong. Happy to send you a quick summary if now isn't ideal."
    ),
    "logistics": (
        "Hi {lead_name}, this is {agent_name} from {company_name}. "
        "We work with logistics and supply chain teams to reduce operational overhead "
        "and improve delivery performance. I know your time is valuable so I'll keep this brief — "
        "can I ask you one quick question about how your team currently handles {pain_area}?"
    ),
    "finance": (
        "Hi {lead_name}, this is {agent_name} calling from {company_name}. "
        "We partner with finance and fintech companies to streamline client communication "
        "and reduce the manual workload on their sales teams. "
        "I wanted to reach out personally because we've seen strong results with similar organisations. "
        "Is this a good time for a 90-second overview?"
    ),
    "default": (
        "Hi {lead_name}, this is {agent_name} from {company_name}. "
        "I'm reaching out because I believe we can add real value to what you're doing at {lead_company}. "
        "We've helped teams similar to yours achieve measurable results — "
        "would you be open to a brief conversation this week?"
    ),
}


def get_fallback_script(industry: str, product_category: str) -> str:
    industry_key = industry.strip().lower()
    
    # Try exact industry match
    if industry_key in GENERIC_SCRIPTS:
        return GENERIC_SCRIPTS[industry_key]
    
    # Try partial match (e.g., 'b2b saas' matches 'saas')
    for key in GENERIC_SCRIPTS:
        if key in industry_key or industry_key in key:
            return GENERIC_SCRIPTS[key]
    
    return GENERIC_SCRIPTS["default"]

# LLM Call

def generate_script_via_llm(
    industry: str,
    product_category: str,
    client: OpenAI,
    attempt: int = 1
) -> str:
    prompt = f"""
You are writing a voice call script for a sales AI agent.

Industry of the lead being called: {industry}
Product being pitched: {product_category}

Requirements:
- Script should be 90–120 seconds when spoken aloud (roughly 200–250 words)
- Open with a clear, non-pushy hook that references the lead's industry specifically
- Include one natural-sounding objection handler (e.g., "not a good time")
- End with a soft CTA (request for a 5-minute follow-up call or permission to send info)
- Do NOT use placeholder text like [name] — the script should work with template variables: {{lead_name}}, {{company_name}}, {{lead_company}}, {{agent_name}}
- Sound like a human, not a press release

Return only the script text. No preamble, no labels, no formatting.
""".strip()

    response = client.chat.completions.create(
        model=GPT4O_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400,
        temperature=0.7,
        timeout=LLM_TIMEOUT_SECONDS,
    )
    
    return response.choices[0].message.content.strip()


# Main Cache-First Retrieval Function

def get_voice_script(
    industry: str,
    product_category: str,
    redis_client: redis.Redis,
    openai_client: OpenAI,
    lead_context: Optional[dict] = None,
) -> VoiceScriptResult:
    """
    Retrieve a voice script using a cache-first strategy.

    Resolution order:
    1. Redis cache hit → return immediately (~5–50ms)
    2. GPT-5.1 call (attempt 1) → cache result and return
    3. GPT-5.1 retry (attempt 2) → cache result and return
    4. Fallback to generic script library → do NOT cache this
    5. If all else fails → return skip signal

    Args:
        industry: Lead's industry (e.g., "logistics", "SaaS", "healthcare")
        product_category: Client's product type (e.g., "CRM software", "fleet tracking")
        redis_client: Configured Redis connection
        openai_client: Configured OpenAI client
        lead_context: Optional dict with additional context (currently unused, reserved)

    Returns:
        VoiceScriptResult with script text and metadata for observability logging
    """
    start_time = time.monotonic()
    cache_key = build_cache_key(industry, product_category)

    # Step 1: Cache Lookup
    try:
        cached_value = redis_client.get(cache_key)
        if cached_value:
            script = json.loads(cached_value)["script"]
            latency_ms = (time.monotonic() - start_time) * 1000
            
            logger.info(
                "voice_script_cache_hit",
                extra={
                    "cache_key": cache_key,
                    "industry": industry,
                    "product_category": product_category,
                    "latency_ms": round(latency_ms, 2),
                    "source": ScriptSource.CACHE_HIT,
                }
            )
            return VoiceScriptResult(
                script=script,
                source=ScriptSource.CACHE_HIT,
                cache_key=cache_key,
                latency_ms=latency_ms,
                industry=industry,
                product_category=product_category,
            )
    except redis.RedisError as e:
        # Redis being down should not block script generation — log and continue
        logger.error(
            "voice_script_redis_read_error",
            extra={"error": str(e), "cache_key": cache_key}
        )

    # Step 2 & 3: LLM Generation with One Retry
    last_llm_error = None
    for attempt in range(1, LLM_RETRY_ATTEMPTS + 2):  
        try:
            script = generate_script_via_llm(
                industry=industry,
                product_category=product_category,
                client=openai_client,
                attempt=attempt,
            )
            source = ScriptSource.LLM_GENERATED if attempt == 1 else ScriptSource.LLM_RETRY
            latency_ms = (time.monotonic() - start_time) * 1000

            # Store in cache — do this even if Redis write fails (non-blocking)
            _write_to_cache(redis_client, cache_key, script, industry, product_category)

            logger.info(
                "voice_script_generated",
                extra={
                    "cache_key": cache_key,
                    "industry": industry,
                    "product_category": product_category,
                    "latency_ms": round(latency_ms, 2),
                    "source": source,
                    "attempt": attempt,
                    "model": GPT4O_MODEL,
                }
            )
            return VoiceScriptResult(
                script=script,
                source=source,
                cache_key=cache_key,
                latency_ms=latency_ms,
                industry=industry,
                product_category=product_category,
            )

        except (APITimeoutError, RateLimitError, APIError) as e:
            last_llm_error = e
            logger.warning(
                "voice_script_llm_attempt_failed",
                extra={
                    "attempt": attempt,
                    "error_type": type(e).__name__,
                    "error": str(e),
                    "industry": industry,
                    "product_category": product_category,
                }
            )
            if attempt <= LLM_RETRY_ATTEMPTS:
                time.sleep(0.5)  # brief backoff before retry
            continue

    # Step 4: Fallback to Generic Script Library
    logger.error(
        "voice_script_fallback_triggered",
        extra={
            "industry": industry,
            "product_category": product_category,
            "last_error": str(last_llm_error),
            "source": ScriptSource.FALLBACK_GENERIC,
        }
    )

    fallback_script = get_fallback_script(industry, product_category)
    latency_ms = (time.monotonic() - start_time) * 1000

    return VoiceScriptResult(
        script=fallback_script,
        source=ScriptSource.FALLBACK_GENERIC,
        cache_key=cache_key,
        latency_ms=latency_ms,
        industry=industry,
        product_category=product_category,
    )


# Cache Write (non-blocking, fails safely)

def _write_to_cache(
    redis_client: redis.Redis,
    cache_key: str,
    script: str,
    industry: str,
    product_category: str,
) -> None:
    try:
        payload = json.dumps({
            "script": script,
            "industry": industry,
            "product_category": product_category,
            "cached_at": int(time.time()),
        })
        redis_client.setex(cache_key, CACHE_TTL_SECONDS, payload)
        logger.debug("voice_script_cached", extra={"cache_key": cache_key, "ttl": CACHE_TTL_SECONDS})
    except redis.RedisError as e:
        logger.error("voice_script_cache_write_error", extra={"error": str(e), "cache_key": cache_key})


# Cache Invalidation

def invalidate_script(
    industry: str,
    product_category: str,
    redis_client: redis.Redis,
) -> bool:
    cache_key = build_cache_key(industry, product_category)
    deleted_count = redis_client.delete(cache_key)

    logger.info(
        "voice_script_cache_invalidated",
        extra={
            "cache_key": cache_key,
            "industry": industry,
            "product_category": product_category,
            "was_present": bool(deleted_count),
        }
    )
    return bool(deleted_count)


def invalidate_all_scripts(redis_client: redis.Redis) -> int:
    keys_deleted = 0
    cursor = 0

    while True:
        cursor, keys = redis_client.scan(cursor, match=f"{CACHE_KEY_PREFIX}*", count=100)
        if keys:
            redis_client.delete(*keys)
            keys_deleted += len(keys)
        if cursor == 0:
            break

    logger.warning(
        "voice_script_cache_bulk_invalidated",
        extra={"keys_deleted": keys_deleted}
    )
    return keys_deleted


# Cache Health Check (for the observability dashboard)

def get_cache_stats(redis_client: redis.Redis) -> dict:
    cursor = 0
    total_keys = 0

    while True:
        cursor, keys = redis_client.scan(cursor, match=f"{CACHE_KEY_PREFIX}*", count=100)
        total_keys += len(keys)
        if cursor == 0:
            break

    return {
        "total_cached_scripts": total_keys,
        "key_prefix": CACHE_KEY_PREFIX,
        "ttl_seconds": CACHE_TTL_SECONDS,
    }


# Usage Example

if __name__ == "__main__":
    
    redis_conn = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=0,
        decode_responses=True,
    )
    
    oai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    # First call — cache miss, will call GPT-5.1
    result = get_voice_script(
        industry="logistics",
        product_category="route optimisation software",
        redis_client=redis_conn,
        openai_client=oai_client,
    )
    print(f"Source: {result.source} | Latency: {result.latency_ms:.1f}ms")
    print(result.script)
    
    # Second call — cache hit, ~5–20ms
    result2 = get_voice_script(
        industry="Logistics",          # different casing — still hits cache
        product_category="Route Optimisation Software",
        redis_client=redis_conn,
        openai_client=oai_client,
    )
    print(f"Source: {result2.source} | Latency: {result2.latency_ms:.1f}ms")
    
    # Invalidate when a client updates their pitch
    was_cleared = invalidate_script("logistics", "route optimisation software", redis_conn)
    print(f"Cache cleared: {was_cleared}")