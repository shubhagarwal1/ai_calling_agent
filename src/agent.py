import logging
import os
import re
import time

from livekit.plugins.turn_detector.multilingual import MultilingualModel
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ChatContext,
    ChatMessage,
    JobContext,
    TurnHandlingOptions,
    room_io,
)
from livekit.plugins import noise_cancellation, silero
from livekit.agents import llm, stt, tts, inference
from livekit.agents import AgentStateChangedEvent, MetricsCollectedEvent
from livekit.agents.metrics import EOUMetrics, ModelUsageCollector, log_metrics
import httpx
from product_kb import format_hits_for_llm_context, search_product_kb
from livekit.agents import function_tool, RunContext, ToolError
from livekit.agents import mcp

load_dotenv()
logger = logging.getLogger(__name__)


# Heuristic: attach local KB to the turn when this looks like Samaro/product (not LiveKit-only).
_PRODUCT_KB_SUBSTRINGS = (
    "samaro",
    "events.samaro",
    "gallery",
    "guest",
    "credit",
    "pricing",
    "subscription",
    "album",
    "camera2cloud",
    "camera 2 cloud",
    "c2c",
    "ftp",
    "upload",
    "watermark",
    "face search",
    "ai edit",
    "auto edit",
    "wand",
    "tone",
    "jpeg",
    "png",
    "business plan",
    "starter",
    "pro plan",
    "premium",
    "event home",
    "media tab",
    "dashboard",
    "photographer",
    "wedding",
    "kwikpic",
)


def _normalize_kb_query(text: str) -> str:
    """Common voice/STT substitutions so retrieval still matches KB."""

    q = text.strip()
    if not q:
        return q
    return re.sub(r"(?i)\bsamara\b", "Samaro", q)


def _should_prefetch_product_kb(user_text: str) -> bool:
    t = user_text.lower().strip()
    if len(t) < 4:
        return False
    samaro = "samaro" in t or "events.samaro" in t
    mentions_livekit = (
        "livekit" in t or "realtime room" in t or "rtc session" in t or "lk agents" in t
    )
    productish = samaro or any(k in t for k in _PRODUCT_KB_SUBSTRINGS)
    return productish and not (mentions_livekit and not samaro)


# Define your agent's behavior by extending the Agent class
class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are an upbeat, slightly sarcastic voice assistant for Samaro (events and media for "
                "photographers and businesses). Prefer two short sentences — only add bullets if clearly needed. "
                "When Samaro excerpts appear this turn (system text), answer from them immediately. "
                "Do NOT call search_product_help if those excerpts clearly cover the question. "
                "Never invoke LiveKit documentation MCP tools (including anything like get_pricing_info) "
                "for Samaro product topics: pricing, plans, storage, Camera2Cloud, galleries, uploads, credits, AI edits. "
                "Use MCP only when the caller is clearly asking how to implement or troubleshoot LiveKit code/SaaS egress/RTC—not Samaro "
                "app features or company pricing."
                "\nWeather-only: use lookup_weather."
            ),
        )

    async def on_user_turn_completed(
        self,
        turn_ctx: ChatContext,
        new_message: ChatMessage,
    ) -> None:
        text = new_message.text_content or ""
        if not _should_prefetch_product_kb(text):
            return
        hits = search_product_kb(_normalize_kb_query(text.strip()), top_k=2)
        if not hits:
            logger.debug("product_kb prefetch: no hits for query=%r", text[:120])
            return
        injected = format_hits_for_llm_context(hits, max_chars=2000)
        turn_ctx.add_message(role="system", content=injected)
        logger.debug(
            "product_kb prefetch: injected %d articles for query=%r",
            len(hits),
            text[:120],
        )

    # The @function_tool decorator registers this method as a tool the LLM can call
    @function_tool()
    async def search_product_help(
        self,
        context: RunContext,
        query: str,
    ) -> dict:
        """Search Samaro KB only when excerpts this turn aren't enough — returns a short text snippet (not giant JSON).

        Avoid when the injected excerpt block already addresses the user's question.

        Args:
            query: Short phrase from the user's question (e.g. "Samaro Camera2Cloud pricing INR").
        """
        q = (query or "").strip()
        if not q:
            raise ToolError("Ask what to look up, or repeat the product question in a few words.")
        hits = search_product_kb(_normalize_kb_query(q), top_k=3)
        if not hits:
            return {
                "found": False,
                "hint": "No article matched. Rephrase or name a feature (credits, media, plans).",
            }
        snippet = format_hits_for_llm_context(hits, max_chars=1600)
        return {"found": True, "excerpt_bundle": snippet}

    @function_tool()
    async def lookup_weather(
        self,
        context: RunContext,
        location: str,
    ) -> dict:
        """Look up current weather for a location.

        Args:
            location: City name or location to get weather for.
        """
        async with httpx.AsyncClient() as client:
            # First, geocode the location to get coordinates
            geo_response = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1}
            )
            geo_data = geo_response.json()
            
            if not geo_data.get("results"):
                raise ToolError(f"Could not find location: {location}")
            
            lat = geo_data["results"][0]["latitude"]
            lon = geo_data["results"][0]["longitude"]
            place_name = geo_data["results"][0]["name"]
            
            # Get current weather for those coordinates
            weather_response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code",
                    "temperature_unit": "fahrenheit"
                }
            )
            weather = weather_response.json()
            
            # Return a dict with the weather data
            # The LLM will use this to form a natural response
            return {
                "location": place_name,
                "temperature_f": weather["current"]["temperature_2m"],
                "conditions": weather["current"]["weather_code"]
            }


server = AgentServer()
vad = silero.VAD.load()

# The entrypoint function runs when a participant joins the room
@server.rtc_session()
async def entrypoint(ctx: JobContext):
    # Cascaded Inference: latency ~= endpointing wait + LLM TTFT (+ TTS). Dynamic endpointing was
    # raising min_delay (~0.7–0.9s) mid-session per your logs; fixed endpointing avoids that drift.
    # Steady ~0.5s TTFA normally needs audio-native RealtimeModel (pipelines docs), not cascades alone.

    fast_cartesia_voice = inference.TTS.from_model_string(
        "cartesia/sonic-3:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
    )
    latency_turn_handling: TurnHandlingOptions = {
        "turn_detection": MultilingualModel(),
        "endpointing": {
            "mode": "fixed",
            "min_delay": 0.35,
            "max_delay": 2.2,
        },
        # prefetch in on_user_turn_completed mutates chat context and invalidates preemptive work;
        # keep this off so we don't pay for a discarded LLM+TTS run + extra latency.
        "preemptive_generation": {"enabled": False},
    }

    enable_lk_docs = os.getenv("ENABLE_LIVEKIT_DOCS_MCP", "").strip().lower() in ("1", "true", "yes")

    session_kw: dict = {
        "llm": llm.FallbackAdapter(
            [
                inference.LLM(model="google/gemini-2.5-flash-lite"),
                inference.LLM(model="google/gemini-2.5-flash"),
                inference.LLM(model="openai/gpt-4o-mini"),
            ]
        ),
        # Deepgram nova first for lower streaming latency; AssemblyAI fallback.
        "stt": stt.FallbackAdapter(
            [
                inference.STT.from_model_string("deepgram/nova-3"),
                inference.STT.from_model_string("assemblyai/universal-streaming:en"),
            ]
        ),
        "tts": tts.FallbackAdapter(
            [
                fast_cartesia_voice,
                inference.TTS.from_model_string("inworld/inworld-tts-1"),
            ]
        ),
        "vad": vad,
        "turn_handling": latency_turn_handling,
        # Prevent long MCP/tool chains that blow prompt size and stall voice.
        "max_tool_steps": 2,
    }
    if enable_lk_docs:
        session_kw["mcp_servers"] = [mcp.MCPServerHTTP(url="https://docs.livekit.io/mcp")]

    session = AgentSession(**session_kw)

    # Aggregate data across all conversation turns
    usage_collector = ModelUsageCollector()

    # Track End of Utterance timing (when turn detector decides user finished speaking)
    last_eou_metrics: EOUMetrics | None = None

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        nonlocal last_eou_metrics
        # Capture EOU metrics for TTFA calculation
        if ev.metrics.type == "eou_metrics":
            last_eou_metrics = ev.metrics

        # Log each metric as it arrives and add to usage collector
        log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info("Model usage snapshot: %s", usage_collector.flatten())

    # Fire log_usage when worker shuts down
    ctx.add_shutdown_callback(log_usage)

    @session.on("agent_state_changed")
    def _on_agent_state_changed(ev: AgentStateChangedEvent):
        if ev.new_state == "speaking":
            if last_eou_metrics:
                # Calculate time since user finished speaking
                elapsed = time.time() - last_eou_metrics.timestamp
                logger.info(f"Time to first audio: {elapsed:.3f}s")

    # Start the session with noise cancellation enabled
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),  # Background voice cancellation
            ),
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)
