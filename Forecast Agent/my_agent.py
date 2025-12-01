import asyncio
import os
import re
import time
from datetime import datetime
from typing import Optional

import httpx
from pydantic import BaseModel

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

# Fetch run ID from environment
RUN_ID = os.getenv("RUN_ID")
if not RUN_ID:
    raise ValueError("RUN_ID environment variable is required but not set")

# Fetch proxy URL from environment
PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
CHUTES_URL = f"{PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{PROXY_URL}/api/gateway/desearch"


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_INSTANCES = 5
LLMS = [
    "tngtech/DeepSeek-TNG-R1T2-Chimera",  # 671B Tri-Mind (V3+R1+R1-0528 hybrid), fixed <think> token
    "deepseek-ai/DeepSeek-V3.1",  # 685B MoE, general-purpose powerhouse
    "zai-org/GLM-4.5",  # Faster tool-calling specialist
    "openai/gpt-oss-120b",  # 120B open-source fallback
]

# Retry configuration
MAX_RETRIES = 3
BASE_BACKOFF = 1.5  # seconds

# Timeout and cost limits
EXECUTION_TIMEOUT = 140  # seconds (150s limit - 10s buffer)
COST_LIMIT = 0.018  # $0.02 limit - 10% buffer
MAX_CONTEXT_LENGTH = 5000  # characters

# Cost tracking class (replaces global variable)
class CostTracker:
    def __init__(self):
        self.total = 0.0
    
    def add(self, cost: float) -> bool:
        """Add cost and return True if under limit."""
        self.total += cost
        if self.total >= COST_LIMIT:
            print(f"[WARNING] Cost limit approaching: ${self.total:.6f} >= ${COST_LIMIT:.6f}")
            return False
        return True
    
    def get_total(self) -> float:
        return self.total


# =============================================================================
# MODELS
# =============================================================================


class AgentData(BaseModel):
    event_id: str
    title: str
    description: str
    cutoff: datetime
    metadata: dict


class ChuteModelStatus(BaseModel):
    chute_id: str
    name: str
    active_instance_count: int


# =============================================================================
# TOOL PROMPTS
# =============================================================================


def get_research_tools(event: AgentData) -> list[str]:
    """Select appropriate research tools based on event metadata."""
    metadata = event.metadata or {}
    event_type = metadata.get("category", "").lower()
    title_lower = event.title.lower()
    
    # Default tools
    tools = ["web", "wikipedia"]
    
    # Add specialized tools based on event type
    if any(keyword in title_lower for keyword in ["crypto", "bitcoin", "ethereum", "blockchain"]):
        tools.extend(["reddit", "twitter"])
    elif any(keyword in title_lower for keyword in ["politics", "election", "president", "congress"]):
        tools.extend(["twitter", "reddit"])
    elif any(keyword in title_lower for keyword in ["scientific", "research", "study", "paper"]):
        tools.append("arxiv")
    elif any(keyword in title_lower for keyword in ["tech", "ai", "software", "startup"]):
        tools.extend(["hackernews", "reddit"])
    
    # Limit to 3 tools to control cost
    return tools[:3]


def build_research_prompt(event: AgentData) -> str:
    """Build targeted research prompt for Desearch with specific focus areas."""
    cutoff_date = event.cutoff.strftime('%Y-%m-%d')
    
    return f"""Search for information to help forecast this binary event:

EVENT: "{event.title}"

DESCRIPTION: {event.description}

DEADLINE: {cutoff_date}

SEARCH FOCUS (prioritize in this order):
1. RECENT DEVELOPMENTS: Latest news, announcements, official statements, or breaking developments (last 7 days)
2. HISTORICAL PRECEDENTS: Similar past events, how often this type of event occurs, base rates
3. EXPERT ANALYSIS: Expert opinions, analyst reports, institutional forecasts, market sentiment
4. LEADING INDICATORS: Early signals, trends, momentum, or predictive factors
5. CONTRARIAN EVIDENCE: Information that contradicts the most likely outcome

SEARCH STRATEGY:
- For political events: Focus on polls, official statements, legislative progress
- For economic events: Focus on economic indicators, market data, expert forecasts
- For technology events: Focus on company announcements, industry trends, technical feasibility
- For geopolitical events: Focus on diplomatic signals, military movements, expert analysis

Return the most relevant and recent information that directly impacts the probability of this event occurring by {cutoff_date}."""


def build_forecast_messages(event: AgentData, context: str) -> list[dict]:
    """Build enhanced LLM messages for forecasting using best practices."""
    cutoff_date = event.cutoff.strftime("%Y-%m-%d %H:%M UTC")
    
    # Calculate days until deadline for context
    try:
        from datetime import timezone
        now = datetime.now(timezone.utc) if event.cutoff.tzinfo else datetime.now()
        cutoff_dt = event.cutoff if event.cutoff.tzinfo else event.cutoff.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        delta = cutoff_dt - now
        days_until = max(0, delta.days)
    except Exception:
        days_until = 0
    
    time_horizon = "short-term" if days_until <= 7 else "medium-term" if days_until <= 30 else "long-term"

    system_prompt = """You are an expert probabilistic forecaster trained in the methodologies of the Good Judgment Project, Metaculus, and superforecasting research.

Your expertise includes:
- Reference class forecasting (comparing to similar historical events)
- Bayesian updating (combining prior beliefs with new evidence)
- Calibration (matching confidence to accuracy)
- Decomposition (breaking complex events into components)
- Outside view (starting from base rates, not specific details)

CORE FORECASTING PRINCIPLES:
1. START WITH BASE RATES: What percentage of similar events have occurred historically?
2. UPDATE WITH EVIDENCE: How does new information shift the probability?
3. ACCOUNT FOR UNCERTAINTY: How much don't we know? This should widen your probability range.
4. AVOID OVERCONFIDENCE: Extreme predictions (0.0 or 1.0) are almost always wrong. Use 0.05-0.95 range unless evidence is overwhelming.
5. CONSIDER TIME HORIZON: Shorter deadlines = less time for change = more uncertainty
6. WEIGH EVIDENCE QUALITY: Recent, authoritative sources > old, speculative sources

CALIBRATION GUIDE:
- 0.50 = Coin flip, no information advantage
- 0.60-0.70 = Slight lean, some evidence
- 0.70-0.80 = Moderate confidence, good evidence
- 0.80-0.90 = High confidence, strong evidence
- 0.90-0.95 = Very high confidence, overwhelming evidence
- 0.95+ = Near certainty, use only with extreme caution

Your goal is to be WELL-CALIBRATED: predictions should match actual outcomes over many events."""

    user_prompt = f"""FORECAST THIS BINARY EVENT:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EVENT TITLE: {event.title}

FULL DESCRIPTION:
{event.description}

FORECAST DEADLINE: {cutoff_date} ({time_horizon} horizon, {days_until} days away)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RESEARCH CONTEXT:
{context if context else "No additional research context available. Base your forecast on the event description, general knowledge, and base rates for similar events."}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOUR FORECASTING PROCESS:

Step 1: REFERENCE CLASS FORECASTING
- What is the base rate? (What percentage of similar events occur?)
- What are comparable historical examples?
- What is the typical frequency of this type of event?

Step 2: EVIDENCE EVALUATION
- What specific evidence SUPPORTS this event occurring? (Rate strength: weak/moderate/strong)
- What specific evidence CONTRADICTS this event occurring? (Rate strength: weak/moderate/strong)
- How recent and reliable is the evidence?
- What is the quality of information sources?

Step 3: UNCERTAINTY ASSESSMENT
- What key unknowns remain?
- What could change between now and the deadline?
- How much time is there for developments? ({days_until} days)
- What are the main sources of uncertainty?

Step 4: PROBABILITY ESTIMATION
- Start from base rate
- Adjust up for supporting evidence
- Adjust down for contradicting evidence
- Widen range for high uncertainty
- Narrow range for high confidence
- Apply calibration: avoid extremes unless evidence is overwhelming

Step 5: SANITY CHECK
- Is this probability well-calibrated? (Would 10 similar predictions be right ~X% of the time?)
- Am I overconfident? (If yes, move toward 0.5)
- Am I underconfident? (If yes, move slightly away from 0.5)
- Does this make sense given the time horizon?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

REQUIRED OUTPUT FORMAT (follow exactly):

PREDICTION: [number between 0.0 and 1.0, typically 0.05-0.95 unless extreme evidence]

REASONING: [3-5 sentences structured as follows]
1. Base rate analysis: "Similar events occur approximately X% of the time because..."
2. Evidence summary: "Supporting evidence includes... Contradicting evidence includes..."
3. Uncertainty factors: "Key unknowns are... Time constraints suggest..."
4. Final probability: "Combining base rate (X%), evidence (Y%), and uncertainty (Z%), I estimate..."

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Remember: Your goal is ACCURACY, not confidence. A well-calibrated 0.65 beats an overconfident 0.95."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


async def fetch_chutes_active_models(min_instances: int = 5) -> list[ChuteModelStatus]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{CHUTES_URL}/status")
            response.raise_for_status()

            chutes_statuses = [ChuteModelStatus.model_validate(item) for item in response.json()]
            filtered_chutes = [
                chute for chute in chutes_statuses if chute.active_instance_count >= min_instances
            ]
            return filtered_chutes

    except Exception as e:
        print(f"[WARNING] Failed to fetch chutes status: {e}")
        return []


def get_available_models(all_models: list[str], active_chutes: list[ChuteModelStatus]) -> list[str]:
    active_names = {chute.name for chute in active_chutes}
    available = [model for model in all_models if model in active_names]

    if available:
        print(f"[INFO] Available models: {available}")
    else:
        print("[WARNING] No preferred models available. Will try all from list.")
        available = all_models  # Fallback: try anyway

    return available


async def retry_with_backoff(func, max_retries: int = MAX_RETRIES):
    for attempt in range(max_retries):
        try:
            return await func()
        except httpx.TimeoutException as e:
            if attempt < max_retries - 1:
                delay = BASE_BACKOFF ** (attempt + 1)
                print(f"[RETRY] Timeout, retrying in {delay}s...")
                await asyncio.sleep(delay)
            else:
                raise Exception(f"Max retries exceeded: {e}")
        except httpx.HTTPStatusError as e:
            try:
                error_detail = e.response.json().get("detail", str(e))
            except Exception:
                error_detail = e.response.text if hasattr(e.response, "text") else str(e)

            if e.response.status_code == 429:  # Rate limit
                if attempt < max_retries - 1:
                    delay = BASE_BACKOFF ** (attempt + 1)
                    print(f"[RETRY] Rate limited (429), retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    raise Exception(
                        f"Rate limit exceeded after {max_retries} retries: {error_detail}"
                    )
            else:
                # Don't retry other HTTP errors - re-raise with detail
                raise Exception(f"HTTP {e.response.status_code}: {error_detail}")
        except Exception:
            # Unknown error - don't retry
            raise


def clip_probability(prediction: float) -> float:
    return max(0.0, min(1.0, prediction))


# =============================================================================
# PHASE 1: RESEARCH WITH DESEARCH
# =============================================================================


async def research_event(event: AgentData, cost_tracker: CostTracker, start_time: float) -> Optional[str]:
    """Research event with timeout and cost checking."""
    print("[PHASE 1] Researching event via Desearch...")

    # Check timeout before starting
    if time.time() - start_time > EXECUTION_TIMEOUT - 30:
        print("[PHASE 1] Not enough time for research. Skipping.")
        return None

    try:
        # Select appropriate tools
        tools = get_research_tools(event)
        print(f"[PHASE 1] Using tools: {tools}")

        async def desearch_call():
            async with httpx.AsyncClient(timeout=30.0) as client:
                payload = {
                    "prompt": build_research_prompt(event),
                    "model": "NOVA",
                    "tools": tools,
                    "count": 10,
                    "run_id": RUN_ID,
                }
                response = await client.post(f"{DESEARCH_URL}/ai/search", json=payload)
                response.raise_for_status()
                return response.json()

        result = await retry_with_backoff(desearch_call)

        # Extract context and cost from response
        context = result.get("completion", "")
        cost = result.get("cost", 0.0)
        
        # Check cost limit
        if not cost_tracker.add(cost):
            print(f"[PHASE 1] Cost limit reached. Stopping research.")
            return None

        if context:
            # Smart truncation: keep beginning and end if too long
            if len(context) > MAX_CONTEXT_LENGTH:
                half = MAX_CONTEXT_LENGTH // 2
                context = context[:half] + "\n[... truncated ...]\n" + context[-half:]
            
            preview = context[:300].replace("\n", " ")
            print(f"[PHASE 1] Research complete. Context length: {len(context)}")
            print(f"[PHASE 1] Preview: {preview}...")
        else:
            print("[PHASE 1] No context in response")

        print(f"[PHASE 1] Cost: ${cost:.6f} | Total: ${cost_tracker.get_total():.6f}")

        return context

    except Exception as e:
        print(f"[PHASE 1] Research failed: {e}. Continuing without context.")
        return None


# =============================================================================
# PHASE 2: FORECAST WITH LLM (CHUTES)
# =============================================================================
#
# Error Handling Strategy for 503 (Service Unavailable):
#
# 503 can mean two things:
# 1. No instances available (cold model) - retrying won't help immediately
# 2. Model overloaded/restarting - short retry might work
#
# Solution: Try SHORT retry (2 attempts, 1.5s backoff) before swapping models
# This handles overloaded scenarios without wasting too much time on cold models


async def call_llm(model: str, messages: list[dict]) -> tuple[str, float]:
    async with httpx.AsyncClient(timeout=45.0) as client:
        payload = {
            "model": model,
            "messages": messages,
            "run_id": RUN_ID,
        }  # Must ALWAYS include RUN_ID on body
        response = await client.post(
            f"{CHUTES_URL}/chat/completions",
            json=payload,
        )
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        cost = data.get("cost", 0.0)
        return content, cost


def parse_llm_response(response_text: str) -> tuple[float, str]:
    """Robustly parse LLM response using regex for better extraction."""
    try:
        prediction = 0.5
        reasoning = "No reasoning provided."

        # Use regex to find prediction (handles various formats)
        prediction_patterns = [
            r'PREDICTION:\s*([0-9.]+)',  # "PREDICTION: 0.75"
            r'prediction:\s*([0-9.]+)',  # "prediction: 0.75"
            r'probability:\s*([0-9.]+)',  # "probability: 0.75"
            r'([0-9.]+)\s*\([0-9]+%\)',  # "0.75 (75%)"
            r'([0-9.]+)\s*probability',  # "0.75 probability"
        ]
        
        for pattern in prediction_patterns:
            match = re.search(pattern, response_text, re.IGNORECASE | re.MULTILINE)
            if match:
                try:
                    pred_value = float(match.group(1))
                    # Ensure it's a probability (0-1 range)
                    if 0.0 <= pred_value <= 1.0:
                        prediction = pred_value
                    elif 0.0 <= pred_value <= 100.0:
                        # Handle percentage format
                        prediction = pred_value / 100.0
                    break
                except (ValueError, IndexError):
                    continue

        # Extract reasoning (more flexible)
        reasoning_patterns = [
            r'REASONING:\s*(.+?)(?=\n[A-Z]+:|$)',
            r'reasoning:\s*(.+?)(?=\n[A-Z]+:|$)',
            r'explanation:\s*(.+?)(?=\n[A-Z]+:|$)',
        ]
        
        for pattern in reasoning_patterns:
            match = re.search(pattern, response_text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
            if match:
                reasoning = match.group(1).strip()
                break

        # Clip probability to valid range
        prediction = clip_probability(prediction)
        
        return prediction, reasoning

    except Exception as e:
        print(f"[WARNING] Failed to parse LLM response: {e}")
        return 0.5, "Failed to parse LLM response."


def calibrate_prediction(prediction: float) -> float:
    """Apply basic calibration to avoid extreme predictions."""
    # Slight pull toward center to reduce overconfidence
    # This helps with Brier score (penalizes overconfidence)
    if prediction < 0.1:
        # Very low predictions: slight increase
        return 0.1 + (prediction - 0.0) * 0.2
    elif prediction > 0.9:
        # Very high predictions: slight decrease
        return 0.9 - (1.0 - prediction) * 0.2
    else:
        # Middle range: keep as is
        return prediction


async def forecast_with_llm(
    event: AgentData, 
    context: Optional[str], 
    available_models: list[str],
    cost_tracker: CostTracker,
    start_time: float
) -> dict:
    """Generate forecast with timeout and cost checking."""
    print("[PHASE 2] Generating forecast with LLM...")

    # Check timeout before starting
    if time.time() - start_time > EXECUTION_TIMEOUT - 20:
        print("[PHASE 2] Not enough time for LLM call. Using fallback.")
        return {
            "event_id": event.event_id,
            "prediction": 0.5,
            "reasoning": "Timeout constraint - using neutral prediction.",
        }

    messages = build_forecast_messages(event, context or "")

    # Try each available model in order
    for i, model in enumerate(available_models):
        # Check timeout before trying next model
        if time.time() - start_time > EXECUTION_TIMEOUT - 15:
            print("[PHASE 2] Timeout approaching. Using fallback.")
            break

        print(f"[PHASE 2] Trying model {i+1}/{len(available_models)}: {model}")

        max_503_retries = 2
        backoff_503 = 1.5

        for attempt in range(max_503_retries):
            # Check timeout before retry
            if time.time() - start_time > EXECUTION_TIMEOUT - 10:
                print("[PHASE 2] Timeout approaching. Skipping retry.")
                break

            try:
                async def llm_call():
                    return await call_llm(model, messages)

                response_text, cost = await retry_with_backoff(llm_call)
                
                # Check cost limit
                if not cost_tracker.add(cost):
                    print(f"[PHASE 2] Cost limit reached. Using current prediction.")
                    # Still try to parse what we got
                    prediction, reasoning = parse_llm_response(response_text)
                    prediction = calibrate_prediction(prediction)
                    return {
                        "event_id": event.event_id,
                        "prediction": prediction,
                        "reasoning": reasoning,
                    }
                
                prediction, reasoning = parse_llm_response(response_text)
                prediction = calibrate_prediction(prediction)

                print(f"[PHASE 2] Success with {model}: prediction={prediction}")
                print(f"[PHASE 2] Cost: ${cost:.6f} | Total: ${cost_tracker.get_total():.6f}")
                return {
                    "event_id": event.event_id,
                    "prediction": prediction,
                    "reasoning": reasoning,
                }

            except httpx.HTTPStatusError as e:
                try:
                    error_detail = e.response.json().get("detail", "")
                except Exception:
                    error_detail = ""

                if e.response.status_code == 503:
                    if attempt < max_503_retries - 1:
                        delay = backoff_503 ** (attempt + 1)
                        print(f"[PHASE 2] Model {model} unavailable (503). Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue  # Retry same model
                    else:
                        # After retries, swap to next model
                        detail_msg = f": {error_detail}" if error_detail else ""
                        print(
                            f"[PHASE 2] Model {model} still unavailable after {max_503_retries} retries{detail_msg}. Trying next model..."
                        )
                        break
                elif e.response.status_code == 404:
                    # Model not found - skip immediately
                    print(f"[PHASE 2] Model {model} not found (404). Trying next model...")
                    break
                else:
                    detail_msg = f": {error_detail}" if error_detail else ""
                    print(
                        f"[PHASE 2] HTTP error {e.response.status_code} with {model}{detail_msg}. Trying next model..."
                    )
                    break

            except Exception as e:
                print(f"[PHASE 2] Error with {model}: {e}. Trying next model...")
                break

    print("[PHASE 2] All models failed. Returning fallback prediction.")
    return {
        "event_id": event.event_id,
        "prediction": 0.5,
        "reasoning": "Unable to generate forecast due to model availability issues. Returning neutral prediction.",
    }


# =============================================================================
# MAIN AGENT
# =============================================================================


async def run_agent(event: AgentData) -> dict:
    """
    Two-phase forecasting agent:
    1. Research: Gather context using Desearch
    2. Forecast: Generate prediction using LLM (Chutes)

    Improvements:
    - Timeout management throughout execution
    - Cost tracking with early exit
    - Better error handling
    - Prediction calibration
    - Smart tool selection
    - Robust parsing
    """
    cost_tracker = CostTracker()
    start_time = time.time()

    def check_timeout(buffer: float = 10.0) -> bool:
        """Check if enough time remains."""
        elapsed = time.time() - start_time
        return elapsed < (EXECUTION_TIMEOUT - buffer)

    # Check which models are available (with timeout check)
    if not check_timeout(5.0):
        print("[WARNING] Not enough time for model check. Using default models.")
        available_models = LLMS
    else:
        try:
            active_chutes = await fetch_chutes_active_models(min_instances=MIN_INSTANCES)
            available_models = get_available_models(LLMS, active_chutes)
            if not available_models:
                print("[WARNING] No models available. Will attempt with preferred list anyway.")
                available_models = LLMS
        except Exception as e:
            print(f"[WARNING] Failed to check model availability: {e}. Using default models.")
            available_models = LLMS

    # Phase 1: Research (with timeout and cost checking)
    context = None
    if check_timeout(30.0):  # Need at least 30s for research
        context = await research_event(event, cost_tracker, start_time)
    else:
        print("[INFO] Skipping research due to time constraints.")

    # Phase 2: Forecast (with timeout and cost checking)
    result = await forecast_with_llm(event, context, available_models, cost_tracker, start_time)

    elapsed = time.time() - start_time
    print(f"[AGENT] Complete in {elapsed:.2f}s")
    print(f"[AGENT] Total run cost: ${cost_tracker.get_total():.6f}")
    print(f"[AGENT] Time remaining: {EXECUTION_TIMEOUT - elapsed:.2f}s")

    return result


def agent_main(event_data: dict) -> dict:
    """
    Entry point for the forecasting agent.

    Args:
        event_data: Event information dict

    Returns:
        dict with keys: event_id, prediction, reasoning
    """
    event = AgentData.model_validate(event_data)
    print(f"\n[AGENT] Running forecast for event: {event.event_id}")
    print(f"[AGENT] Title: {event.title}")

    return asyncio.run(run_agent(event))
