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

# Ensemble configuration
USE_ENSEMBLE = True  # Use multiple models for better accuracy
MAX_ENSEMBLE_MODELS = 2  # Max models to use (cost/time aware)
ENSEMBLE_MIN_AGREEMENT = 0.10  # Min difference to trust ensemble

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
    """Build targeted, focused research prompt for Desearch."""
    cutoff_date = event.cutoff.strftime('%Y-%m-%d')
    title_lower = event.title.lower()
    
    # Determine event category for targeted search
    if any(kw in title_lower for kw in ["crypto", "bitcoin", "ethereum", "blockchain", "token", "coin"]):
        category = "cryptocurrency"
        focus = "market data, price movements, adoption news, regulatory updates"
    elif any(kw in title_lower for kw in ["politics", "election", "president", "congress", "senate", "vote"]):
        category = "politics"
        focus = "polls, official statements, legislative progress, voting records"
    elif any(kw in title_lower for kw in ["economic", "gdp", "inflation", "unemployment", "market", "stock"]):
        category = "economics"
        focus = "economic indicators, market data, expert forecasts, financial reports"
    elif any(kw in title_lower for kw in ["tech", "ai", "software", "startup", "company", "product"]):
        category = "technology"
        focus = "company announcements, product launches, industry trends, technical feasibility"
    else:
        category = "general"
        focus = "recent news, expert opinions, relevant data"
    
    return f"""Find the most relevant information to forecast this event:

EVENT: "{event.title}"
DESCRIPTION: {event.description}
DEADLINE: {cutoff_date}

PRIORITY (in order):
1. Latest developments (last 7 days): News, announcements, breaking updates
2. Historical patterns: How often similar events occur, base rates
3. Expert analysis: Professional forecasts, institutional opinions
4. Key indicators: Early signals, trends, momentum

FOCUS AREA ({category}): {focus}

Return only information that directly affects whether this event will occur by {cutoff_date}. Be concise and relevant."""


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

    system_prompt = """You are an expert probabilistic forecaster. Your goal is accurate, well-calibrated predictions.

KEY PRINCIPLES:
1. Start with base rates: What % of similar events occur? (Examples: elections ~50%, coin flips ~50%, rare events ~5-10%)
2. Update with evidence: How does new information shift probability?
3. Avoid extremes: Use 0.10-0.90 range unless evidence is overwhelming
4. Consider uncertainty: More unknowns = wider probability range
5. Time matters: Shorter deadlines = more uncertainty

CALIBRATION:
- 0.50 = No information, coin flip
- 0.55-0.65 = Slight lean, weak evidence
- 0.65-0.75 = Moderate confidence, some evidence
- 0.75-0.85 = High confidence, strong evidence
- 0.85-0.90 = Very high confidence, overwhelming evidence
- 0.90+ = Near certainty (rare, use cautiously)

Be well-calibrated: If you predict 0.70, you should be right ~70% of the time."""

    # Determine base rate examples based on event type
    title_lower = event.title.lower()
    if any(kw in title_lower for kw in ["election", "vote", "president", "senate", "congress"]):
        base_rate_example = "Political events: Elections are typically close (~50%), policy changes vary (~30-60%)"
    elif any(kw in title_lower for kw in ["crypto", "bitcoin", "price", "token"]):
        base_rate_example = "Crypto events: Price movements are volatile (~50% up/down), adoption varies (~20-40%)"
    elif any(kw in title_lower for kw in ["economic", "gdp", "inflation", "market"]):
        base_rate_example = "Economic events: Recessions are rare (~10-20%), growth varies (~40-60%)"
    elif any(kw in title_lower for kw in ["tech", "ai", "product", "launch"]):
        base_rate_example = "Tech events: Product launches succeed ~60-70%, adoption varies (~30-50%)"
    else:
        base_rate_example = "General events: Base rates vary, typically 30-70% for most binary outcomes"
    
    context_section = context if context and len(context.strip()) > 50 else "No additional research context. Use event description and general knowledge."
    
    user_prompt = f"""Forecast this binary event:

EVENT: {event.title}
DESCRIPTION: {event.description}
DEADLINE: {cutoff_date} ({time_horizon}, {days_until} days)

RESEARCH CONTEXT:
{context_section}

BASE RATE REFERENCE: {base_rate_example}

ANALYSIS:
1. Base rate: What % of similar events occur? Start here.
2. Evidence: What supports/contradicts this? How strong?
3. Uncertainty: What unknowns remain? ({days_until} days for changes)
4. Probability: Combine base rate + evidence + uncertainty

OUTPUT FORMAT:
PREDICTION: [0.0-1.0, typically 0.10-0.90]
REASONING: [2-3 sentences: base rate, key evidence, final estimate]

Be well-calibrated. Accuracy > confidence."""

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
            # Filter out low-quality context (too short, repetitive, or irrelevant)
            context_lines = context.split('\n')
            filtered_lines = []
            seen = set()
            for line in context_lines:
                line_stripped = line.strip()
                # Skip very short lines, duplicates, and noise
                if len(line_stripped) > 20 and line_stripped.lower() not in seen:
                    seen.add(line_stripped.lower())
                    filtered_lines.append(line)
            
            context = '\n'.join(filtered_lines)
            
            # Extract key information: prioritize numbers, dates, and important keywords
            # This helps focus on actionable information
            key_sentences = []
            for line in filtered_lines:
                # Prioritize lines with numbers, dates, or key indicators
                if any(char.isdigit() for char in line) or \
                   any(kw in line.lower() for kw in ['percent', '%', 'likely', 'unlikely', 'will', 'won\'t', 'expected']):
                    key_sentences.append(line)
            
            # If we found key sentences, prioritize them
            if key_sentences and len(key_sentences) > 0:
                # Put key sentences first, then rest
                context = '\n'.join(key_sentences[:5] + [line for line in filtered_lines if line not in key_sentences[:5]])
            
            # Smart truncation: keep beginning and end if too long
            if len(context) > MAX_CONTEXT_LENGTH:
                half = MAX_CONTEXT_LENGTH // 2
                context = context[:half] + "\n[... truncated ...]\n" + context[-half:]
            
            # Quality check: ensure context has meaningful content
            if len(context.strip()) < 50:
                print("[PHASE 1] Context too short, may be low quality")
                context = None
            else:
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


async def call_llm(model: str, messages: list[dict], temperature: float = 0.4) -> tuple[str, float]:
    """Call LLM with temperature control for better consistency."""
    async with httpx.AsyncClient(timeout=45.0) as client:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,  # Lower = more consistent, higher = more creative
            "max_tokens": 500,  # Limit response length for cost/time efficiency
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
            r'estimate[:\s]+([0-9.]+)',  # "estimate: 0.75"
            r'forecast[:\s]+([0-9.]+)',  # "forecast: 0.75"
            r'([0-9]\.[0-9]{1,2})\s*(?:probability|chance|likelihood)',  # "0.75 probability"
            r'\b([0-9]\.[0-9]{1,2})\b',  # Standalone number 0.75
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


def get_event_type(event: AgentData) -> str:
    """Determine event type for adaptive strategies."""
    title_lower = event.title.lower()
    if any(kw in title_lower for kw in ["crypto", "bitcoin", "ethereum", "blockchain", "token", "coin"]):
        return "crypto"
    elif any(kw in title_lower for kw in ["politics", "election", "president", "congress", "senate", "vote"]):
        return "politics"
    elif any(kw in title_lower for kw in ["economic", "gdp", "inflation", "unemployment", "market", "stock", "recession"]):
        return "economics"
    elif any(kw in title_lower for kw in ["tech", "ai", "software", "startup", "company", "product", "launch"]):
        return "technology"
    elif any(kw in title_lower for kw in ["sports", "game", "match", "championship", "tournament"]):
        return "sports"
    else:
        return "general"


def get_adaptive_temperature(event_type: str) -> float:
    """Get optimal temperature based on event type."""
    # Lower temp = more consistent, higher temp = more creative
    temp_map = {
        "crypto": 0.5,      # More volatile, need flexibility
        "politics": 0.3,    # More structured, need consistency
        "economics": 0.4,   # Balanced
        "technology": 0.4,  # Balanced
        "sports": 0.5,      # More variable outcomes
        "general": 0.4,     # Default
    }
    return temp_map.get(event_type, 0.4)


def calibrate_prediction(prediction: float, event_type: str = "general") -> float:
    """Apply adaptive calibration based on event type."""
    # Less aggressive calibration - preserve more signal
    # Different calibration curves for different event types
    if event_type == "crypto":
        # Crypto is more volatile, allow wider range
        if prediction < 0.05:
            return 0.05 + (prediction - 0.0) * 0.5
        elif prediction > 0.95:
            return 0.95 - (1.0 - prediction) * 0.5
    elif event_type == "politics":
        # Politics is more predictable, moderate calibration
        if prediction < 0.05:
            return 0.05 + (prediction - 0.0) * 0.7
        elif prediction > 0.95:
            return 0.95 - (1.0 - prediction) * 0.7
    else:
        # General calibration
        if prediction < 0.05:
            return 0.05 + (prediction - 0.0) * 0.6
        elif prediction > 0.95:
            return 0.95 - (1.0 - prediction) * 0.6
    
    # Handle edge cases
    if prediction < 0.1:
        return 0.1 + (prediction - 0.08) * 0.5 if prediction > 0.08 else 0.1
    elif prediction > 0.9:
        return 0.9 - (prediction - 0.92) * 0.5 if prediction < 0.92 else 0.9
    else:
        # Middle range: keep as is (preserve signal)
        return prediction


def ensemble_predictions(predictions: list[float], method: str = "median") -> float:
    """Combine multiple predictions using ensemble method."""
    if not predictions:
        return 0.5
    
    if len(predictions) == 1:
        return predictions[0]
    
    if method == "median":
        # Median is more robust to outliers
        sorted_preds = sorted(predictions)
        mid = len(sorted_preds) // 2
        if len(sorted_preds) % 2 == 0:
            return (sorted_preds[mid - 1] + sorted_preds[mid]) / 2
        else:
            return sorted_preds[mid]
    elif method == "mean":
        # Simple average
        return sum(predictions) / len(predictions)
    elif method == "trimmed_mean":
        # Remove outliers and average
        sorted_preds = sorted(predictions)
        trim = len(sorted_preds) // 4
        trimmed = sorted_preds[trim:-trim] if trim > 0 else sorted_preds
        return sum(trimmed) / len(trimmed) if trimmed else sum(predictions) / len(predictions)
    else:
        return sum(predictions) / len(predictions)


async def forecast_with_llm(
    event: AgentData, 
    context: Optional[str], 
    available_models: list[str],
    cost_tracker: CostTracker,
    start_time: float
) -> dict:
    """Generate forecast with timeout and cost checking, optionally using ensemble."""
    print("[PHASE 2] Generating forecast with LLM...")

    # Check timeout before starting
    if time.time() - start_time > EXECUTION_TIMEOUT - 20:
        print("[PHASE 2] Not enough time for LLM call. Using fallback.")
        return {
            "event_id": event.event_id,
            "prediction": 0.5,
            "reasoning": "Timeout constraint - using neutral prediction.",
        }

    event_type = get_event_type(event)
    temperature = get_adaptive_temperature(event_type)
    messages = build_forecast_messages(event, context or "")
    
    # Decide if we should use ensemble
    use_ensemble = USE_ENSEMBLE and len(available_models) >= 2
    if use_ensemble:
        # Check if we have time and cost budget for ensemble
        time_remaining = EXECUTION_TIMEOUT - (time.time() - start_time)
        cost_remaining = COST_LIMIT - cost_tracker.get_total()
        # Only use ensemble if we have enough time (30s) and cost budget ($0.01)
        if time_remaining < 30 or cost_remaining < 0.01:
            use_ensemble = False
            print("[PHASE 2] Not enough time/cost for ensemble. Using single model.")
    
    if use_ensemble:
        # Ensemble approach: get predictions from multiple models
        print(f"[PHASE 2] Using ensemble with up to {MAX_ENSEMBLE_MODELS} models")
        predictions = []
        reasonings = []
        
        for i, model in enumerate(available_models[:MAX_ENSEMBLE_MODELS]):
            # Check timeout before each model
            if time.time() - start_time > EXECUTION_TIMEOUT - 15:
                print(f"[PHASE 2] Timeout approaching. Using {len(predictions)} predictions.")
                break
            
            print(f"[PHASE 2] Ensemble model {i+1}/{min(MAX_ENSEMBLE_MODELS, len(available_models))}: {model}")
            
            try:
                async def llm_call():
                    return await call_llm(model, messages, temperature=temperature)
                
                response_text, cost = await retry_with_backoff(llm_call)
                
                # Check cost limit
                if not cost_tracker.add(cost):
                    print(f"[PHASE 2] Cost limit reached. Using {len(predictions)} predictions.")
                    break
                
                prediction, reasoning = parse_llm_response(response_text)
                prediction = calibrate_prediction(prediction, event_type)
                predictions.append(prediction)
                reasonings.append(reasoning)
                
                print(f"[PHASE 2] Model {model}: prediction={prediction:.3f}, cost=${cost:.6f}")
                
            except Exception as e:
                print(f"[PHASE 2] Model {model} failed: {e}. Continuing with other models.")
                continue
        
        if predictions:
            # Combine predictions using median (more robust)
            final_prediction = ensemble_predictions(predictions, method="median")
            # Combine reasonings
            combined_reasoning = f"Ensemble of {len(predictions)} models: " + \
                                f"predictions={[f'{p:.3f}' for p in predictions]}, " + \
                                f"final={final_prediction:.3f}. " + \
                                f"Primary reasoning: {reasonings[0] if reasonings else 'N/A'}"
            
            print(f"[PHASE 2] Ensemble result: {final_prediction:.3f} from {len(predictions)} models")
            return {
                "event_id": event.event_id,
                "prediction": final_prediction,
                "reasoning": combined_reasoning,
            }
        else:
            print("[PHASE 2] All ensemble models failed. Falling back to single model.")
            use_ensemble = False
    
    # Single model approach (original logic)
    if not use_ensemble:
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
                        return await call_llm(model, messages, temperature=temperature)

                    response_text, cost = await retry_with_backoff(llm_call)
                    
                    # Check cost limit
                    if not cost_tracker.add(cost):
                        print(f"[PHASE 2] Cost limit reached. Using current prediction.")
                        # Still try to parse what we got
                        prediction, reasoning = parse_llm_response(response_text)
                        prediction = calibrate_prediction(prediction, event_type)
                        return {
                            "event_id": event.event_id,
                            "prediction": prediction,
                            "reasoning": reasoning,
                        }
                    
                    prediction, reasoning = parse_llm_response(response_text)
                    prediction = calibrate_prediction(prediction, event_type)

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
