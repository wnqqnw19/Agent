import asyncio
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
from pydantic import BaseModel

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

RUN_ID = os.getenv("RUN_ID")
if not RUN_ID:
    raise ValueError("RUN_ID environment variable is required but not set")

PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
CHUTES_URL = f"{PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{PROXY_URL}/api/gateway/desearch"

# =============================================================================
# CONSTANTS
# =============================================================================

MIN_INSTANCES = 5
LLMS = [
    "tngtech/DeepSeek-TNG-R1T2-Chimera",
    "deepseek-ai/DeepSeek-V3.1",
    "zai-org/GLM-4.5",
    "openai/gpt-oss-120b",
]

MAX_RETRIES = 3
BASE_BACKOFF = 1.5
EXECUTION_TIMEOUT = 140  # 150s limit - 10s buffer
COST_LIMIT = 0.018  # $0.02 limit - 10% buffer
MAX_CONTEXT_LENGTH = 5000  # Increased to preserve more information
MAX_CRAWL_URLS = 4  # Limit crawling to top 4 URLs

# Time budgets (in seconds)
RESEARCH_TIME_BUDGET = 50
FORECAST_TIME_BUDGET = 40
OVERHEAD_BUFFER = 20


class CostTracker:
    def __init__(self):
        self.total = 0.0
    
    def add(self, cost: float) -> bool:
        """Add cost and return True if under limit."""
        self.total += cost
        print(f"[COST] Added ${cost:.6f}, Total: ${self.total:.6f} / ${COST_LIMIT:.6f}")
        if self.total >= COST_LIMIT:
            print(f"[WARNING] Cost limit exceeded: ${self.total:.6f} >= ${COST_LIMIT:.6f}")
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
# HELPER FUNCTIONS
# =============================================================================


async def fetch_chutes_active_models(min_instances: int = 5) -> list[ChuteModelStatus]:
    """Fetch available Chutes models with sufficient instances."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{CHUTES_URL}/status")
            response.raise_for_status()
            chutes_statuses = [ChuteModelStatus.model_validate(item) for item in response.json()]
            filtered = [chute for chute in chutes_statuses if chute.active_instance_count >= min_instances]
            return filtered
    except Exception as e:
        print(f"[WARNING] Failed to fetch chutes status: {e}")
        return []


def get_available_models(all_models: list[str], active_chutes: list[ChuteModelStatus]) -> list[str]:
    """Get available models from active chutes."""
    active_names = {chute.name for chute in active_chutes}
    available = [model for model in all_models if model in active_names]
    if available:
        print(f"[INFO] Available models: {available}")
    else:
        print("[WARNING] No preferred models available. Will try all from list.")
        available = all_models
    return available


async def retry_with_backoff(func, max_retries: int = MAX_RETRIES):
    """Retry function with exponential backoff."""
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
            if e.response.status_code == 429:  # Rate limit
                if attempt < max_retries - 1:
                    delay = BASE_BACKOFF ** (attempt + 1)
                    print(f"[RETRY] Rate limited (429), retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    raise Exception(f"Rate limit exceeded after {max_retries} retries")
            else:
                raise Exception(f"HTTP {e.response.status_code}: {e.response.text[:200]}")
        except Exception:
            raise


def clip_probability(prediction: float) -> float:
    """Clip prediction to valid range [0.0, 1.0]."""
    return max(0.0, min(1.0, prediction))


def calibrate_prediction(prediction: float, context: Optional[str] = None) -> float:
    """
    Light calibration: only clip extremes, preserve signal.
    Brier score penalizes squared error, so being slightly wrong is much better than very wrong.
    
    Special handling: If context suggests event already happened or subject didn't participate,
    allow 0.0 predictions (don't clip to 0.05).
    """
    original = prediction
    
    # Check context for indicators that 0.0 might be appropriate
    allow_zero = False
    if context:
        context_lower = context.lower()
        # Indicators that subject didn't participate or event already happened with negative outcome
        zero_indicators = [
            'did not', "didn't", 'not participate', 'did not reach', 'did not qualify',
            'eliminated', 'lost', 'defeated', 'did not win', "didn't win",
            'already happened', 'already occurred', 'was played', 'took place'
        ]
        allow_zero = any(indicator in context_lower for indicator in zero_indicators)
    
    # Only clip extreme values, preserve middle range
    # Allow 0.0 if context suggests it's appropriate
    if prediction < 0.05:
        if allow_zero and prediction < 0.02:
            # Very low prediction with context support = keep as 0.0
            calibrated = 0.0
            print(f"[CALIBRATE] Allowed 0.0 based on context: {original:.3f} -> {calibrated:.3f}")
        else:
            calibrated = 0.05  # Minimum reasonable prediction
            print(f"[CALIBRATE] Clipped low: {original:.3f} -> {calibrated:.3f}")
    elif prediction > 0.95:
        calibrated = 0.95  # Maximum reasonable prediction
        print(f"[CALIBRATE] Clipped high: {original:.3f} -> {calibrated:.3f}")
    else:
        calibrated = prediction  # Preserve signal in middle range
        print(f"[CALIBRATE] Preserved: {calibrated:.3f}")
    return calibrated


def extract_key_info(text: str) -> str:
    """Extract key information from text: numbers, dates, probabilities, key phrases."""
    print(f"[EXTRACT] Extracting key info from {len(text)} characters")
    lines = text.split('\n')
    key_lines = []
    high_priority_lines = []
    
    # High priority keywords (outcomes, results, winners)
    high_priority_keywords = [
        'won', 'win', 'winner', 'champion', 'defeated', 'beat', 'lost', 'loss',
        'result', 'outcome', 'final', 'score', 'victory', 'defeat',
        'participated', 'reached', 'qualified', 'eliminated', 'did not', "didn't"
    ]
    
    # Important keywords that indicate useful information
    important_keywords = [
        'percent', '%', 'probability', 'likely', 'unlikely', 'expected', 'forecast',
        'will', "won't", 'should', 'may', 'might', 'chance', 'odds', 'bet',
        'announce', 'decision', 'vote', 'pass', 'fail', 'approve', 'reject',
        'increase', 'decrease', 'rise', 'fall', 'up', 'down', 'higher', 'lower',
        'played', 'game', 'match', 'championship', 'final', 'semifinal'
    ]
    
    for line in lines:
        line_stripped = line.strip()
        if len(line_stripped) < 15:  # Reduced from 20 to capture more
            continue
        
        # Check for high priority keywords (outcomes, results)
        has_high_priority = any(kw in line.lower() for kw in high_priority_keywords)
        has_number = any(char.isdigit() for char in line)
        has_keyword = any(kw in line.lower() for kw in important_keywords)
        
        if has_high_priority:
            high_priority_lines.append(line_stripped)
        elif has_number or has_keyword:
            key_lines.append(line_stripped)
    
    print(f"[EXTRACT] Found {len(high_priority_lines)} high-priority lines, {len(key_lines)} key lines from {len(lines)} total lines")
    
    # Prioritize high-priority lines (outcomes, results), then key lines, then rest
    if high_priority_lines:
        # Use high priority lines first, then key lines
        combined_priority = high_priority_lines + key_lines
        result = '\n'.join(combined_priority[:30])  # Increased from 20 to 30
        print(f"[EXTRACT] Using {len(combined_priority[:30])} priority lines (high-priority first)")
    elif key_lines:
        result = '\n'.join(key_lines[:25])  # Increased from 20 to 25
        print(f"[EXTRACT] Using {len(key_lines[:25])} key lines")
    else:
        # Fallback: use original text (truncated)
        result = text[:MAX_CONTEXT_LENGTH]
        print(f"[EXTRACT] No key lines found, using first {MAX_CONTEXT_LENGTH} chars")
    
    # Final truncation if needed (but preserve more content)
    if len(result) > MAX_CONTEXT_LENGTH:
        # Keep more of the beginning (where high-priority info usually is)
        keep_start = int(MAX_CONTEXT_LENGTH * 0.7)  # Keep 70% from start
        keep_end = MAX_CONTEXT_LENGTH - keep_start
        result = result[:keep_start] + "\n[... truncated ...]\n" + result[-keep_end:]
        print(f"[EXTRACT] Truncated to {MAX_CONTEXT_LENGTH} characters (preserved start)")
    
    print(f"[EXTRACT] Final context length: {len(result)} characters")
    return result


# =============================================================================
# PHASE 1: RESEARCH WITH WEB SEARCH + CRAWL
# =============================================================================


def build_search_query(event: AgentData) -> str:
    """Build focused search query from event."""
    # Start with the title (it's usually well-formed)
    title = event.title.strip()
    
    # Check if event might have already happened (cutoff date in past)
    try:
        now = datetime.now(timezone.utc) if event.cutoff.tzinfo else datetime.now()
        cutoff_dt = event.cutoff if event.cutoff.tzinfo else event.cutoff.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        days_until = (cutoff_dt - now).days
        event_past = days_until < 0
    except Exception:
        event_past = False
    
    # For questions, remove question words and format better
    if title.startswith("Will ") or title.startswith("Did ") or title.startswith("Does "):
        # Remove question words and "?" for better search
        query = title.replace("Will ", "").replace("Did ", "").replace("Does ", "").replace("?", "").strip()
    else:
        query = title
    
    # If event is in the past, add result/winner keywords for better search
    if event_past:
        # Add keywords to find results
        if "win" in query.lower():
            query = query.replace("win", "won result winner")
        else:
            query = f"{query} result winner outcome"
        print(f"[QUERY] Event appears to be in the past, adding result keywords")
    
    # Add year if mentioned in description but not in title
    desc = event.description[:150] if len(event.description) > 150 else event.description
    year_match = re.search(r'\b(20\d{2})\b', desc)
    if year_match and year_match.group(1) not in query:
        year = year_match.group(1)
        query = f"{query} {year}"
    
    # Limit query length and clean up
    query = re.sub(r'\s+', ' ', query).strip()[:200]
    print(f"[QUERY] Built search query: '{query}' (event_past={event_past})")
    return query


async def web_search(query: str, num_results: int = 10) -> list[dict]:
    """Perform web search and return results."""
    print(f"[SEARCH] Starting web search: query='{query}', num_results={num_results}")
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.post(
                f"{DESEARCH_URL}/web/search",
                json={
                    "run_id": RUN_ID,
                    "query": query,
                    "num": num_results,
                    "start": 0,
                }
            )
            response.raise_for_status()
            data = response.json()
            results = data.get("data", [])
            print(f"[SEARCH] Web search successful: found {len(results)} results")
            for i, result in enumerate(results[:3], 1):
                title = result.get("title", "No title")[:60]
                url = result.get("link", "No URL")[:60]
                print(f"[SEARCH]   Result {i}: {title} | {url}...")
            return results
    except Exception as e:
        print(f"[ERROR] Web search failed: {type(e).__name__}: {e}")
        return []


async def web_crawl(url: str) -> Optional[str]:
    """Crawl a URL and return content."""
    print(f"[CRAWL] Starting crawl: {url[:80]}...")
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                f"{DESEARCH_URL}/web/crawl",
                json={
                    "run_id": RUN_ID,
                    "url": url,
                }
            )
            response.raise_for_status()
            data = response.json()
            content = data.get("content", "")
            content_len = len(content) if content else 0
            print(f"[CRAWL] Crawl successful: extracted {content_len} characters")
            if content:
                preview = content[:100].replace("\n", " ")
                print(f"[CRAWL]   Preview: {preview}...")
            return content
    except Exception as e:
        print(f"[ERROR] Failed to crawl {url}: {type(e).__name__}: {e}")
        return None


async def research_event(event: AgentData, cost_tracker: CostTracker, start_time: float) -> Optional[str]:
    """
    Research event using web search + crawl (cheaper and faster than AI search).
    Strategy:
    1. Web search for relevant URLs
    2. Crawl top 3-4 URLs for full content
    3. Extract key information
    """
    print("[PHASE 1] Researching event via web search + crawl...")
    
    # Check time budget
    elapsed = time.time() - start_time
    if elapsed > RESEARCH_TIME_BUDGET:
        print("[PHASE 1] Time budget exceeded. Skipping research.")
        return None
    
    try:
        # Step 1: Web search
        query = build_search_query(event)
        print(f"[PHASE 1] Search query: {query}")
        
        async def search_call():
            return await web_search(query, num_results=10)
        
        search_results = await retry_with_backoff(search_call)
        
        if not search_results:
            print("[PHASE 1] No search results found.")
            return None
        
        print(f"[PHASE 1] Found {len(search_results)} search results")
        
        # Step 2: Crawl top URLs (limit to avoid timeout/cost)
        crawled_contents = []
        urls_to_crawl = search_results[:MAX_CRAWL_URLS]
        
        for i, result in enumerate(urls_to_crawl):
            # Check time budget before each crawl
            elapsed = time.time() - start_time
            time_left = RESEARCH_TIME_BUDGET - elapsed
            print(f"[PHASE 1] Time check: {elapsed:.1f}s elapsed, {time_left:.1f}s remaining")
            if elapsed > RESEARCH_TIME_BUDGET - 5:  # Leave 5s buffer
                print(f"[PHASE 1] Time budget running low. Crawled {i} URLs.")
                break
            
            url = result.get("link", "")
            if not url:
                print(f"[PHASE 1] Skipping result {i+1}: no URL")
                continue
            
            print(f"[PHASE 1] Crawling URL {i+1}/{len(urls_to_crawl)}: {url[:60]}...")
            crawl_start = time.time()
            content = await web_crawl(url)
            crawl_time = time.time() - crawl_start
            print(f"[PHASE 1] Crawl took {crawl_time:.2f}s")
            
            if content:
                # Extract snippet from search result + crawled content
                snippet = result.get("snippet", "")
                snippet_len = len(snippet) if snippet else 0
                content_len = len(content) if content else 0
                print(f"[PHASE 1]   Snippet: {snippet_len} chars, Content: {content_len} chars")
                
                # For very short content (like 12 chars), it's probably not useful
                if content_len < 50:
                    print(f"[PHASE 1]   Content too short ({content_len} chars), using snippet only")
                    if snippet:
                        crawled_contents.append(snippet)
                else:
                    # Use more content for better context (increased from 2000 to 3000)
                    combined = f"{snippet}\n\n{content[:3000]}"
                    crawled_contents.append(combined)
                    print(f"[PHASE 1]   Combined length: {len(combined)} chars")
            else:
                print(f"[PHASE 1]   No content extracted from URL {i+1}")
                # Still try to use snippet if available
                snippet = result.get("snippet", "")
                if snippet and len(snippet) > 50:
                    crawled_contents.append(snippet)
                    print(f"[PHASE 1]   Using snippet instead: {len(snippet)} chars")
        
        if not crawled_contents:
            # Fallback: use search snippets only
            print("[PHASE 1] No crawled content. Using search snippets.")
            crawled_contents = [r.get("snippet", "") for r in search_results[:5] if r.get("snippet")]
        
        # Step 3: Combine and extract key information
        combined_text = "\n\n---\n\n".join(crawled_contents)
        context = extract_key_info(combined_text)
        
        if context and len(context.strip()) > 50:
            preview = context[:200].replace("\n", " ")
            print(f"[PHASE 1] Research complete. Context length: {len(context)}")
            print(f"[PHASE 1] Preview: {preview}...")
            return context
        else:
            print("[PHASE 1] Context too short or empty.")
            return None
    
    except Exception as e:
        print(f"[PHASE 1] Research failed: {e}. Continuing without context.")
        return None


# =============================================================================
# PHASE 2: FORECAST WITH LLM
# =============================================================================


def build_forecast_messages(event: AgentData, context: Optional[str]) -> list[dict]:
    """Build LLM messages for forecasting with focus on calibration."""
    cutoff_date = event.cutoff.strftime("%Y-%m-%d %H:%M UTC")
    
    # Calculate days until deadline
    try:
        now = datetime.now(timezone.utc) if event.cutoff.tzinfo else datetime.now()
        cutoff_dt = event.cutoff if event.cutoff.tzinfo else event.cutoff.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        delta = cutoff_dt - now
        days_until = max(0, delta.days)
    except Exception:
        days_until = 0
    
    system_prompt = """You are an expert probabilistic forecaster. Your goal is accurate, well-calibrated predictions optimized for Brier score.

BRIER SCORE OPTIMIZATION:
- Brier score = (prediction - outcome)²
- Lower is better
- Being slightly wrong (0.1 error) = 0.01 Brier
- Being very wrong (0.5 error) = 0.25 Brier
- Strategy: Avoid extremes unless evidence is overwhelming

CALIBRATION GUIDELINES:
- 0.50 = No information, coin flip
- 0.55-0.65 = Slight lean, weak evidence
- 0.65-0.75 = Moderate confidence, some evidence
- 0.75-0.85 = High confidence, strong evidence
- 0.85-0.95 = Very high confidence, overwhelming evidence
- 0.95+ = Near certainty (use rarely)

PRINCIPLES:
1. Start with base rates: What % of similar events occur?
2. Update with evidence: How does new information shift probability?
3. Avoid extremes: Use 0.10-0.90 range unless evidence is overwhelming
4. Consider uncertainty: More unknowns = wider probability range
5. Time matters: Shorter deadlines = more uncertainty

Be well-calibrated: If you predict 0.70, you should be right ~70% of the time."""

    context_section = context if context and len(context.strip()) > 50 else "No additional research context available. Use event description and general knowledge."

    # Determine if event might have already happened
    event_past = days_until < 0
    past_note = ""
    if event_past:
        past_note = "\n\nCRITICAL: This event's deadline appears to be in the past. Check the research context for actual results/outcomes. If the event already occurred, determine the outcome from the context. If the subject did not participate or was eliminated, the probability should be 0.0 (not 0.1 or 0.15)."
    
    user_prompt = f"""Forecast this binary event:

EVENT: {event.title}
DESCRIPTION: {event.description}
DEADLINE: {cutoff_date} ({days_until} days from now){past_note}

RESEARCH CONTEXT:
{context_section}

ANALYSIS FRAMEWORK:
1. Check if event already happened: Look for results, outcomes, winners in research context
2. If event happened: Determine actual outcome (1.0 if yes, 0.0 if no)
3. If event didn't happen yet: Base rate: What % of similar events occur?
4. Evidence: What supports/contradicts this? How strong?
5. Uncertainty: What unknowns remain? ({days_until} days for changes)
6. Probability: Combine base rate + evidence + uncertainty

SPECIAL CASES:
- If subject did NOT participate/qualify: probability = 0.0 (not 0.1 or 0.15)
- If event already occurred and subject won: probability = 1.0
- If event already occurred and subject lost/didn't win: probability = 0.0
- If event already occurred but outcome unclear: use 0.0-0.1 range

OUTPUT FORMAT (CRITICAL):
PREDICTION: [0.0-1.0, typically 0.10-0.90, but use 0.0 or 1.0 if event already happened]
REASONING: [2-3 sentences: check if event happened, base rate, key evidence, final estimate]

Remember: Brier score penalizes squared error. Being slightly wrong is much better than being very wrong. Be well-calibrated. If the event already happened, determine the actual outcome."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def call_llm(model: str, messages: list[dict], temperature: float = 0.3) -> tuple[str, float]:
    """Call LLM with low temperature for consistency."""
    print(f"[LLM] Calling {model} with temperature={temperature}")
    print(f"[LLM] System message length: {len(messages[0].get('content', ''))} chars")
    print(f"[LLM] User message length: {len(messages[1].get('content', ''))} chars")
    
    async with httpx.AsyncClient(timeout=40.0) as client:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,  # Low temp for consistency
            "max_tokens": 400,  # Limit response length
            "run_id": RUN_ID,
        }
        llm_start = time.time()
        response = await client.post(
            f"{CHUTES_URL}/chat/completions",
            json=payload,
        )
        llm_time = time.time() - llm_start
        print(f"[LLM] Request took {llm_time:.2f}s, status={response.status_code}")
        
        response.raise_for_status()
        data = response.json()
        
        # Safely extract content with error handling
        try:
            choices = data.get("choices", [])
            print(f"[LLM] Response has {len(choices)} choices")
            if choices:
                message = choices[0].get("message", {})
                content = message.get("content", "")
                print(f"[LLM] Content type: {type(content)}, length: {len(content) if content else 0}")
                if not content or not isinstance(content, str):
                    print(f"[WARNING] Invalid content from LLM: {type(content)}, value={str(content)[:100]}")
                    content = ""
                else:
                    preview = content[:150].replace("\n", " ")
                    print(f"[LLM] Response preview: {preview}...")
            else:
                print(f"[WARNING] No choices in LLM response")
                content = ""
        except (IndexError, KeyError, TypeError) as e:
            print(f"[ERROR] Error extracting content from LLM response: {type(e).__name__}: {e}")
            print(f"[ERROR] Response keys: {list(data.keys()) if isinstance(data, dict) else 'Not a dict'}")
            content = ""
        
        cost = data.get("cost", 0.0)
        print(f"[LLM] Cost: ${cost:.6f}")
        return content, cost


def parse_llm_response(response_text: Optional[str]) -> tuple[float, str]:
    """Robustly parse LLM response for prediction and reasoning."""
    print(f"[PARSE] Parsing LLM response (length: {len(response_text) if response_text else 0})")
    prediction = 0.5
    reasoning = "No reasoning provided."
    
    # Handle None or empty response
    if not response_text or not isinstance(response_text, str):
        print(f"[ERROR] Invalid response_text type: {type(response_text)}, value: {str(response_text)[:100] if response_text else None}")
        return prediction, reasoning
    
    print(f"[PARSE] Full response: {response_text[:500]}...")
    
    # Extract prediction using multiple patterns
    prediction_patterns = [
        (r'PREDICTION:\s*([0-9.]+)', "PREDICTION: pattern"),
        (r'prediction:\s*([0-9.]+)', "prediction: pattern"),
        (r'probability:\s*([0-9.]+)', "probability: pattern"),
        (r'([0-9]\.[0-9]{1,2})\s*(?:probability|chance|likelihood)', "number probability pattern"),
        (r'\b([0-9]\.[0-9]{1,2})\b', "standalone number pattern"),
    ]
    
    for pattern, pattern_name in prediction_patterns:
        try:
            match = re.search(pattern, response_text, re.IGNORECASE | re.MULTILINE)
            if match:
                try:
                    pred_value = float(match.group(1))
                    print(f"[PARSE] Found prediction using {pattern_name}: {pred_value}")
                    if 0.0 <= pred_value <= 1.0:
                        prediction = pred_value
                        print(f"[PARSE] Using prediction as-is: {prediction}")
                    elif 0.0 <= pred_value <= 100.0:
                        prediction = pred_value / 100.0
                        print(f"[PARSE] Converted percentage to probability: {pred_value}% -> {prediction}")
                    break
                except (ValueError, IndexError) as e:
                    print(f"[PARSE] Error converting {pattern_name} match: {e}")
                    continue
        except Exception as e:
            print(f"[WARNING] Error parsing prediction pattern {pattern_name}: {e}")
            continue
    
    if prediction == 0.5:
        print(f"[PARSE] No prediction pattern matched, using default: {prediction}")
    
    # Extract reasoning
    reasoning_patterns = [
        (r'REASONING:\s*(.+?)(?=\n[A-Z]+:|$)', "REASONING: pattern"),
        (r'reasoning:\s*(.+?)(?=\n[A-Z]+:|$)', "reasoning: pattern"),
        (r'explanation:\s*(.+?)(?=\n[A-Z]+:|$)', "explanation: pattern"),
    ]
    
    for pattern, pattern_name in reasoning_patterns:
        try:
            match = re.search(pattern, response_text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
            if match:
                reasoning = match.group(1).strip()
                print(f"[PARSE] Found reasoning using {pattern_name}: {reasoning[:100]}...")
                break
        except Exception as e:
            print(f"[WARNING] Error parsing reasoning pattern {pattern_name}: {e}")
            continue
    
    prediction_before = prediction
    prediction = clip_probability(prediction)
    if prediction != prediction_before:
        print(f"[PARSE] Clipped prediction: {prediction_before} -> {prediction}")
    
    print(f"[PARSE] Final: prediction={prediction:.3f}, reasoning_length={len(reasoning)}")
    return prediction, reasoning


async def forecast_with_llm(
    event: AgentData,
    context: Optional[str],
    available_models: list[str],
    cost_tracker: CostTracker,
    start_time: float
) -> dict:
    """Generate forecast using single best model (simplified, more reliable)."""
    print("[PHASE 2] Generating forecast with LLM...")
    
    # Check time budget
    elapsed = time.time() - start_time
    if elapsed > FORECAST_TIME_BUDGET:
        print("[PHASE 2] Time budget exceeded. Using fallback.")
        return {
            "event_id": event.event_id,
            "prediction": 0.5,
            "reasoning": "Timeout constraint - using neutral prediction.",
        }
    
    messages = build_forecast_messages(event, context)
    temperature = 0.3  # Low temperature for consistency
    
    # Try each available model in order
    for i, model in enumerate(available_models):
        elapsed = time.time() - start_time
        if elapsed > FORECAST_TIME_BUDGET - 10:
            print("[PHASE 2] Time budget running low. Using fallback.")
            break
        
        print(f"[PHASE 2] Trying model {i+1}/{len(available_models)}: {model}")
        
        max_503_retries = 2
        backoff_503 = 1.5
        
        for attempt in range(max_503_retries):
            elapsed = time.time() - start_time
            if elapsed > FORECAST_TIME_BUDGET - 5:
                print("[PHASE 2] Time budget running low. Skipping retry.")
                break
            
            try:
                async def llm_call():
                    return await call_llm(model, messages, temperature=temperature)
                
                print(f"[PHASE 2] Attempt {attempt+1}/{max_503_retries} for {model}")
                call_start = time.time()
                response_text, cost = await retry_with_backoff(llm_call)
                call_time = time.time() - call_start
                print(f"[PHASE 2] LLM call completed in {call_time:.2f}s")
                
                # Validate response before parsing
                if not response_text or not isinstance(response_text, str) or len(response_text.strip()) == 0:
                    print(f"[PHASE 2] Empty or invalid response from {model}")
                    print(f"[PHASE 2]   Type: {type(response_text)}, Length: {len(response_text) if response_text else 0}")
                    print(f"[PHASE 2] Trying next model...")
                    break
                
                # Check cost limit
                if not cost_tracker.add(cost):
                    print(f"[PHASE 2] Cost limit reached. Using current prediction.")
                    prediction, reasoning = parse_llm_response(response_text)
                    prediction = calibrate_prediction(prediction, context)
                    return {
                        "event_id": event.event_id,
                        "prediction": prediction,
                        "reasoning": reasoning,
                    }
                
                prediction, reasoning = parse_llm_response(response_text)
                prediction_before_cal = prediction
                prediction = calibrate_prediction(prediction, context)
                
                print(f"[PHASE 2] Success with {model}")
                print(f"[PHASE 2]   Raw prediction: {prediction_before_cal:.3f}")
                print(f"[PHASE 2]   Calibrated prediction: {prediction:.3f}")
                print(f"[PHASE 2]   Reasoning length: {len(reasoning)} chars")
                print(f"[PHASE 2]   Cost: ${cost:.6f} | Total: ${cost_tracker.get_total():.6f}")
                
                return {
                    "event_id": event.event_id,
                    "prediction": prediction,
                    "reasoning": reasoning,
                }
            
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 503:
                    if attempt < max_503_retries - 1:
                        delay = backoff_503 ** (attempt + 1)
                        print(f"[PHASE 2] Model {model} unavailable (503). Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        print(f"[PHASE 2] Model {model} still unavailable after {max_503_retries} retries. Trying next model...")
                        break
                elif e.response.status_code == 404:
                    print(f"[PHASE 2] Model {model} not found (404). Trying next model...")
                    break
                else:
                    print(f"[PHASE 2] HTTP error {e.response.status_code} with {model}. Trying next model...")
                    break
            
            except Exception as e:
                print(f"[PHASE 2] Error with {model}: {e}. Trying next model...")
                break
    
    # Fallback: return neutral prediction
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
    Optimized two-phase forecasting agent:
    1. Research: Web search + crawl (cheaper, faster than AI search)
    2. Forecast: Single best model (simpler, more reliable than ensemble)
    
    Optimized for Brier score: (prediction - outcome)²
    """
    cost_tracker = CostTracker()
    start_time = time.time()
    
    def time_remaining() -> float:
        return EXECUTION_TIMEOUT - (time.time() - start_time)
    
    # Check model availability (quick check)
    if time_remaining() > 5:
        try:
            active_chutes = await fetch_chutes_active_models(min_instances=MIN_INSTANCES)
            available_models = get_available_models(LLMS, active_chutes)
            if not available_models:
                available_models = LLMS
        except Exception as e:
            print(f"[WARNING] Failed to check model availability: {e}. Using default models.")
            available_models = LLMS
    else:
        print("[WARNING] Not enough time for model check. Using default models.")
        available_models = LLMS
    
    # Phase 1: Research (web search + crawl)
    print(f"[AGENT] Starting Phase 1: Research (time remaining: {time_remaining():.1f}s)")
    context = None
    phase1_time = 0.0
    if time_remaining() > RESEARCH_TIME_BUDGET:
        phase1_start = time.time()
        context = await research_event(event, cost_tracker, start_time)
        phase1_time = time.time() - phase1_start
        print(f"[AGENT] Phase 1 completed in {phase1_time:.2f}s")
        print(f"[AGENT] Context available: {context is not None}, length: {len(context) if context else 0}")
    else:
        print(f"[INFO] Skipping research: only {time_remaining():.1f}s remaining (need {RESEARCH_TIME_BUDGET}s)")
    
    # Phase 2: Forecast (single best model)
    print(f"[AGENT] Starting Phase 2: Forecast (time remaining: {time_remaining():.1f}s)")
    phase2_start = time.time()
    result = await forecast_with_llm(event, context, available_models, cost_tracker, start_time)
    phase2_time = time.time() - phase2_start
    print(f"[AGENT] Phase 2 completed in {phase2_time:.2f}s")
    
    elapsed = time.time() - start_time
    print(f"[AGENT] ========================================")
    print(f"[AGENT] Execution Summary:")
    print(f"[AGENT]   Total time: {elapsed:.2f}s")
    print(f"[AGENT]   Phase 1: {phase1_time:.2f}s" + (" (skipped)" if phase1_time == 0.0 else ""))
    print(f"[AGENT]   Phase 2: {phase2_time:.2f}s")
    print(f"[AGENT]   Time remaining: {EXECUTION_TIMEOUT - elapsed:.2f}s")
    print(f"[AGENT]   Total cost: ${cost_tracker.get_total():.6f}")
    print(f"[AGENT]   Final prediction: {result.get('prediction', 'N/A')}")
    print(f"[AGENT] ========================================")
    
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
