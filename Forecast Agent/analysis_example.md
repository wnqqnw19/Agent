# Example Agent Analysis - example.py

Comprehensive analysis of the reference forecasting agent implementation.

---

## 📋 Overview

**File:** `neurons/miner/agents/example.py`  
**Lines:** 429  
**Purpose:** Reference implementation demonstrating best practices for Numinous forecasting agents  
**Architecture:** Two-phase approach (Research → Forecast)

---

## 🏗️ Architecture & Design

### High-Level Flow

```
agent_main(event_data)
    ↓
run_agent(event)
    ↓
┌─────────────────────────┐
│ Phase 1: Research       │
│ - Check model status    │
│ - Desearch AI search    │
│ - Gather context        │
└─────────────────────────┘
    ↓
┌─────────────────────────┐
│ Phase 2: Forecast       │
│ - Build LLM prompts     │
│ - Try multiple models    │
│ - Parse prediction      │
└─────────────────────────┘
    ↓
Return {event_id, prediction}
```

### Design Patterns

1. **Two-Phase Architecture**
   - Separation of concerns (research vs. forecasting)
   - Allows independent optimization of each phase

2. **Model Availability Checking**
   - Proactive checking before use
   - Prevents wasted time on cold models

3. **Multi-Model Fallback**
   - Tries models in priority order
   - Graceful degradation

4. **Retry with Exponential Backoff**
   - Handles transient failures
   - Optimized for 503 errors

5. **Global Cost Tracking**
   - Monitors API usage
   - Helps stay under $0.02 limit

---

## 📦 Code Structure

### 1. Environment Setup (Lines 9-22)

```python
RUN_ID = os.getenv("RUN_ID")
PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
CHUTES_URL = f"{PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{PROXY_URL}/api/gateway/desearch"
```

**Analysis:**
- ✅ Validates `RUN_ID` (required for gateway)
- ✅ Provides default for `SANDBOX_PROXY_URL`
- ✅ Constructs API URLs correctly
- ⚠️ **Issue:** No validation that `PROXY_URL` is valid

**Best Practice:** Always validate environment variables early

### 2. Constants (Lines 24-41)

```python
MIN_INSTANCES = 5
LLMS = [
    "tngtech/DeepSeek-TNG-R1T2-Chimera",
    "deepseek-ai/DeepSeek-V3.1",
    "zai-org/GLM-4.5",
    "openai/gpt-oss-120b",
]
MAX_RETRIES = 3
BASE_BACKOFF = 1.5
TOTAL_COST = 0.0
```

**Analysis:**
- ✅ Well-organized constants
- ✅ Model priority list (best to fallback)
- ✅ Configurable retry parameters
- ✅ Global cost tracking
- ⚠️ **Note:** `TOTAL_COST` is global - could use class-based approach

**Model Selection Strategy:**
1. **Primary:** DeepSeek-TNG-R1T2-Chimera (671B hybrid, reasoning)
2. **Secondary:** DeepSeek-V3.1 (685B MoE, general-purpose)
3. **Tertiary:** GLM-4.5 (tool-calling specialist)
4. **Fallback:** GPT-OSS-120B (reliable open-source)

### 3. Data Models (Lines 44-60)

```python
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
```

**Analysis:**
- ✅ Uses Pydantic for validation
- ✅ Type-safe data structures
- ✅ Automatic validation on parse
- ✅ Clear field definitions

**Strengths:**
- Catches invalid data early
- Provides clear error messages
- Type hints improve IDE support

### 4. Prompt Engineering (Lines 63-124)

#### Research Prompt (Lines 68-80)

```python
def build_research_prompt(event: AgentData) -> str:
    return f"""Search for recent information to help forecast this event:
"{event.title}"

Focus on:
- Latest news, announcements, or developments
- Historical patterns or precedents
- Expert opinions or market sentiment
- Any relevant data, statistics, or indicators

Event description: {event.description}
Forecast deadline: {event.cutoff.strftime('%Y-%m-%d')}"""
```

**Analysis:**
- ✅ **No dynamic timestamps** (follows caching rules)
- ✅ Clear, structured prompt
- ✅ Includes event context
- ✅ Focused search instructions
- ✅ Uses static date format (YYYY-MM-DD)

**Caching Compliance:** ✅ Compliant - no `datetime.now()` or random data

#### Forecast Prompt (Lines 83-124)

```python
system_prompt = """You are an expert forecaster specializing in probabilistic predictions.
Your task is to estimate the likelihood of binary events (YES/NO outcomes).

Key principles:
- Consider base rates and historical precedents
- Weigh evidence quality and recency
- Account for uncertainty and missing information
- Avoid extreme predictions (0 or 1) unless evidence is overwhelming
- Use the full probability range: 0.0 (impossible) to 1.0 (certain)"""
```

**Analysis:**
- ✅ **Excellent prompt engineering**
- ✅ Clear role definition
- ✅ Specific instructions
- ✅ Encourages calibration (avoid extremes)
- ✅ Structured output format request

**Strengths:**
- Teaches LLM forecasting principles
- Reduces overconfidence
- Encourages thoughtful reasoning

### 5. Helper Functions (Lines 127-198)

#### Model Availability Checking (Lines 132-159)

```python
async def fetch_chutes_active_models(min_instances: int = 5) -> list[ChuteModelStatus]:
    # Fetches status, filters by min_instances
    # Returns list of available models
```

**Analysis:**
- ✅ Proactive availability checking
- ✅ Filters by minimum instances (avoids cold models)
- ✅ Graceful error handling (returns empty list)
- ✅ 10s timeout (reasonable)

**Why `min_instances = 5`?**
- Ensures model has capacity
- Reduces chance of 503 errors
- Balances availability vs. selection

#### Retry Logic (Lines 162-193)

```python
async def retry_with_backoff(func, max_retries: int = MAX_RETRIES):
    # Handles:
    # - TimeoutException (exponential backoff)
    # - 429 Rate Limit (exponential backoff)
    # - Other HTTP errors (no retry)
    # - Unknown errors (no retry)
```

**Analysis:**
- ✅ **Sophisticated retry strategy**
- ✅ Exponential backoff: `1.5^(attempt+1)` seconds
- ✅ Selective retry (only timeouts and 429)
- ✅ Clear error messages
- ✅ Prevents infinite loops

**Backoff Timing:**
- Attempt 1: 1.5² = 2.25s
- Attempt 2: 1.5³ = 3.38s
- Attempt 3: 1.5⁴ = 5.06s

**Total max wait:** ~10.7s for retries

### 6. Phase 1: Research (Lines 200-246)

```python
async def research_event(event: AgentData) -> str:
    # 1. Build research prompt
    # 2. Call Desearch AI with retry
    # 3. Extract context and cost
    # 4. Limit context size (5000 chars)
    # 5. Return context (or empty string on error)
```

**Analysis:**
- ✅ **Robust error handling** (continues on failure)
- ✅ Cost tracking
- ✅ Context size limiting (prevents token bloat)
- ✅ Informative logging
- ✅ Uses retry_with_backoff

**Desearch Configuration:**
- Model: "NOVA" (AI search model)
- Tools: ["web", "reddit", "wikipedia"]
- Count: 10 results
- Timeout: 30s

**Strengths:**
- Never fails completely (returns empty string)
- Tracks costs
- Limits context to prevent issues

**Potential Improvements:**
- Could add date_filter for recency
- Could adjust tools based on event type

### 7. Phase 2: Forecast (Lines 249-368)

#### LLM Call (Lines 263-279)

```python
async def call_llm(model: str, messages: list[dict]) -> tuple[str, float]:
    # Makes POST request to Chutes
    # Returns (content, cost)
```

**Analysis:**
- ✅ Clean, focused function
- ✅ Includes RUN_ID (required)
- ✅ Extracts cost from response
- ✅ 45s timeout (reasonable for LLM)
- ✅ Proper error propagation

#### Response Parsing (Lines 282-299)

```python
def parse_llm_response(response_text: str) -> tuple[float, str]:
    # Looks for "PREDICTION: [number]"
    # Looks for "REASONING: [text]"
    # Falls back to 0.5 if parsing fails
```

**Analysis:**
- ✅ **Robust parsing** (handles various formats)
- ✅ Fallback to 0.5 (safe default)
- ✅ Clips probability to [0.0, 1.0]
- ✅ Extracts reasoning (for debugging)

**Potential Issues:**
- ⚠️ Simple line-by-line parsing (could miss multi-line)
- ⚠️ No regex for number extraction (could fail on "PREDICTION: 0.75 (75%)")

**Improvement Suggestion:**
```python
import re
prediction_match = re.search(r'PREDICTION:\s*([0-9.]+)', response_text, re.IGNORECASE)
if prediction_match:
    prediction = float(prediction_match.group(1))
```

#### Forecast with LLM (Lines 302-368)

**Key Features:**
1. **Model Iteration:** Tries models in priority order
2. **503 Handling:** Special retry logic (2 attempts, 1.5s backoff)
3. **Error Handling:** Switches models on failure
4. **Fallback:** Returns 0.5 if all models fail

**503 Error Strategy:**
```python
# 503 can mean:
# 1. Cold model (no instances) - retry won't help
# 2. Overloaded model - short retry might work

# Solution: 2 quick retries before swapping models
max_503_retries = 2
backoff_503 = 1.5
```

**Analysis:**
- ✅ **Smart 503 handling** (distinguishes cold vs. overloaded)
- ✅ Quick retries (doesn't waste time on cold models)
- ✅ Model swapping (tries next model on failure)
- ✅ Comprehensive error logging
- ✅ Always returns valid prediction

**Flow:**
```
Try Model 1:
  → 503? Retry 2x (1.5s, 2.25s)
  → Still 503? Try Model 2
  → Success? Return prediction
  → Other error? Try Model 2

Try Model 2:
  → Same logic...

All models fail:
  → Return 0.5 (fallback)
```

### 8. Main Agent Function (Lines 371-428)

#### run_agent (Lines 376-411)

```python
async def run_agent(event: AgentData) -> dict:
    # 1. Reset cost tracker
    # 2. Check model availability
    # 3. Phase 1: Research
    # 4. Phase 2: Forecast
    # 5. Log timing and cost
    # 6. Return result
```

**Analysis:**
- ✅ **Well-structured orchestration**
- ✅ Cost tracking
- ✅ Timing measurement
- ✅ Informative logging
- ✅ Clean separation of phases

**Timing:**
- Tracks total execution time
- Helps identify bottlenecks
- Useful for optimization

#### agent_main (Lines 414-428)

```python
def agent_main(event_data: dict) -> dict:
    # Entry point
    # Validates event_data with Pydantic
    # Runs async agent
    # Returns prediction
```

**Analysis:**
- ✅ **Correct signature** (matches required interface)
- ✅ Pydantic validation (catches errors early)
- ✅ Async wrapper (asyncio.run)
- ✅ Logging for debugging
- ✅ Returns correct format

**Return Format:**
```python
{
    "event_id": str,      # Required
    "prediction": float,  # Required (0.0-1.0)
    "reasoning": str      # Optional (for debugging)
}
```

**Note:** The `reasoning` field is extra - not required by interface, but useful for debugging.

---

## ✅ Strengths

### 1. **Robust Error Handling**
- Multiple fallback layers
- Never fails completely
- Always returns valid prediction

### 2. **Model Availability Strategy**
- Proactive checking
- Filters cold models
- Tries multiple models

### 3. **Cost Management**
- Tracks costs throughout
- Helps stay under $0.02 limit
- Logs for monitoring

### 4. **Time Management**
- Reasonable timeouts (10s, 30s, 45s)
- Quick retries for 503
- Total execution likely < 150s

### 5. **Caching Compliance**
- No dynamic timestamps
- No random seeds
- Static prompts

### 6. **Code Quality**
- Well-organized sections
- Clear comments
- Type hints
- Pydantic validation

### 7. **Prompt Engineering**
- Excellent system prompt
- Clear instructions
- Structured output format
- Encourages calibration

---

## ⚠️ Potential Issues & Improvements

### 1. **Global State**

**Issue:**
```python
TOTAL_COST = 0.0  # Global variable
```

**Problem:** Global state can cause issues in edge cases

**Improvement:**
```python
class CostTracker:
    def __init__(self):
        self.total = 0.0
    
    def add(self, cost: float):
        self.total += cost
```

### 2. **Response Parsing**

**Issue:** Simple line-by-line parsing might miss edge cases

**Current:**
```python
if line.startswith("PREDICTION:"):
    prediction = float(line.replace("PREDICTION:", "").strip())
```

**Improvement:**
```python
import re
prediction_match = re.search(
    r'PREDICTION:\s*([0-9.]+)',
    response_text,
    re.IGNORECASE | re.MULTILINE
)
if prediction_match:
    prediction = float(prediction_match.group(1))
```

### 3. **Context Size Limiting**

**Current:** Hard-coded 5000 character limit

**Improvement:**
```python
MAX_CONTEXT_LENGTH = 5000
if len(context) > MAX_CONTEXT_LENGTH:
    # Truncate intelligently (e.g., keep beginning and end)
    context = context[:MAX_CONTEXT_LENGTH//2] + "..." + context[-MAX_CONTEXT_LENGTH//2:]
```

### 4. **Model Selection**

**Current:** Fixed priority list

**Improvement:**
```python
# Could select based on:
# - Event type (from metadata)
# - Model utilization
# - Historical performance
# - Cost constraints
```

### 5. **Timeout Management**

**Current:** No explicit timeout checking

**Improvement:**
```python
import time

start_time = time.time()
TIMEOUT_BUFFER = 10  # seconds
MAX_TIME = 140  # 150s - 10s buffer

def check_time():
    return (time.time() - start_time) < MAX_TIME

# In research_event and forecast_with_llm:
if not check_time():
    return fallback_prediction()
```

### 6. **Error Logging**

**Current:** Uses `print()` statements

**Improvement:**
```python
# Could use structured logging
import logging
logger = logging.getLogger(__name__)
logger.info("Research complete", extra={"cost": cost, "context_length": len(context)})
```

### 7. **Research Strategy**

**Current:** Single Desearch call

**Improvement:**
```python
# Could use multiple searches:
# 1. General web search
# 2. Twitter sentiment
# 3. Reddit discussions
# 4. Academic papers (for technical events)
```

### 8. **Prediction Calibration**

**Current:** LLM handles calibration via prompt

**Improvement:**
```python
# Could add post-processing:
# - Temperature scaling
# - Platt scaling
# - Isotonic regression
# - Ensemble averaging
```

---

## 📊 Performance Characteristics

### Estimated Execution Time

**Phase 1: Research**
- Model status check: ~1-2s
- Desearch call: ~5-15s
- **Total:** ~6-17s

**Phase 2: Forecast**
- Model availability check: ~1-2s (already done)
- LLM call: ~5-20s per model
- Retries: +2-5s if needed
- **Total:** ~5-25s (first model) or ~15-50s (multiple models)

**Total Estimated Time:** ~11-67s

**Well under 150s limit** ✅

### Estimated Cost

**Desearch AI:**
- AI search: ~$0.0001-0.001 per call
- **Estimated:** ~$0.0005

**Chutes AI:**
- LLM inference: ~$0.001-0.01 per call
- **Estimated:** ~$0.005

**Total Estimated Cost:** ~$0.0055

**Well under $0.02 limit** ✅

---

## 🎯 Best Practices Demonstrated

1. ✅ **Environment Variable Validation**
   - Checks RUN_ID early
   - Provides defaults

2. ✅ **Type Safety**
   - Pydantic models
   - Type hints throughout

3. ✅ **Error Handling**
   - Multiple fallback layers
   - Never fails completely

4. ✅ **Retry Logic**
   - Exponential backoff
   - Selective retry (only appropriate errors)

5. ✅ **Cost Tracking**
   - Monitors API usage
   - Logs for debugging

6. ✅ **Caching Compliance**
   - No dynamic timestamps
   - Static prompts

7. ✅ **Model Selection**
   - Availability checking
   - Priority ordering
   - Fallback chain

8. ✅ **Prompt Engineering**
   - Clear instructions
   - Structured output
   - Calibration guidance

---

## 🔍 Code Quality Metrics

- **Lines of Code:** 429
- **Functions:** 9
- **Classes:** 2
- **Complexity:** Medium (well-structured)
- **Testability:** Good (functions are testable)
- **Maintainability:** Excellent (clear organization)

---

## 📝 Summary

### What This Agent Does Well

1. **Robustness:** Multiple fallback layers, never fails
2. **Error Handling:** Comprehensive retry logic
3. **Model Management:** Smart availability checking
4. **Cost Awareness:** Tracks and logs costs
5. **Prompt Engineering:** Excellent forecasting prompts
6. **Code Organization:** Clear structure, good comments

### What Could Be Improved

1. **Global State:** Use class-based approach
2. **Parsing:** More robust regex-based parsing
3. **Timeout Management:** Explicit time checking
4. **Research Strategy:** Multi-source research
5. **Calibration:** Post-processing for better calibration

### Overall Assessment

**Rating: ⭐⭐⭐⭐⭐ (5/5)**

This is an **excellent reference implementation** that demonstrates:
- Best practices for Numinous agents
- Robust error handling
- Smart resource management
- Good prompt engineering
- Production-ready code quality

**Recommended for:**
- Learning how to build agents
- Using as a starting point
- Understanding best practices
- Reference implementation

---

## 🚀 Usage Recommendations

### For Beginners
1. Study the structure
2. Understand the two-phase approach
3. Learn the error handling patterns
4. Adapt prompts for your use case

### For Advanced Users
1. Use as foundation
2. Add specialized research strategies
3. Implement multi-model ensemble
4. Add domain-specific logic
5. Optimize for your target events

### For Production
1. Add timeout management
2. Improve parsing robustness
3. Add structured logging
4. Implement cost optimization
5. Add prediction calibration

---

**Analysis Date:** 2025-01-27  
**Agent Version:** Reference implementation  
**Code Quality:** Production-ready  
**Recommended:** ✅ Yes, excellent starting point

