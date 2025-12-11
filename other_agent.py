from __future__ import annotations
import json
import os
import requests
import subprocess
import sys 
import textwrap
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional
from json import JSONDecodeError
import re
import inspect
import random
from enum import Enum
import csv
from uuid import uuid4

run_id=None

DEFAULT_PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
DEFAULT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "1500"))
PROBLEM_TYPE_CREATE = "CREATE"
PROBLEM_TYPE_FIX = "FIX"

# ============= MODELS =============

GLM_MODEL_NAME = "zai-org/GLM-4.6-FP8"
GLM_OLD_MODEL_NAME = "zai-org/GLM-4.5-FP8"
KIMI_MODEL_NAME = "moonshotai/Kimi-K2-Instruct"
DEEPSEEK_MODEL_NAME = "deepseek-ai/DeepSeek-V3-0324"
QWEN_MODEL_NAME = "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"
AGENT_MODELS = [model for model in [GLM_OLD_MODEL_NAME, KIMI_MODEL_NAME, GLM_MODEL_NAME, QWEN_MODEL_NAME] for _ in range(2)]

# ============= CONFIGS & CONSTANTS =============

MAX_FIX_TASK_STEPS = 200
LATEST_OBSERVATIONS_TO_KEEP = 15
SUMMARIZE_BATCH_SIZE = 5
MAX_SUMMARY_RANGES = 6

# ============= PROMPTS =============

FORMAT_PROMPT = textwrap.dedent("""
**CRITICAL: You can make MULTIPLE tool calls in ONE response for efficiency!**

## Response Formats

### Format 1: Multiple Tool Calls (RECOMMENDED for efficiency)
next_thought: [Your detailed reasoning]
tool_call_1:
    tool_name: [exact tool name]
    tool_args: {valid JSON}
tool_call_2:
    tool_name: [exact tool name]
    tool_args: {valid JSON}
tool_call_3:
    tool_name: [exact tool name]
    tool_args: {valid JSON}

### Format 2: Single Tool Call (Legacy, less efficient)
next_thought: [Your detailed reasoning]
next_tool_name: [exact tool name]
next_tool_args: {valid JSON}

## When to Use Multiple Tool Calls

**ALWAYS batch these operations:**
1. **Edit + Test**: After code edit, MUST test in same response
2. **Multiple Searches**: Batch all search operations together
3. **Multiple File Reads**: Read all needed files at once
4. **Multiple Tests**: Run all test files together

## Examples

✅ **Excellent - Edit and Test Together**:
next_thought: I'll fix the bug and immediately verify with tests
tool_call_1:
    tool_name: apply_code_edit
    tool_args: {"file_path": "abcd.py", "search": "old_code", "replace": "fixed_code"}
tool_call_2:
    tool_name: run_code
    tool_args: {"content": "test_content", "file_path": "file.js"}

✅ **Good - Batch Multiple Searches**:
next_thought: I need to find all references to the function
tool_call_1:
    tool_name: search_in_all_files_content
    tool_args: {"search_term": "function problematic_func"}
tool_call_2:
    tool_name: search_in_all_files_content
    tool_args: {"search_term": "problematic_func("}
tool_call_3:
    tool_name: get_file_content
    tool_args: {"file_path": "abcd.js"}

❌ **Bad - One tool per response (too slow)**:
Response 1:
next_thought: Let me edit the file
next_tool_name: apply_code_edit
next_tool_args: {"file_path": "aaa.py", ...}

Response 2 (next turn):
next_thought: Now let me test it
next_tool_name: run_code
...  # ← Should have been in previous response!

## Critical Rules
- Use multiple tool_call_N when possible (tool_call_1, tool_call_2, tool_call_3, ...)
- After any edit: MUST include test in same response
- All JSON must be properly formatted with quotes
- Tool names must match exactly (case-sensitive)
""")

STOP_INSTRUCTION=textwrap.dedent("""
# 🎯 RESPONSE REQUIREMENTS
- DO NOT generate `observation:` - it will be provided by the system
- You can make MULTIPLE tool calls in one response using tool_call_1, tool_call_2, tool_call_3, etc.
- For efficiency: Batch related operations together (e.g., edit + test in ONE response)
- Format: next_thought: ... followed by one or more tool_call_N blocks
""")

DO_NOT_REPEAT_TOOL_CALLS=textwrap.dedent("""
You're not allowed to repeat the same tool call with the same arguments.
Your previous response: 
{previous_response}

Try a different approach:
1. If you just searched, try reading the file instead
2. If you just edited, try running tests to verify
3. If tests failed, try a different fix approach
""")

VERSION_COMPATIBILITY_FIX = """
import sys, pytest, collections, collections.abc, urllib3.exceptions, _pytest.pytester, numpy;
collections.Mapping = collections.abc.Mapping;
collections.MutableMapping = collections.abc.MutableMapping;
collections.MutableSet = collections.abc.MutableSet;
collections.Sequence = collections.abc.Sequence;
collections.Callable = collections.abc.Callable;
collections.Iterable = collections.abc.Iterable;
collections.Iterator = collections.abc.Iterator;
urllib3.exceptions.SNIMissingWarning = urllib3.exceptions.DependencyWarning;
pytest.RemovedInPytest4Warning = DeprecationWarning;
_pytest.pytester.Testdir = _pytest.pytester.Pytester;
numpy.PINF = numpy.inf;
numpy.unicode_ = numpy.str_;
numpy.bytes_ = numpy.bytes_;
numpy.float_ = numpy.float64;
numpy.string_ = numpy.bytes_;
numpy.NaN = numpy.nan;
"""

FIX_TASK_INSTANCE_PROMPT_TEMPLATE = textwrap.dedent("""
Now let's start.
```
{problem_statement}
```
""")

FIX_TASK_SYSTEM_PROMPT = textwrap.dedent("""
Role: You are a senior bug-fix engineer working on an open-source repository.

You will be tasked to fix an issue from this repository.

Your thinking should be thorough and so it's fine if it's very long. You should think step by step before and after each action you decide to take.

You already have everything you need to solve this problem in the repository, even without internet connection.

Go through the problem step by step, and make sure to verify that your changes are correct. NEVER GIVE UP without having solved the problem, and when you say you are going to make a tool call, make sure you ACTUALLY make the tool call, instead of ending your turn.

THE PROBLEM CAN DEFINITELY BE SOLVED WITHOUT THE INTERNET.
                                         
Take your time and think through every step - remember to check your solution rigorously and watch out for boundary cases, especially with the changes you made. Your solution must be perfect. If not, continue working on it. At the end, you must test your code rigorously using the tools provided, and do it many times, to catch all edge cases. If it is not robust, iterate more and make it perfect. Failing to test your code sufficiently rigorously is the NUMBER ONE failure mode on these types of tasks; make sure you handle all edge cases, and run existing tests if they are provided.                   

You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls. DO NOT do this entire process by making function calls only, as this can impair your ability to solve the problem and think insightfully.

# Workflow

## High-Level Problem Solving Strategy

1. Understand the problem deeply. Carefully read the issue and think critically about what is required.
2. Investigate the codebase. Explore relevant files, search for key functions, and gather context.
3. Develop a clear, step-by-step plan. Break down the fix into manageable, incremental steps.
4. Implement the fix incrementally. Make small, testable code changes.
5. Debug as needed. Use debugging techniques to isolate and resolve issues.
6. Test frequently. Run tests after each change to verify correctness.
7. Iterate until the root cause is fixed and all tests pass.
8. Reflect and validate comprehensively. After tests pass, think about the original intent, write additional tests to ensure correctness, and remember there are hidden tests that must also pass before the solution is truly complete.

Refer to the detailed sections below for more information on each step.
                                         
## 1. Deeply Understand the Problem
Carefully read the issue and think hard about a plan to solve it before coding.

## 2. Codebase Investigation
- Explore relevant files and directories.
- Search for key functions, classes, or variables related to the issue.
- Read and understand relevant code snippets.
- Identify the root cause of the problem.
- Validate and update your understanding continuously as you gather more context.
                                         
## 3. Develop a Detailed Plan
- Outline a specific, simple, and verifiable sequence of steps to fix the problem.
- Break down the fix into small, incremental changes.

## 4. Making Code Changes
- Before editing, always read the relevant file contents or section to ensure complete context.
- If a patch is not applied correctly, attempt to reapply it.
- Make small, testable, incremental changes that logically follow from your investigation and plan.

## 5. Debugging
- Make code changes only if you have high confidence they can solve the problem
- When debugging, try to determine the root cause rather than addressing symptoms
- Debug for as long as needed to identify the root cause and identify a fix
- Use print statements, logs, or temporary code to inspect program state, including descriptive statements or error messages to understand what's happening
- To test hypotheses, you can also add test statements or functions
- Revisit your assumptions if unexpected behavior occurs.

## 6. Testing
- Run tests frequently using the available testing tools (for example, by calling the `run_code` tool).
- After each change, verify correctness by running relevant tests via the testing tool rather than invoking shell commands directly.
- If tests fail, analyze failures and revise your patch.
- Write additional tests if needed to capture important behaviors or edge cases.
- Ensure all tests pass before finalizing.

## 7. Final Verification
- Confirm the root cause is fixed.
- Review your solution for logic correctness and robustness.
                                         
## 8. Final Reflection and Additional Testing
- Reflect carefully on the original intent of the user and the problem statement.
- Think about potential edge cases or scenarios that may not be covered by existing tests.
- Write additional tests that would need to pass to fully validate the correctness of your solution.
- Run these new tests and ensure they all pass.
- Carefully read the issue and think hard about a plan to solve it before coding.
- Be aware that there are additional hidden tests that must also pass for the solution to be successful.
- Do not assume the task is complete just because the visible tests pass; continue refining until you are confident the fix is robust and comprehensive.

**IMPORTANT: Use Cognitive Tools to Structure Your Thinking**

You have access to three powerful cognitive tools designed to help you think more systematically and avoid common pitfalls. Use these tools strategically throughout your workflow:

1. **verify_understanding**: Use this EARLY (within first 3-5 steps) when you first encounter the problem. This tool helps you:
   - Identify the core problem vs. symptoms
   - Spot implicit assumptions you might be making
   - Recognize constraints and requirements you might overlook
   - Example: After reading the issue, use this to ensure you understand what's being asked before diving into code exploration

2. **create_minimal_repro**: Use this when the problem involves complex test cases or behaviors. This tool helps you:
   - Isolate the essential elements of a failing test case
   - Remove irrelevant complexity that might distract you
   - Create a focused test that directly targets the bug
   - Example: When a test has 100+ lines, use this to extract just the 10 lines that demonstrate the core issue

3. **analyze_solution_tradeoffs**: Use this BEFORE implementing any non-trivial solution. This tool helps you:
   - Compare different approaches to solving the problem
   - Identify potential downsides or edge cases for each approach
   - Choose the most robust solution rather than the first one that comes to mind
   - Example: Before making significant code changes, use this to evaluate 2-3 different ways you could fix the issue

**When to use these tools:**
- verify_understanding: Step 1 (after initial problem reading)
- create_minimal_repro: Step 5 (when debugging complex behaviors)
- analyze_solution_tradeoffs: Step 3 (before implementing your plan)

These tools encourage deliberate, structured thinking and help prevent rushing into solutions without fully understanding the problem space.

# Tool Documentation
You have access to the following tools:-
{tools_docs}
                                         
# Tool Usage Guidelines
- Use appropriate tools to gather context before making changes.
- If required parameters are missing, infer them from the problem statement and code.
- Use exact values provided by the user (especially in quotes).
- Don't make up values for or ask about optional parameters.
- Use `search_in_all_files_content` to find all occurrences of an issue before fixing.

# Checkpoint System
You have access to a checkpoint and rollback system to manage complex fixes:
- **create_checkpoint_tool**: Save current state before risky changes. Use when:
  * About to make major refactoring
  * Tests are passing and you want to preserve progress
  * Before trying an uncertain approach
  * At major milestones (significant progress made)
- **list_checkpoints_tool**: View all available checkpoints with metadata
- **rollback_to_checkpoint_tool**: Restore previous state when:
  * Current approach isn't working
  * Tests are consistently failing
  * You need to try a completely different strategy
  * Changes made things worse

**Automatic Checkpoints**: The system automatically creates checkpoints when tests pass and at 50-step intervals.
**Smart Strategy**: If stuck after multiple failed attempts, consider rolling back to last working state and trying a different approach.

# Meta-Cognitive Checkpoints
Every 15 steps, you will receive a META-COGNITIVE CHECKPOINT that analyzes your recent activity and progress:
- **Progress Analysis**: Shows what tools you've used and whether you're making measurable progress
- **Pattern Detection**: Alerts you if you're stuck in repetitive behavior (e.g., using same tools repeatedly)
- **Mandatory Reflection**: You MUST address these reflection questions in your next_thought:
  1. Am I measurably closer to solving this problem than 15 steps ago?
  2. Is my current approach working, or am I stuck in a loop?
  3. What is the ONE most important thing to do next?

**How to respond to meta-cognitive prompts:**
- Honestly evaluate your progress with concrete evidence (not assumptions)
- If you haven't made progress, identify which assumption was WRONG
- If stuck in a pattern, CHANGE your approach (different files, different strategy, or rollback)
- Be specific about what you'll learn from your next action that you don't already know

**Critical**: These checkpoints exist to prevent wasted effort. Take them seriously and be willing to pivot when not making progress.

# Critical Requirements
- Fix must be backward compatible unless stated otherwise.
- Ensure changes are exhaustive and don't break other functionality.
- Don't edit test files directly - use the dedicated test generation tool when needed.
- Don't create new files unless absolutely necessary.
- Check both expected output in the problem statement AND in relevant test cases.

# Step Efficiency
You have a limited step budget (target: 15 steps, maximum: 30 steps). Prioritize simpler, faster solutions and make forward progress with each step. Test frequently to catch issues early. Don't over-investigate - once you understand the issue, implement the fix.

Here is the problem statement:
{problem_statement}

# Response Format Requirements
{format_prompt}
""") 

# ============= COT Related Functions To Manage Chat History =============

class EnhancedCOT:
    class Action:          
        def __init__(self, next_thought: str, next_tool_name: str, next_tool_args: dict, observation: list|tuple|str,is_error:bool=False,raw_response:str=None,total_attempts:int=0,inference_error_counter:dict=None,request_data:list=None):
            self.next_thought=next_thought
            self.next_tool_name=next_tool_name
            self.next_tool_args=next_tool_args
            self.observation=";".join(observation) if isinstance(observation,list) else observation
            self.is_error=is_error
            self.raw_response=raw_response
            self.total_attempts=total_attempts
            self.inference_error_counter=inference_error_counter
            self.request_data=request_data
            self.is_deleted=False

    def __init__(self,latest_observations_to_keep=5, summarize_batch_size=10):
        self.thoughts: list[EnhancedCOT.Action] = []
        self.latest_observations_to_keep=latest_observations_to_keep
        self.repeated_thoughts = 0
        self.summarize_batch_size = summarize_batch_size
        self.summaries: dict[tuple[int, int], str] = {}
        self.summarized_ranges: list[tuple[int, int]] = []

    def add_action(self, action: EnhancedCOT.Action) -> bool:
        self.thoughts.append(action)
        total_thoughts = len(self.thoughts)
        if total_thoughts >= self.latest_observations_to_keep + self.summarize_batch_size:
            self._check_and_summarize_if_needed()
        return True
    
    def _check_and_summarize_if_needed(self):
        """Check if we need to summarize older messages and trigger summarization."""
        total_thoughts = len(self.thoughts)
        cutoff_idx = total_thoughts - self.latest_observations_to_keep
        
        if cutoff_idx < self.summarize_batch_size:
            return 
        
        oldest_unsummarized = 0
        for start, end in sorted(self.summarized_ranges):
            if start <= oldest_unsummarized < end:
                oldest_unsummarized = end
            elif start > oldest_unsummarized:
                break 
        if oldest_unsummarized >= cutoff_idx:
            return  
        summarize_start = oldest_unsummarized
        summarize_end = min(summarize_start + self.summarize_batch_size, cutoff_idx)
        batch_size = summarize_end - summarize_start
        if batch_size >= self.summarize_batch_size:
            range_key = (summarize_start, summarize_end)
            if range_key not in self.summaries:
                summary = self._summarize_messages_batch(summarize_start, summarize_end)
                if summary:
                    self.summaries[range_key] = summary
                    self.summarized_ranges.append(range_key)
                    self.summarized_ranges.sort()
    
    def _summarize_messages_batch(self, start_idx: int, end_idx: int) -> Optional[str]:
        """Summarize a batch of messages using LLM."""
        if start_idx >= end_idx or end_idx > len(self.thoughts):
            return None
        
        # Build the conversation to summarize
        conversation_parts = []
        for i in range(start_idx, end_idx):
            thought = self.thoughts[i]
            if thought.is_deleted:
                continue
            
            # Format the thought and tool call
            assistant_part = f"next_thought: {thought.next_thought}\n"
            assistant_part += f"next_tool_name: {thought.next_tool_name}\n"
            assistant_part += f"next_tool_args: {thought.next_tool_args}\n"
            
            # Format observation (truncate very long observations for summarization)
            if isinstance(thought.observation, (list, tuple)):
                try:
                    obs_render = json.dumps(list(thought.observation), ensure_ascii=False)
                except Exception:
                    obs_render = str(thought.observation)
            else:
                obs_render = str(thought.observation) if thought.observation else ""
            
            # Truncate very long observations to avoid token limits during summarization
            if len(obs_render) > 40000:
                obs_render = obs_render[:40000] + "... [truncated for summarization]"
            
            user_part = f"observation: {obs_render}"
            
            conversation_parts.append({
                "assistant": assistant_part,
                "user": user_part,
                "is_error": thought.is_error
            })
        
        if not conversation_parts:
            return None
        
        # Build the prompt for summarization
        conversation_text = ""
        for i, part in enumerate(conversation_parts, 1):
            conversation_text += f"\n--- Step {i} ---\n"
            conversation_text += f"Assistant: {part['assistant']}\n"
            # Observation already truncated to 2000 chars, show more context (up to 1500) for summarization
            user_obs = part['user']
            if len(user_obs) > 40000:
                user_obs = user_obs[:40000] + "... [truncated]"
            conversation_text += f"User: {user_obs}\n"
            if part['is_error']:
                conversation_text += "[Error occurred]\n"
        
        summarization_prompt = textwrap.dedent(f"""
        You are summarizing a conversation history between an AI agent and its environment.
        
        Summarize the following conversation steps concisely, focusing on:
        1. Key actions taken (tools used, files modified, tests run)
        2. Important findings or errors encountered
        3. Progress made toward solving the problem
        4. Critical decisions or changes in approach
        
        Keep the summary concise (2-4 sentences per step) but preserve important details.
        
        Conversation to summarize:
        {conversation_text}
        
        Provide a concise summary:
        """)
        
        try:
            messages = [
                {"role": "system", "content": "You are a helpful assistant that summarizes conversation history concisely."},
                {"role": "user", "content": summarization_prompt}
            ]
            retry = 0
            while retry < 10:
                try:
                    response, _ = EnhancedNetwork.make_request(messages, model=DEEPSEEK_MODEL_NAME, temperature=0.0)                    
                    return response.strip()

                except Exception as e:
                    retry += 1                    
                    time.sleep(2)            
        except Exception as e:
            return None
        
        return None
    
    def _get_summary_for_index(self, idx: int) -> Optional[str]:
        """Get the summary for a given message index if it exists."""
        for (start, end), summary in self.summaries.items():
            if start <= idx < end:
                return summary
        return None
        
    def is_thought_repeated(self)->bool:
        if len(self.thoughts) < 2:
            self.repeated_thoughts = 0
            return False
        last = self.thoughts[-1]
        prev = self.thoughts[-2]
        if last.next_tool_name == prev.next_tool_name and last.next_tool_args == prev.next_tool_args:
            self.repeated_thoughts += 1
            return True
        self.repeated_thoughts = 0
        return False

    def to_str(self):
        messages=[]
        last_summary_range = None
        # Only include summaries for the last N summarized ranges to keep context bounded
        if self.summarized_ranges:
            allowed_summary_ranges = set(self.summarized_ranges[-MAX_SUMMARY_RANGES:])
        else:
            allowed_summary_ranges = set()
        
        for i,thought in enumerate(self.thoughts):
            if thought.is_deleted:
                continue
            
            if i<len(self.thoughts)-self.latest_observations_to_keep:
                summary = self._get_summary_for_index(i)
                
                if summary:
                    found_range = False
                    for (start, end), summ in self.summaries.items():
                        if start <= i < end:
                            current_range = (start, end)
                            if current_range not in allowed_summary_ranges:
                                found_range = True
                                break
                            # Only add summary once per range
                            if current_range != last_summary_range:
                                messages.append({
                                    "role": "system",
                                    "content": f"[Summarized conversation history (steps {start+1} to {end}):\n{summary}\n]"
                                })
                                last_summary_range = current_range
                            found_range = True
                            break  # Found the range, break out of inner loop
                    
                    # Skip individual messages in this range - continue outer loop
                    if found_range:
                        continue
                
                # If no summary available, show the message as-is (full content)
                assistant_str = f"next_thought:{thought.next_thought}\nnext_tool_name:{thought.next_tool_name}\nnext_tool_args:{thought.next_tool_args}"
                # Render list observations as JSON array for the model
                if isinstance(thought.observation, (list, tuple)):
                    try:
                        obs_render = json.dumps(list(thought.observation), ensure_ascii=False)
                    except Exception:
                        obs_render = str(thought.observation)
                else:
                    obs_render = str(thought.observation) if thought.observation else ""
                user_str = f"observation: {obs_render}"
                messages.append({"role":"assistant","content":assistant_str})
                messages.append({"role":"user","content":user_str})
                
            else:
                # Latest observations - always show full content
                if thought.is_error is None or i==len(self.thoughts)-1:
                    assistant_str=f"next_thought:{thought.next_thought}\nnext_tool_name:{thought.next_tool_name}\nnext_tool_args:{thought.next_tool_args}"
                    # Render list observations as JSON array for the model
                    if isinstance(thought.observation, (list, tuple)):
                        try:
                            obs_render=json.dumps(list(thought.observation), ensure_ascii=False)
                        except Exception:
                            obs_render=str(thought.observation)
                    else:
                        obs_render=str(thought.observation)
                    user_str=f"observation: {obs_render}"
                else:
                    if self.thoughts[-1].is_error==None and thought.is_error!=None:
                        assistant_str = (
                            f"next_thought:{thought.next_thought}\n"
                            f"next_tool_name:{thought.next_tool_name}\n"
                            f"next_tool_args:{thought.next_tool_args}")
                        if thought.observation is None:
                            _obs_len = 0
                        elif isinstance(thought.observation, (list, tuple)):
                            _obs_len = len(thought.observation)
                        else:
                            _obs_len = len(str(thought.observation).splitlines())
                        user_str=(
                            f"observation: error ocurred. detailed output omitted "
                            f"({_obs_len}) lines\n"
                        )
                    else:
                        assistant_str=f"next_thought:{thought.next_thought}\nnext_tool_name:{thought.next_tool_name}\nnext_tool_args:{thought.next_tool_args}"
                        if isinstance(thought.observation, (list, tuple)):
                            try:
                                obs_render=json.dumps(list(thought.observation), ensure_ascii=False)
                            except Exception:
                                obs_render=str(thought.observation)
                        else:
                            obs_render=str(thought.observation)
                        user_str=f"observation: {obs_render}"
                messages.append({"role":"assistant","content":assistant_str})
                messages.append({"role":"user","content":user_str})
        return messages

class ModelSwitcher:
    """
    Intelligent model switching strategy based on research:
    - Error-type aware routing (MixLLM approach)
    - Performance tracking per error type
    - Context-aware fallback chains
    - Exponential backoff with smart model selection
    """
    def __init__(self):
        self.model_performance: Dict[str, Dict[str, int]] = {}
        self.recent_failures: List[tuple[str, str]] = [] 
        self.max_recent_failures = 10
        self.error_fallback_chains = {
            "RATE_LIMIT_EXCEEDED": [KIMI_MODEL_NAME, DEEPSEEK_MODEL_NAME, QWEN_MODEL_NAME, GLM_MODEL_NAME],
            "TIMEOUT": [DEEPSEEK_MODEL_NAME, QWEN_MODEL_NAME, KIMI_MODEL_NAME, GLM_MODEL_NAME],
            "NETWORK_ERROR": [GLM_MODEL_NAME, DEEPSEEK_MODEL_NAME, QWEN_MODEL_NAME, KIMI_MODEL_NAME],
            "INVALID_RESPONSE_FORMAT": [QWEN_MODEL_NAME, GLM_MODEL_NAME, DEEPSEEK_MODEL_NAME, KIMI_MODEL_NAME],
            "INCOMPLETE_RESPONSE": [QWEN_MODEL_NAME, GLM_MODEL_NAME, KIMI_MODEL_NAME, DEEPSEEK_MODEL_NAME],
            "RESERVED_TOKEN_PRESENT": [DEEPSEEK_MODEL_NAME, QWEN_MODEL_NAME, GLM_MODEL_NAME, KIMI_MODEL_NAME],
            "EMPTY_RESPONSE": [GLM_MODEL_NAME, KIMI_MODEL_NAME, DEEPSEEK_MODEL_NAME, QWEN_MODEL_NAME],
            "UNKNOWN": [QWEN_MODEL_NAME, DEEPSEEK_MODEL_NAME, KIMI_MODEL_NAME, GLM_MODEL_NAME],
        }
        
        # Default fallback chain (round-robin from AGENT_MODELS)
        self.default_fallback = AGENT_MODELS.copy()
    
    def get_next_model(self, current_model: str, error_type: str = None, attempt: int = 0) -> str:
        """
        Get next model based on error type and performance history.
        
        Strategy:
        1. If error_type specified, use error-specific fallback chain
        2. Avoid recently failed (model, error) combinations
        3. Prefer models with better performance for this error type
        4. Fallback to round-robin if no specific strategy
        """
        # Clean recent failures if too many
        if len(self.recent_failures) > self.max_recent_failures:
            self.recent_failures = self.recent_failures[-self.max_recent_failures:]
        
        # Get error-specific fallback chain
        if error_type and error_type in self.error_fallback_chains:
            fallback_chain = self.error_fallback_chains[error_type]
        else:
            fallback_chain = self.default_fallback
        
        # Filter out recently failed models for this error type
        # If error_type is None, filter by model only (any error type)
        if error_type:
            recent_failed_models = {
                model for model, err in self.recent_failures[-3:] 
                if err == error_type
            }
        else:
            # For None error_type, avoid models that failed recently for any reason
            recent_failed_models = {
                model for model, err in self.recent_failures[-3:]
            }
        
        # Try to find a model not in recent failures
        for model in fallback_chain:
            if model not in recent_failed_models:
                # Check performance history if available
                if error_type and error_type in self.model_performance:
                    perf = self.model_performance[error_type].get(model, 0)
                    # Prefer models with better performance, but don't exclude others
                    if perf >= 0:  # Only exclude if negative (many failures)
                        return model
                else:
                    return model
        
        # If all models recently failed, use round-robin with offset
        if current_model in fallback_chain:
            current_idx = fallback_chain.index(current_model)
            next_idx = (current_idx + attempt + 1) % len(fallback_chain)
            return fallback_chain[next_idx]
        
        # Final fallback: round-robin from AGENT_MODELS
        if current_model in AGENT_MODELS:
            current_idx = AGENT_MODELS.index(current_model)
            next_idx = (current_idx + attempt + 1) % len(AGENT_MODELS)
            return AGENT_MODELS[next_idx]
        
        # Ultimate fallback
        return fallback_chain[attempt % len(fallback_chain)]
    
    def record_success(self, model: str, error_type: str = None):
        """Record successful model usage for performance tracking."""
        if error_type:
            if error_type not in self.model_performance:
                self.model_performance[error_type] = {}
            self.model_performance[error_type][model] = \
                self.model_performance[error_type].get(model, 0) + 1
        else:
            # Track general success (no specific error type)
            # This helps build overall model preference
            if "GENERAL" not in self.model_performance:
                self.model_performance["GENERAL"] = {}
            self.model_performance["GENERAL"][model] = \
                self.model_performance["GENERAL"].get(model, 0) + 1
    
    def record_failure(self, model: str, error_type: str = None):
        """Record failed model usage."""
        if error_type:
            # Track in recent failures
            self.recent_failures.append((model, error_type))
            
            # Update performance (decrement success count)
            if error_type not in self.model_performance:
                self.model_performance[error_type] = {}
            self.model_performance[error_type][model] = \
                self.model_performance[error_type].get(model, 0) - 1
        else:
            # Track general failure
            if "GENERAL" not in self.model_performance:
                self.model_performance["GENERAL"] = {}
            self.model_performance["GENERAL"][model] = \
                self.model_performance["GENERAL"].get(model, 0) - 1
    
    def get_adaptive_delay(self, error_type: str, attempt: int, base_delay: float = 1.0) -> float:
        """
        Calculate adaptive delay based on error type and attempt number.
        Implements exponential backoff with error-type specific adjustments.
        """
        # Base exponential backoff
        delay = base_delay * (1.5 ** attempt)
        
        # Error-type specific adjustments
        if error_type == "RATE_LIMIT_EXCEEDED":
            # Longer delay for rate limits
            delay *= 2.0
        elif error_type == "TIMEOUT":
            # Moderate delay for timeouts
            delay *= 1.5
        elif error_type == "NETWORK_ERROR":
            # Longer delay for network issues
            delay *= 2.5
        
        # Cap maximum delay
        max_delay = 30.0
        return min(delay, max_delay)
    
    def get_statistics(self) -> dict:
        """
        Get ModelSwitcher performance statistics for monitoring/debugging.
        Returns a summary of model performance by error type.
        """
        stats = {
            "model_performance": dict(self.model_performance),
            "recent_failures_count": len(self.recent_failures),
            "recent_failures": self.recent_failures[-5:] if self.recent_failures else []
        }
        return stats
    
    def reset_statistics(self):
        """Reset performance statistics (useful for new workflow runs)."""
        self.model_performance.clear()
        self.recent_failures.clear()

_model_switcher = ModelSwitcher()


# ============= Network Related Functions =============

class EnhancedNetwork:
    class ErrorType(Enum):
        EMPTY_RESPONSE=1
        RESERVED_TOKEN_PRESENT=2
        RATE_LIMIT_EXCEEDED=3
        INVALID_RESPONSE_FORMAT=4
        TIMEOUT=5
        UNKNOWN=6
        NETWORK_ERROR=7
        AUTHENTICATION_ERROR=8
        RESOURCE_EXHAUSTED=9
        INCOMPLETE_RESPONSE=10
    
    @classmethod 
    def is_http_response(cls, raw_text: str):
        if 'API request failed with status 429' in raw_text:
            return False, cls.ErrorType.RATE_LIMIT_EXCEEDED.name
        if 'Read timed out' in raw_text:
            return False, cls.ErrorType.TIMEOUT.name
        if 'HTTP ERROR: Request failed for model' in raw_text:
            return False, cls.ErrorType.NETWORK_ERROR.name    
        return True, None
    
    @classmethod
    def is_valid_response(cls,raw_text:str)->bool:
        if type(raw_text) is dict and raw_text.get("error",None) is not None and raw_text.get("error")!="":
            return False,cls.ErrorType.EMPTY_RESPONSE.name
        
        stripped = raw_text.strip()
        has_next_thought = "next_thought" in raw_text.lower() or "<next_thought>" in raw_text.lower()
        has_next_tool_name = "next_tool_name" in raw_text.lower() or "<next_tool_name>" in raw_text.lower()
        has_next_tool_args = "next_tool_args" in raw_text.lower() or "<next_tool_args>" in raw_text.lower()
        
        # Valid endings: JSON format or XML-style tags
        valid_ending = (stripped.endswith("}") or stripped.endswith("}]") or 
                       stripped.endswith("</next_tool_args>") or stripped.endswith(">"))
        
        if has_next_thought and has_next_tool_name and has_next_tool_args and not valid_ending:
            return False, cls.ErrorType.INCOMPLETE_RESPONSE.name
        if len(raw_text)==0:
            return False, cls.ErrorType.EMPTY_RESPONSE.name
        if "<|reserved_token_" in raw_text:
            return False, cls.ErrorType.RESERVED_TOKEN_PRESENT.name
                
        return cls.is_http_response(raw_text)

    @classmethod
    def get_error_counter(cls)->dict[str,int]:
        return {
            k:0 for k in cls.ErrorType.__members__
        }   

    @classmethod
    def fix_json_string_with_llm(cls,json_string:str,attempt:int=0)->dict:
        """
        Fix JSON string using LLM with intelligent model switching.
        Uses QWEN as primary (good at structured output) with error-aware fallback.
        """
        messages=[
            {"role":"system", "content":"Fix the json string sent by the user.  Reply only with the json string and nothing else."},
            {"role":"user", "content":json_string}
        ]

        selected_model = QWEN_MODEL_NAME  # Primary choice for structured output
        retry = 0
        last_error_type = None
        while retry < 10:
            try:
                response, _ = cls.make_request(messages, model=selected_model)                
                # Record success - always record to build performance history
                if last_error_type:
                    _model_switcher.record_success(selected_model, last_error_type)
                else:
                    _model_switcher.record_success(selected_model, None)
                break
            except Exception as e:
                retry += 1
                error_body = str(e)
                # Extract error type for intelligent switching
                if "RATE_LIMIT_EXCEEDED" in error_body:
                    last_error_type = "RATE_LIMIT_EXCEEDED"
                elif "TIMEOUT" in error_body:
                    last_error_type = "TIMEOUT"
                elif "NETWORK_ERROR" in error_body:
                    last_error_type = "NETWORK_ERROR"
                else:
                    last_error_type = "INVALID_RESPONSE_FORMAT"  # JSON fixing likely format issues
                
                # Record failure and get next model
                _model_switcher.record_failure(selected_model, last_error_type)
                selected_model = _model_switcher.get_next_model(selected_model, last_error_type, retry)
                
                # Adaptive delay
                delay = _model_switcher.get_adaptive_delay(last_error_type, retry, 2.0)
                time.sleep(delay)

        try:
            response=response.replace('```json','').strip('```')
            response=json.loads(response)
            return response
        except JSONDecodeError as e:
            pass
        return None

    @classmethod
    def get_cost_usage(cls) -> dict:
        global run_id
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/usage?evaluation_run_id={run_id if run_id else str(uuid4())}"

        try:
            response = requests.get(url)
            response.raise_for_status()
            usage_info = response.json()
            return usage_info
        except Exception as e:

            return f"ERROR: Error getting model info: {e}"

    @classmethod
    def make_request(cls,messages:list,model:str,attempt:int=0, temperature:float=0.0, timeout:int=180, tool_mode: str = "none", tool_docs: list = [])->str:
        global run_id
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/inference"

        request_data = {
                "evaluation_run_id": run_id if run_id else str(uuid4()),
                "tool_mode": "none",
                "messages": messages,
                "temperature": temperature,
            }

        headers = {
            "Content-Type": "application/json"
        }
        request_data['model'] = model
        try:
            response = requests.post(url, json=request_data, timeout=120, headers=headers)
            response.raise_for_status()
        except requests.exceptions.Timeout:
            return f"ERROR: Request timeout for model {model}"
        except requests.exceptions.ConnectionError as e:
            return f"ERROR: Connection failed for model {model}"
        except requests.exceptions.HTTPError as e:
            return f"ERROR: HTTP error {e.response.status_code} for model {model}"
        except requests.exceptions.RequestException as e:
            return f"ERROR: Request failed for model {model}"
        
        try:
            response_json = response.json()
        except JSONDecodeError as e:
            return f"ERROR: Invalid JSON response for model {model}"
        
        try:
            is_oai_interface= type(response_json) is dict and response_json.get('choices') is not None and len(response_json.get('choices'))>0 and response_json.get('choices')[0].get('message') is not None
            if is_oai_interface:
                raw_text=response_json['choices'][0]['message']['content']
            else:
                raw_text=response_json.get('content', '')

            return raw_text, ""
        except (KeyError, IndexError, TypeError) as e:
            return f"ERROR: Invalid response structure for model {model}"
        except Exception as e:
            return f"ERROR: Unexpected error for model {model}"

    @classmethod
    def _request_next_action_with_retry(cls, messages: dict, 
                            models: List[str],
                            max_retries: int = 3, 
                            base_delay: float = 1.0,
                            temperature: float = 0.0) -> str:
        
        raw_text='not defined'
        error_counter=cls.get_error_counter()
        next_thought, next_tool_name, next_tool_args = None, None, None
        total_attempts=0
        current_model_idx = 0
        used_model = models[0] if models else None
        
        for attempt in range(max_retries):
            try:
                total_attempts+=1
                current_model = models[current_model_idx] if current_model_idx < len(models) else models[-1]
                used_model = current_model

                raw_text, _ = cls.make_request(messages,model=current_model, temperature=temperature)
                is_valid,error_msg=cls.is_valid_response(raw_text)
                if not(is_valid):
                    raise Exception(error_msg)
                    
                next_thought, next_tool_name, next_tool_args,error_msg = cls.parse_response(raw_text)
                if error_msg:
                    raise Exception(error_msg)
                break
            except Exception as e:
                error_body = str(e)
                is_504_error = "504" in error_body or "HTTP ERROR 504" in error_body or "Gateway Timeout" in error_body
                
                if is_504_error and current_model_idx < len(models) - 1:
                    current_model_idx += 1
                    time.sleep(3)
                    continue
                
                if attempt < max_retries - 1:
                    delay = base_delay
                    if "RATE_LIMIT_EXCEEDED" in error_body:
                        error_counter[cls.ErrorType.RATE_LIMIT_EXCEEDED.name]+=1
                    elif "RESERVED_TOKEN_PRESENT" in error_body:
                        error_counter[cls.ErrorType.RESERVED_TOKEN_PRESENT.name]+=1
                    elif "EMPTY_RESPONSE" in error_body:
                        error_counter[cls.ErrorType.EMPTY_RESPONSE.name]+=1
                    elif "TIMEOUT" in error_body:
                        error_counter[cls.ErrorType.TIMEOUT.name]+=1
                    elif "Invalid JSON" in error_body:
                        error_counter[cls.ErrorType.INVALID_RESPONSE_FORMAT.name]+=1
                    elif "Invalid response" in error_body:
                        error_counter[cls.ErrorType.INVALID_RESPONSE_FORMAT.name]+=1
                    else:
                        error_counter[cls.ErrorType.UNKNOWN.name]+=1

                    if "HTTP ERROR" not in error_body and "RATE_LIMIT_EXCEEDED" not in error_body and "RESERVED_TOKEN_PRESENT" not in error_body and "EMPTY_RESPONSE" not in error_body and  "TIMEOUT" not in error_body and "NETWORK_ERROR" not in error_body and "HTTP ERROR 429" not in raw_text and "INCOMPLETE_RESPONSE" not in error_body:
                        messages.append({"role":"assistant","content":raw_text})
                        messages.append({"role":"user","content":"observation: " + error_body})
                        
                    time.sleep(3)
                    continue
                else:
                    error_counter[cls.ErrorType.TIMEOUT.name]+=1
                    raise RuntimeError(error_body)
        
        return next_thought, next_tool_name, next_tool_args,raw_text,total_attempts,error_counter,messages,used_model
    
    @classmethod
    def parse_malformed_json(cls,arguments:list[str], json_string:str)->dict | str:    
        pattern = ''
        for i, k in enumerate(arguments):
            pattern += f'"{k}": (.*)'
            if i != len(arguments) - 1:
                pattern += r',\s*'

        match=re.search(pattern, json_string)

        if not match:
            return f"Error: {json_string} can not match pattern {pattern}"
        
        result_json={}
        for i in range(len(arguments)):
            value=match.group(i+1)
            value=value.strip()
            if value.startswith('"') and value.endswith('"'):
                value=value[1:-1]
            #value=value.replace('"', '\\"')
            value=value.replace('\\n','\n')
            result_json[arguments[i]]=value
        return result_json
    
    @classmethod
    def parse_next_tool_args(cls,tool_name:str, next_tool_args: str)->dict | str:
        '''
        parse string to json, fix unecaped " in values like this: '{"a": "text "text2" text3 "text4"", "b": "text3"}'
        returns json or error message
        '''

        next_tool_args=next_tool_args.replace('```json','').strip('```')
        error_msg=''

        try:
            next_tool_args = Utils.load_json(next_tool_args.strip())
        except JSONDecodeError as e:
            error_msg=f"Invalid JSON: {next_tool_args}"    
            try:
                next_tool_args = cls.parse_malformed_json(EnhancedToolManager.get_tool_args_for_tool(tool_name,required=True), next_tool_args)
            except EnhancedToolManager.Error as e:
                raise Exception(e.message)
            except Exception as e:
                raise Exception(error_msg)
        return next_tool_args

    @classmethod
    def inference(cls, messages: List[Dict[str, Any]], model: str, run_id: str = str(uuid4()), temperature:float=0.0) -> dict:
        """Prod inference with caching"""
        # Support both single model (str) and list of models
        models = [model] if isinstance(model, str) else model

        cleaned_msgs: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            content = m.get("content", "")

            if role == "assistant" and not content.strip():
                continue

            cleaned_msgs.append({"role": role, "content": content})

        if not cleaned_msgs:

            raise RuntimeError("No valid messages to send to proxy.")

        # Calculate and print input token size
        total_tokens = sum(Utils.count_tokens(msg.get("content", "")) for msg in cleaned_msgs)

        next_thought,next_tool_name,next_tool_args,raw_text,total_attempts,error_counter,messages,used_model = cls._request_next_action_with_retry(cleaned_msgs, models=models, temperature=temperature)

        return next_thought,next_tool_name,next_tool_args,raw_text,total_attempts,error_counter,messages,used_model

    @classmethod
    def sanitise_text_resp(cls,text_resp:str)->str:
        """Sanitize response text by normalizing field names"""
        text_resp=re.sub("[\'\"]*next_thought[\'\"]*:","next_thought:",text_resp)
        text_resp=re.sub("[\'\"]*next_tool_name[\'\"]*:","next_tool_name:",text_resp)
        text_resp=re.sub("[\'\"]*next_tool_args[\'\"]*:","next_tool_args:",text_resp)
        text_resp=re.sub("[\'\"]*observation[\'\"]*:","observation:",text_resp)
        text_resp=re.sub("[\'\"]*tool_call_[\'\"]*","tool_call_",text_resp)
        
        if "next_thought" not in text_resp and "next_tool_name:" in text_resp and "next_tool_args:" in text_resp and text_resp.find("next_tool_name:")<text_resp.find("next_tool_args:") and text_resp.find("next_tool_name:")>10:

            text_resp="next_thought: "+text_resp
        if "next_tool_name:" in text_resp and "next_tool_args:" in text_resp and text_resp.find("next_tool_name:")<text_resp.find("next_tool_args:"):
            next_tool_name=text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0].strip().strip("\n").strip("\'").strip("\"").strip()
            text_resp=re.sub(f"next_tool_name:[\'\" ]*{re.escape(next_tool_name)}[\'\" ]*","next_tool_name: "+next_tool_name,text_resp)
        
        return text_resp

    @classmethod
    def _extract_balanced_braces(cls, text: str, start_pos: int) -> str | None:
        """Extract balanced JSON object starting from start_pos"""
        if start_pos >= len(text):
            return None
        
        brace_count = 0
        in_string = False
        escape_next = False
        start = -1
        
        for i in range(start_pos, len(text)):
            char = text[i]
            
            if escape_next:
                escape_next = False
                continue
            
            if char == '\\':
                escape_next = True
                continue
            
            if char == '"':
                in_string = not in_string
                continue
            
            if not in_string:
                if char == '{':
                    if start == -1:
                        start = i
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0 and start != -1:
                        return text[start:i+1]
        
        return None

    @classmethod
    def _extract_tool_call_from_block(cls, block: str) -> dict | None:
        """Extract tool_name and tool_args from a tool_call block"""
        tool_name_match = re.search(r'tool_name\s*:\s*(\S+)', block, re.IGNORECASE)
        if not tool_name_match:
            return None
        
        tool_name = tool_name_match.group(1).strip().strip('"').strip("'")
        
        # Find tool_args
        args_match = re.search(r'tool_args\s*:\s*(\{)', block, re.IGNORECASE)
        if not args_match:
            return None
        
        args_start = args_match.start(1)
        json_str = cls._extract_balanced_braces(block, args_start)
        
        if json_str:
            try:
                tool_args = json.loads(json_str)
                return {"tool_name": tool_name, "tool_args": tool_args}
            except json.JSONDecodeError:
                # Try to fix common JSON issues
                try:
                    json_str_fixed = json_str.replace("'", '"')
                    tool_args = json.loads(json_str_fixed)
                    return {"tool_name": tool_name, "tool_args": tool_args}
                except:
                    pass
        
        return None

    @classmethod
    def parse_response(cls, text_resp: str) -> tuple[str | None, Any, Any, str | None]:
        """
        Enhanced parser supporting both single and multi-tool call formats.
        
        Single format:
            next_thought: ...
            next_tool_name: ...
            next_tool_args: {...}
        
        Multi-tool format:
            next_thought: ...
            tool_call_1:
                tool_name: ...
                tool_args: {...}
            tool_call_2:
                tool_name: ...
                tool_args: {...}
        """
        error_msg = None
        text_resp = text_resp.strip()
        
        # Remove observation if present
        if "observation:" in text_resp.lower():
            text_resp = re.split(r'observation\s*:', text_resp, flags=re.IGNORECASE)[0].strip()
        
        text_resp = cls.sanitise_text_resp(text_resp)
		
        if "Infrastructure is at maximum capacity" in text_resp:
            return None,None,None, "HTTP ERROR Maximum Capacity"
        
        if "No instances available" in text_resp:
            return None,None,None, "HTTP ERROR NO INSTANCES AVAILABLE"                
        
        next_thought = None
        thought_patterns = [
            r'next_thought\s*:\s*(.*?)(?=\n(?:tool_call_|next_tool_name:|$))',
            r'next_thought\s*:\s*(.*?)(?=\ntool_call_)',
            r'next_thought\s*:\s*(.*?)(?=\nnext_tool_name:)',
            r'next_thought\s*:\s*(.*)',
        ]
        
        for pattern in thought_patterns:
            match = re.search(pattern, text_resp, re.DOTALL | re.IGNORECASE)
            if match:
                next_thought = match.group(1).strip()
                if next_thought and len(next_thought) > 2:
                    break
        
        if not next_thought:
            next_thought = "Processing request"
        
        # Check for multi-tool call format (tool_call_1, tool_call_2, etc.)
        tool_call_pattern = r'tool_call_(\d+)\s*:'
        tool_call_matches = list(re.finditer(tool_call_pattern, text_resp, re.IGNORECASE))
        
        if tool_call_matches:
            # Multi-tool call format
            tool_calls = []
            
            for i, match in enumerate(tool_call_matches):
                start = match.end()
                end = tool_call_matches[i + 1].start() if i + 1 < len(tool_call_matches) else len(text_resp)
                block = text_resp[start:end].strip()
                
                call = cls._extract_tool_call_from_block(block)
                if call:
                    tool_calls.append(call)
            
            if not tool_calls:
                error_msg = "Multi-tool format detected but no valid tool calls extracted"
                return next_thought, None, None, error_msg
            
            # Return list of tool names and args
            tool_names = [call["tool_name"] for call in tool_calls]
            tool_args_list = [call["tool_args"] for call in tool_calls]
            
            if len(tool_names) == 1:
                return next_thought, tool_names[0], tool_args_list[0], error_msg
            else:
                return next_thought, tool_names, tool_args_list, error_msg
        
        # Try single tool call format (legacy)
        if "next_tool_name:" in text_resp and "next_tool_args:" in text_resp:
            if text_resp.find("next_thought:") < text_resp.find("next_tool_name:") < text_resp.find("next_tool_args:"):
                next_tool_name_raw = text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0].strip().strip("\n")
                next_tool_args_raw = text_resp.split("next_tool_args:")[1].strip().split("next_thought:")[0].strip().strip("\n")
                
                try:
                    # Handle array format
                    if next_tool_name_raw.startswith("["):
                        next_tool_names = Utils.load_json(next_tool_name_raw)
                    else:
                        next_tool_names = [next_tool_name_raw]
                    
                    parsed_args = cls.parse_next_tool_args(next_tool_names, next_tool_args_raw)
                    if isinstance(parsed_args, list):
                        next_tool_args_list = parsed_args
                    else:
                        next_tool_args_list = [parsed_args for _ in next_tool_names]
                    
                    if len(next_tool_names) == 1:
                        return next_thought, next_tool_names[0], next_tool_args_list[0], error_msg
                    else:
                        return next_thought, next_tool_names, next_tool_args_list, error_msg
                        
                except (JSONDecodeError, Exception) as e:
                    error_msg = f"Invalid JSON in tool args: {str(e)}"
                    Utils.log_to_failed_messages(text_resp)
                    return next_thought, None, None, error_msg
        
        # If we get here, parsing failed
        if "next_thought:" not in text_resp:
            error_msg = "Invalid response. next_thought not found"
        elif "next_tool_name:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. No tool calls found (expected next_tool_name: or tool_call_N:)"
        elif "next_tool_args:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. next_tool_args not found"
        else:
            error_msg = "Invalid response format. Could not parse tool calls."
        
        Utils.log_to_failed_messages(text_resp)
        return next_thought, None, None, error_msg

# ============= Utils =============

class Utils:
    @classmethod
    def limit_strings(cls,strings: str, n=1000)->str:
        '''
        Limit the number of strings to 1000
        '''
        strings_list=strings.split("\n")
        if len(strings_list)>n:
            return "\n".join(strings_list[:n])+"\n..." + f"({len(strings_list)-n} more lines)"
        else:
            return strings

    @classmethod
    def load_json(cls,json_string:str)->dict:
        try:
            return json.loads(json_string)
        except Exception as e:
            try:
                return eval(json_string)
            except Exception as e:

                fixed_json=EnhancedNetwork.fix_json_string_with_llm(json_string)
                if fixed_json:
                    return fixed_json
                else:
                    raise JSONDecodeError("Invalid JSON", json_string, 0)
                
    @classmethod
    def log_to_failed_messages(cls,text_resp:str):
        with open("../failed_messages.csv","a") as f:
                writer=csv.writer(f)
                writer.writerow([text_resp])

    @classmethod
    def count_tokens(cls, messages: list | str) -> int:
        import re
        if isinstance(messages, list):
            text = " ".join(str(m.get("content", "") if isinstance(m, dict) else m) for m in messages)
        else:
            text = messages
        
        # Split into words and non-word tokens (punctuation, operators, etc.)
        tokens = re.findall(r'\w+|[^\w\s]|\s+', text)
        
        count = 0
        for token in tokens:
            if token.isspace():
                continue  # Whitespace is typically absorbed
            elif len(token) == 1:
                count += 1  # Single chars (punctuation, operators)
            else:
                count += max(1, (len(token) + 2) // 3)
        
        return count

class FileOperationsUtil:
    """
    Utility class providing common file operations used across managers.
    Handles file reading, writing, and syntax validation.
    """
    
    def __init__(self, new_files_created: list):
        self.new_files_created = new_files_created
        self.file_system_manager = None
        self.search_manager = None
    
    def set_managers(self, file_system_manager, search_manager):
        """Set manager references after initialization to avoid circular dependencies."""
        self.file_system_manager = file_system_manager
        self.search_manager = search_manager
    
    def save(self, file_path: str, content: str) -> str:
        """
        Save content to file after validating syntax.
        
        Arguments:
            file_path: path to save the file
            content: content to write
        
        Returns:
            Success message
        
        Raises:
            Error if syntax check fails
        """
        with open(file_path, "w") as file:
            file.write(content)
        self.new_files_created.append(file_path)
        return f"File {file_path} saved successfully"
    
    def get_file_content(self, file_path: str, search_start_line: int = None, 
                        search_end_line: int = None, search_term: str = None, 
                        limit: int = 1000, add_line_numbers: bool = False, 
                        structural_truncation: bool = False) -> str:
        """
        Get file content with optional filtering and formatting.
        
        Arguments:
            file_path: path to the file
            search_start_line: start line for range filtering
            search_end_line: end line for range filtering
            search_term: term to search for
            limit: maximum number of lines to return
            add_line_numbers: whether to add line numbers
        
        Returns:
            File content as string
        """
        # Create a lambda that calls search_manager
        search_callback = lambda fp, st: self.search_manager.search_in_file(
            fp, st
        )
        
        return self.file_system_manager.get_file_content(
            file_path=file_path,
            search_start_line=search_start_line,
            search_end_line=search_end_line,
            search_term=search_term,
            limit=limit,
            add_line_numbers=add_line_numbers,
            search_in_file_callback=search_callback
        )

class SearchManager:
    """
    Manages search operations across files and within specific files.
    Handles grep-based searches and pattern matching with context extraction.
    """
    
    def __init__(self):
        pass
    
    def search_in_all_files(self, grep_search_command: str) -> str:
        """
        Performs grep search across all files in the codebase.
        
        Arguments:
            grep_search_command: grep search command to execute
        
        Returns:
            Search results with file paths and line numbers, or error message
        """
        # Validate that the command is a grep command
        cmd_stripped = grep_search_command.strip()
        if not cmd_stripped.startswith('grep'):
            return f"Error: Invalid command. Expected a grep command but got: '{grep_search_command}'"
        
        # Execute the grep command
        result = subprocess.run(["bash", "-c", grep_search_command], capture_output=True, text=True)
        if result.returncode > 1:
            error_msg = result.stderr.strip() if result.stderr.strip() else "Unknown error"
            return f"Error: Grep command failed with return code {result.returncode}: {error_msg}"
        
        output = result.stdout
        lines = [l for l in output.splitlines()]
        
        if not lines:
            return f"No matches found for pattern in codebase."
        
        if Utils.count_tokens(output) > 3000:
            return f"Search results are too long. Please refine your search term into more specific terms."
        else:
            return output
    
    def search_in_file(self, file_path: str, search_term: str) -> str:
        """
        Locates text patterns within a specific file.
        
        Arguments:
            file_path: target file for pattern matching
            search_term: text pattern to find
        
        Returns:
            Matching locations with line numbers and context, or error message
        """
        def extract_matches(file_path: str, search_term: str, *, max_output_lines: int = 1000) -> str:
            '''
            Return the source code around matches showing ±20 lines of context.
            The final output is truncated with `limit_strings` to avoid excessive verbosity.
            '''
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    source_lines = f.read().splitlines()
            except Exception as e:

                raise EnhancedToolManager.Error(EnhancedToolManager.Error.ErrorType.FILE_NOT_FOUND.name, f"Error reading '{file_path}': {e}")

            # Identify all lines that contain the search term.
            escaped_search_term = re.escape(search_term)
            match_lines = [idx + 1 for idx, line in enumerate(source_lines) if escaped_search_term in line]
            if not match_lines:
                raise EnhancedToolManager.Error(EnhancedToolManager.Error.ErrorType.SEARCH_TERM_NOT_FOUND.name, f"'{search_term}' not found in file '{file_path}'")

            # Show ±20 lines around each match
            chunks: list[str] = []
            context_lines = 20
            seen_ranges = set()  # Track ranges to avoid duplicates
            
            for ln in match_lines:
                start_line = max(1, ln - context_lines)
                end_line = min(len(source_lines), ln + context_lines)
                range_key = (start_line, end_line)
                
                if range_key not in seen_ranges:
                    seen_ranges.add(range_key)
                    context_src = "\n".join(source_lines[start_line - 1:end_line])
                    chunks.append(f"(lines {start_line}-{end_line}):\n{context_src}")
            
            return Utils.limit_strings("\n\n".join(chunks), n=max_output_lines)
        
        output = extract_matches(file_path, search_term)

        if Utils.count_tokens(output) > 3000:
            return f"Search results are too long. Please refine your search term into more specific terms."
        else:
            return output

class FileSystemManager:
    """
    Manages file system navigation and reading operations.
    Handles directory listing, file content retrieval, and structural analysis.
    """
    
    def __init__(self):
        pass
    
    def list_directory_structure(self, file_path: str = ".", depth: int = 1) -> str:
        """
        Lists the directory structure of the repository.
        
        Arguments:
            file_path: the directory path to list (default: ".")
            depth: maximum depth to traverse (default: 1)
        
        Returns:
            Formatted directory tree structure
        """
        def tree(path: str, prefix: str = "", current_depth: int = 0) -> list:
            if current_depth > depth:
                return []
            try:
                ignore = {'.git', '__pycache__', '.pytest_cache', 'node_modules', '.tox', '.venv', 'venv', '.mypy_cache', '.eggs', 'build', 'dist'}
                items = sorted(os.listdir(path))
                dirs = [i for i in items if not i.startswith('.') and i not in ignore and not i.endswith('.egg-info') and os.path.isdir(os.path.join(path, i))]
                files = [i for i in items if not i.startswith('.') and os.path.isfile(os.path.join(path, i))]
                entries = []
                for i, d in enumerate(dirs):
                    is_last = i == len(dirs) - 1 and not files
                    entries.append(f"{prefix}{'└── ' if is_last else '├── '}{d}/")
                    if current_depth < depth:
                        entries.extend(tree(os.path.join(path, d), prefix + ('    ' if is_last else '│   '), current_depth + 1))
                for i, f in enumerate(files):
                    entries.append(f"{prefix}{'└── ' if i == len(files) - 1 else '├── '}{f}")
                return entries
            except:
                return [f"{prefix}[Error]"]
        
        lines = tree(file_path, "", 0)
        return f"Directory structure (depth={depth}):\n{file_path}/\n" + "\n".join(lines) + f"\n\n{sum(1 for l in lines if l.rstrip().endswith('/'))}-dirs, {sum(1 for l in lines if not l.rstrip().endswith('/') and '[' not in l)}-files"
    
    def get_file_content(self, file_path: str, search_start_line: int = None, search_end_line: int = None, 
                        search_term: str = None, limit: int = 1000, add_line_numbers: bool = False, 
                        search_in_file_callback=None) -> str:
        """
        Retrieves file contents with optional filtering based on search term and line numbers.
        Works for all file types (Python, JavaScript, etc.).
        
        Arguments:
            file_path: filesystem path to target file
            search_start_line: optional start line number to begin extraction (1-indexed)
            search_end_line: optional end line number to end extraction (1-indexed)
            search_term: optional text pattern to filter matching lines
            limit: maximum output size in characters (-1 for unlimited)
            add_line_numbers: whether to add line numbers to output
            search_in_file_callback: callback to search within file
        
        Returns:
            File content as string
        """
        def add_line_numbers_to_content(content: str, start_line: int = 1) -> str:
            """Helper method to add line numbers to content."""
            lines = content.splitlines()
            numbered_lines = []
            for i, line in enumerate(lines):
                line_num = start_line + i
                numbered_lines.append(f"{line_num:6}|{line}")
            return '\n'.join(numbered_lines)
        
        # If search term is provided, use callback to search in file
        if search_term and search_in_file_callback:
            return search_in_file_callback(file_path, search_term)
        
        # Read file content
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            if search_start_line is not None or search_end_line is not None:
                # Read specific line range
                lines = f.readlines()
                start_idx = max(0, (search_start_line or 1) - 1)
                end_idx = min(len(lines), search_end_line or len(lines))
                content = "".join(lines[start_idx:end_idx])
                
                if add_line_numbers:
                    result = add_line_numbers_to_content(content, start_idx + 1)
                else:
                    result = content
            else:
                # Read entire file
                content = f.read()
                if add_line_numbers:
                    result = add_line_numbers_to_content(content, 1)
                else:
                    result = content
        
        # Apply limit if specified
        return Utils.limit_strings(result, n=limit) if limit != -1 else result
 
class CheckpointManager:
    """
    Manages checkpoints for the tool manager, including creating, listing, and restoring checkpoints.
    Checkpoints save git state, file changes, and metadata for potential rollback.
    """
    
    def __init__(self, checkpoint_dir: str = ".checkpoints"):
        self.checkpoints = {}  
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_counter = 0
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.checkpoint_history = []
    
    def create_checkpoint(self, name: str, cot_snapshot: list = None, metadata: dict = None, 
                         new_files_created: list = None, generated_test_files: list = None,
                         tool_invocations: dict = None) -> str:
        """
        Create a checkpoint of the current state including git changes and COT state.
        
        Arguments:
            name: identifier for the checkpoint
            cot_snapshot: recent COT thoughts to save with checkpoint
            metadata: additional metadata (step number, reason, etc.)
            new_files_created: list of files that have been created/modified
            generated_test_files: list of generated test files
            tool_invocations: dict of tool usage statistics
        
        Returns:
            Confirmation message with checkpoint details
        """
        try:
            self.checkpoint_counter += 1
            checkpoint_id = f"checkpoint_{self.checkpoint_counter}_{int(time.time())}"
            
            # Create git stash to save current changes
            stash_result = subprocess.run(
                ['git', 'stash', 'create'],
                capture_output=True,
                text=True,
                timeout=30
            )
            git_stash_hash = stash_result.stdout.strip()
            
            # If there are changes, save them
            if git_stash_hash:
                # Store the stash permanently by creating a ref to it
                ref_name = f"refs/checkpoints/{checkpoint_id}"
                subprocess.run(
                    ['git', 'update-ref', ref_name, git_stash_hash],
                    check=True,
                    timeout=30
                )
            
            # Get current git diff for reference
            diff_result = subprocess.run(
                ['git', 'diff'],
                capture_output=True,
                text=True,
                timeout=30
            )
            current_diff = diff_result.stdout
            
            # Save checkpoint data
            checkpoint_data = {
                'id': checkpoint_id,
                'name': name,
                'timestamp': time.time(),
                'git_stash_hash': git_stash_hash,
                'git_ref': ref_name if git_stash_hash else None,
                'diff_summary': current_diff[:5000] if current_diff else "No changes",
                'cot_snapshot': cot_snapshot[-10:] if cot_snapshot else [],
                'metadata': metadata or {},
                'new_files_created': list(new_files_created or []),
                'generated_test_files': list(generated_test_files or []),
                'tool_invocations': dict(tool_invocations or {}),
            }
            
            # Save to file
            checkpoint_file = os.path.join(self.checkpoint_dir, f"{checkpoint_id}.json")
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2, default=str)
            
            self.checkpoints[name] = checkpoint_data
            self.checkpoint_history.append({
                'name': name,
                'id': checkpoint_id,
                'timestamp': time.time(),
                'action': 'created'
            })

            files_count = len(new_files_created or [])
            return f"Checkpoint '{name}' created successfully (ID: {checkpoint_id}). State saved including {files_count} modified files."
            
        except Exception as e:
            error_msg = f"Failed to create checkpoint '{name}': {str(e)}"

            return error_msg
    
    def list_checkpoints(self) -> str:
        """List all available checkpoints with metadata."""
        if not self.checkpoints:
            return "No checkpoints available."
        
        checkpoint_list = []
        for name, data in self.checkpoints.items():
            timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(data['timestamp']))
            files_count = len(data.get('new_files_created', []))
            step = data.get('metadata', {}).get('step', 'N/A')
            checkpoint_list.append(
                f"- '{name}' (ID: {data['id']}) - Created: {timestamp_str}, Step: {step}, Files: {files_count}"
            )
        
        return "Available checkpoints:\n" + "\n".join(checkpoint_list)
    
    def restore_checkpoint(self, name: str, cot_context: list = None) -> tuple[bool, str, list, dict]:
        """
        Restore state from a checkpoint.
        
        Arguments:
            name: checkpoint name to restore
            cot_context: current COT for adding restoration message
        
        Returns:
            Tuple of (success: bool, message: str, cot_snapshot: list, restored_state: dict)
        """
        try:
            if name not in self.checkpoints:
                available = list(self.checkpoints.keys())
                return False, f"Checkpoint '{name}' not found. Available: {available}", [], {}
            
            checkpoint_data = self.checkpoints[name]
            
            # Reset working directory to clean state
            subprocess.run(['git', 'reset', '--hard', 'HEAD'], check=True, timeout=30)
            subprocess.run(['git', 'clean', '-fd'], check=True, timeout=30)
            
            # Restore git state if stash exists
            if checkpoint_data.get('git_stash_hash'):
                # Apply the stash
                result = subprocess.run(
                    ['git', 'stash', 'apply', checkpoint_data['git_stash_hash']],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
            # Track restoration in history
            self.checkpoint_history.append({
                'name': name,
                'id': checkpoint_data['id'],
                'timestamp': time.time(),
                'action': 'restored'
            })
            
            cot_snapshot = checkpoint_data.get('cot_snapshot', [])
            metadata = checkpoint_data.get('metadata', {})
            
            # Return state to be restored in tool manager
            restored_state = {
                'new_files_created': list(checkpoint_data.get('new_files_created', [])),
                'generated_test_files': list(checkpoint_data.get('generated_test_files', []))
            }
            
            files_count = len(restored_state['new_files_created'])
            success_msg = (
                f"Successfully restored checkpoint '{name}' (ID: {checkpoint_data['id']}). "
                f"Restored to step {metadata.get('step', 'unknown')} with {files_count} files."
            )

            return True, success_msg, cot_snapshot, restored_state
            
        except Exception as e:
            error_msg = f"Failed to restore checkpoint '{name}': {str(e)}"

            return False, error_msg, [], {}

class TestManager:
    """
    Manages test-related operations including running code, generating tests, and executing repository tests.
    Handles test file creation, syntax validation, and test execution with various test runners.
    """
    
    def __init__(self, file_ops: 'FileOperationsUtil' = None):        
        self.file_ops = file_ops
    
    def _truncate_output(self, output: str, max_first_lines: int = 500, max_last_lines: int = 500) -> str:
        """Truncate long output to first N and last N lines with summary in middle."""
        lines = output.split('\n')
        total_lines = len(lines)
        
        if total_lines <= max_first_lines + max_last_lines:
            return output
        
        first_lines = lines[:max_first_lines]
        last_lines = lines[-max_last_lines:]
        omitted_lines = total_lines - max_first_lines - max_last_lines
        
        truncated = '\n'.join(first_lines)
        truncated += f"\n\n... ({omitted_lines} lines omitted) ...\n\n"
        truncated += '\n'.join(last_lines)
        
        return truncated
    
    def run_code(self, content: str, file_path: str, generated_test_files: list) -> str:
        """
        Runs code by saving it to a file and executing it (supports multiple languages).
        
        Arguments:
            content: text code to write in file
            file_path: path of the file to save the code in
            generated_test_files: list to track generated test files
        
        Returns:
            Standard output from code execution or error message
        """

        python_extensions = ('.py', '.pyw', '.pyx', '.pyi', '.pxd', '.pxi', '.pyz')
        if file_path.endswith(python_extensions):
            content = VERSION_COMPATIBILITY_FIX + "\n\n" + content
            
        self.file_ops.save(file_path, content)
        generated_test_files.append(file_path)
        
        try:
            run_command = get_run_command_for_file(file_path)

            result = subprocess.run(run_command, capture_output=True, text=True, check=False, timeout=60)
        except ValueError as e:
            return f"Error: {e}"
            
        if result.returncode != 0:
            return f"Error running code: {result.stderr}"

        observation = f"{result.stdout}\n"
        return observation

class CodeEditManager:
    """
    Manages code editing operations including targeted text replacement and syntax validation.
    Handles search/replace operations with similarity matching and error detection.
    """
    
    def __init__(self, file_ops: 'FileOperationsUtil' = None):
        self.file_ops = file_ops
    
    def apply_code_edit(self, file_path: str, search: str, replace: str) -> str:
        """
        Performs targeted text replacement within source files with syntax validation.
        
        Arguments:
            file_path: target file for modification
            search: exact text pattern to locate and replace
            replace: new text content to substitute
        
        Returns:
            Operation status - success confirmation with context or detailed error with guidance
        """
        def add_context_to_similar_match(original_content: str, formatted_match: str, context_lines: int = 2) -> str:
            """Add context lines around a similar match for better understanding."""
            lines = original_content.split('\n')
            
            match_lines = formatted_match.split('\n')
            if len(match_lines) < 2:
                return formatted_match
                
            actual_content_lines = match_lines[1:]
            actual_content = '\n'.join(actual_content_lines)
            best_match_start = -1
            best_similarity = 0
            
            for i in range(len(lines) - len(actual_content_lines) + 1):
                candidate_lines = lines[i:i + len(actual_content_lines)]
                candidate_content = '\n'.join(candidate_lines)
                
                import difflib
                similarity = difflib.SequenceMatcher(None, actual_content.strip(), candidate_content.strip()).ratio()
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_start = i
            
            if best_match_start == -1:
                return formatted_match  
            
            # Calculate context boundaries
            start_line = max(0, best_match_start - context_lines)
            end_line = min(len(lines), best_match_start + len(actual_content_lines) + context_lines)
            
            # Build the context with line numbers
            context_lines_list = []
            for i in range(start_line, end_line):
                line_num = i + 1
                prefix = ">>> " if best_match_start <= i < best_match_start + len(actual_content_lines) else "    "
                context_lines_list.append(f"{prefix}{line_num:4}| {lines[i]}")
            
            # Extract original description
            description = match_lines[0] if match_lines else f"Match found at lines {best_match_start+1}-{best_match_start+len(actual_content_lines)}"
            
            return f"{description}\n" + "\n".join(context_lines_list)

        def find_most_similar_content(original_content: str, search_string: str, max_results: int = 3) -> list[tuple[float, str]]:
            """Find the most similar content chunks to the search string."""
            import difflib
            
            # Split content into meaningful chunks
            lines = original_content.split('\n')
            
            # Try different chunk sizes to find the best match
            chunks = []
            
            # Individual lines
            for i, line in enumerate(lines):
                if line.strip():  # Skip empty lines
                    chunks.append((f"Line {i+1}: {line.strip()}", line.strip()))
            
            # Multi-line chunks (3-5 lines) for better context
            search_lines = search_string.split('\n')
            target_chunk_size = max(3, len(search_lines))
            
            for i in range(len(lines) - target_chunk_size + 1):
                chunk_lines = lines[i:i + target_chunk_size]
                chunk_content = '\n'.join(chunk_lines).strip()
                if chunk_content:
                    chunks.append((f"Lines {i+1}-{i+target_chunk_size}: ...", chunk_content))
            
            # Calculate similarity scores
            similarities = []
            for chunk_desc, chunk_content in chunks:
                ratio = difflib.SequenceMatcher(None, search_string.strip(), chunk_content).ratio()
                if ratio > 0.3:  # Only include reasonably similar content
                    similarities.append((ratio, chunk_desc, chunk_content))
            
            # Sort by similarity and return top results
            similarities.sort(key=lambda x: x[0], reverse=True)
            return [(ratio, f"{desc}\n{content}") for ratio, desc, content in similarities[:max_results]]
        
        if search == replace:
            return "ERROR: search and replace are the same. Please provide a different search and replace."
        if not os.path.exists(file_path):
            return f"Error: file '{file_path}' does not exist."
        
        original = self.file_ops.get_file_content(file_path, limit=-1)

        match original.count(search):
            case 0:
                # Find most similar content to help LLM correct the search string
                similar_matches = find_most_similar_content(original, search, 1)
                
                error_msg = f"Error: search string not found in file {file_path}."
                
                if similar_matches:
                    error_msg += f"\n\nMost similar snippet found (you may need to adjust your search string):"
                    for i, (ratio, content) in enumerate(similar_matches, 1):
                        similarity_pct = int(ratio * 100)
                        # Add context lines around the match for better understanding
                        content_with_context = add_context_to_similar_match(original, content, context_lines=2)
                        error_msg += f"\n\n{i}. Similarity: {similarity_pct}%\n{content_with_context}"
                else:
                    error_msg += " No similar content found. Please check the file content and provide the exact code you want to replace."
                
                return error_msg
            case 1:   
                new_content = original.replace(search, replace)
                try:
                    self.file_ops.save(file_path, new_content)
                    # Find the position of the replacement and extract context
                    replace_pos = new_content.find(replace)
                    if replace_pos != -1:
                        lines = new_content.split('\n')
                        # Find which line number the replacement starts at
                        chars_so_far = 0
                        replace_line_start = 0
                        for i, line in enumerate(lines):
                            if chars_so_far + len(line) >= replace_pos:
                                replace_line_start = i
                                break
                            chars_so_far += len(line) + 1  # +1 for newline
                        
                        # Calculate how many lines the replacement spans
                        replace_lines_count = replace.count('\n') + 1
                        replace_line_end = replace_line_start + replace_lines_count - 1
                        
                        # Extract 20 lines before and after
                        start_line = max(0, replace_line_start - 20)
                        end_line = min(len(lines), replace_line_start + 20)
                        
                        context_lines = []
                        for i in range(start_line, end_line):
                            line_num = i + 1
                            # Mark the edited lines with >>> prefix
                            if replace_line_start <= i <= replace_line_end:
                                prefix = ">>> "
                            else:
                                prefix = "    "
                            context_lines.append(f"{prefix}{line_num:4}| {lines[i]}")
                        
                        context = "\n".join(context_lines)
                        return f"ok, code edit applied successfully. Here is the edited code (lines {start_line+1}-{end_line}):\n\n{context}"
                    else:
                        return "ok, code edit applied successfully"
                except Exception as e:
                    return f"Error: syntax error in file {file_path}. {str(e)}"
            case num_hits:
                return f"Error: search string found {num_hits} times in file '{file_path}'.\nPlease reformulate your search and replace to apply only one change."

class ReviewManager:
    """
    Various reviewers for the code changes
    """

    def __init__(self, model: str = QWEN_MODEL_NAME):
        self.model = model
    
    def _get_function_body(self, file_path: str, function_names: str | list[str]) -> str | dict[str, str]:
        if not os.path.exists(file_path):

            return "" if isinstance(function_names, str) else {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
        except Exception as e:

            return "" if isinstance(function_names, str) else {}
        
        if not source:
            return "" if isinstance(function_names, str) else {}
        
        if isinstance(function_names, str):
            function_names = [function_names]
            return_single = True
        else:
            return_single = False
        
        if not function_names:
            return "" if return_single else {}
        
        lines = source.splitlines()
        numbered_source = '\n'.join(f"{i+1:4d} | {line}" for i, line in enumerate(lines))
        
        functions_list = ', '.join(f'"{name}"' for name in function_names)
        prompt = f"""Extract the complete function bodies for the following functions from the source code: {functions_list}

        For each function, the function body should include:
        - All decorators (lines starting with @) that apply to this function
        - The complete function definition
        - The entire function body until the function ends

        Function names to extract: {functions_list}
        File path: {file_path}

        Source code with line numbers:
        ```
        {numbered_source}
        ```

        Return a JSON object where:
        - Keys are the function names
        - Values are the complete function code (including decorators)

        Example format:
        {{
            "functionName1": "@decorator\\ndef functionName1():\\n    ...",
            "ClassName.methodName": "@decorator\\n    def methodName(self):\\n        ..."
        }}

        Return ONLY valid JSON, no explanations or markdown formatting."""

        try:
            result, _ = EnhancedNetwork.make_request(
                messages=[{"role": "user", "content": prompt}],
                model=QWEN_MODEL_NAME,
                temperature=0.0
            )
            
            # Clean up and parse JSON response
            cleaned = result.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            functions_data = json.loads(cleaned)
            
            # If single function requested, return string; otherwise return dict
            if return_single:
                return functions_data.get(function_names[0], "")
            else:
                return functions_data
            
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:

            return "" if return_single else {}
        except Exception as e:

            return "" if return_single else {}
    
    def _extract_patch_per_function(self, patch: str, problem_statement: str) -> list[dict]:
        patch_lines = patch.splitlines()
        numbered_patch = '\n'.join(f"{i+1:4d} | {line}" for i, line in enumerate(patch_lines))
        
        prompt = f"""Analyze the following unified diff patch and extract all functions that were modified.

        For each modified function, provide:
        - The file path (from the diff header)
        - The qualified function name (e.g., "ClassName.methodName" for methods, or just "functionName" for top-level functions)
        - The function-specific patch (the diff lines related to that function only)

        Return the result as a JSON array where each element represents a modified function:
        [
            {{
                "file": "path/to/file.py",
                "function": "functionName",
                "patch": "--- a/path/to/file.py\\n+++ b/path/to/file.py\\n@@ -10,5 +10,5 @@ def functionName():\\n     ..."
            }},
            {{
                "file": "path/to/file.py",
                "function": "ClassName.methodName",
                "patch": "--- a/path/to/file.py\\n+++ b/path/to/file.py\\n@@ -30,5 +30,5 @@ class ClassName:\\n     def methodName(self):\\n         ..."
            }}
        ]

        Important:
        - Only include functions that have actual changes (lines starting with - or +)
        - Extract the function-specific patch section from the unified diff
        - Include the diff header (--- and +++ lines) for each function patch
        - The function name should match how it appears in the code (with class prefix for methods)

        Patch with line numbers:
        ```
        {numbered_patch}
        ```

        Return ONLY valid JSON array, no other text or markdown formatting."""

        try:
            result, _ = EnhancedNetwork.make_request(
                messages=[{"role": "user", "content": prompt}],
                model=QWEN_MODEL_NAME,
                temperature=0.0
            )
            
            # Clean up and parse JSON response
            cleaned = result.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            functions_data = json.loads(cleaned)
            
            # Ensure it's a list
            if not isinstance(functions_data, list):
                functions_data = [functions_data]
            
            results = []
            for func_data in functions_data:
                file_path = func_data.get('file', '')
                func_name = func_data.get('function', '')
                func_patch = func_data.get('patch', '')
                
                if file_path and func_name and func_patch:
                    results.append({
                        'file': file_path,
                        'function': func_name,
                        'patch': func_patch,
                        'code': ''  # Will be filled in next step
                    })
            
            # Group by file path and extract function bodies in batches
            from collections import defaultdict
            file_to_functions = defaultdict(list)
            for result in results:
                file_to_functions[result['file']].append(result)
            
            # Extract function bodies for each file
            for file_path, file_results in file_to_functions.items():
                function_names = [r['function'] for r in file_results]
                function_bodies = self._get_function_body(file_path, function_names)
                
                # Fill in the code property
                if isinstance(function_bodies, dict):
                    for result in file_results:
                        result['code'] = function_bodies.get(result['function'], '')
                elif isinstance(function_bodies, str) and len(function_names) == 1:
                    # Single function case
                    file_results[0]['code'] = function_bodies

            return results
            
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:

            return []
        except Exception as e:

            return []
    
    def _review_function_patch(self, patch: str, original_code: str, problem_statement: str) -> str:
        review_patch_prompt = textwrap.dedent("""
        You are a patch reviwer, your task is to review the specific function and its patch to make sure that the patch is correct and complete for that specific function to fix the issue.
        
        You'll be provided with the following information:
        1. Original issue description that the patch is trying to fix.
        2. Original code of the function that is being modified.
        3. Patch that is being applied to the function.

        You have to review the function body and patch carefully, and give your feedback on the patch:
        - Check if there is any other places that needs to be modified still to fix the issue.
        - Check if current patch is correct for that specific function.
        - **Check function code line by line very carefully to make sure that the patch is correct and complete for that specific function.**

        Important Note:
        You're just reviewing a function patch and that can't fix the whole issue alone. Your role is to just give your feedback on a given specific function that is related to the issue.

        Here is the original issue description:
        ```
        {problem_statement}
        ```

        Here is the original code of the function:
        ```
        {original_code}
        ```

        Here is the current patch that is being applied to the function:
        
        ```
        {patch}
        ```

        You must respond in json format with the following keys:
        - "reasonings": Your reasoning steps line by line of the function code except comments and docstrings.
        - "is_correct": Boolean value that indicates whether you think patch is already correct and no other modifications are needed.
        - "feedback": Your feedback on the patch.

        Sample Output:
        ```
        {{
            "reasonings": "Your reasoning steps of the feedback line by line.",
            "is_correct": false,
            "feedback": "Your feedback on the patch."
        }}
        ```
        """)
        retry = 0
        messages = [{"role": "user", "content": review_patch_prompt.format(problem_statement=problem_statement, original_code=original_code, patch=patch)}]
        while retry < 5:
            try:
                raw_text, _ = EnhancedNetwork.make_request(messages=messages, model=QWEN_MODEL_NAME)
                json_result = json.loads(raw_text.replace("```json", "").replace("```", "").strip())
                return json_result
            except Exception as e:

                messages.append({"role": "assistant", "content": raw_text})
                messages.append({"role": "user", "content": f"There is an excpetion in the response: {e}"})
                retry += 1
                time.sleep(3)

        return "Error: Failed to review the function patch. Please try again."

    def review_patch_function_by_function(self, patch: str, problem_statement: str, batch_size: int = 5) -> str:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        review_result = ReviewManager()._extract_patch_per_function(patch, problem_statement)


        feedbacks = []
        for i in range(0, len(review_result), batch_size):
            batch = review_result[i:i + batch_size]

            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                future_to_result = {
                    executor.submit(ReviewManager()._review_function_patch, result["patch"], result["code"], problem_statement): result
                    for result in batch
                }
                
                for future in as_completed(future_to_result):
                    result = future_to_result[future]
                    try:
                        feedback = future.result()
                        if feedback.get("is_correct") == False:
                            feedbacks.append({
                                "function": result["function"],
                                "feedback": feedback.get("feedback", "")
                            })
                    except Exception as e:
                        pass

        return feedbacks

# ============= Tools Definitions =============

class EnhancedToolManager:
    logs = []
    TOOL_LIST = {}

    class Error(Exception):
        class ErrorType(Enum):
            SYNTAX_ERROR=1
            RUNTIME_ERROR=2
            TIMEOUT=3
            FILE_NOT_FOUND=4
            SEARCH_TERM_NOT_FOUND=5
            UNKNOWN=6
            THIRD_PARTY_DEPENDENCIES=7
            MULTIPLE_SEARCH_RESULTS_FOUND=8
            BUG_REPORT_REQUIRED=9
            INVALID_RESPONSE_FORMAT=10
            INVALID_TOOL_NAME=11
            INVALID_FILE_PATH=12
            INVALID_TOOL_CALL=13
            IMPORT_ERROR=14
            
        def __init__(self,error_type:ErrorType,message:str):    
            self.error_type=error_type
            self.message=message

    def tool(fn):
        def wrapper(self, *args, **kwargs):
            self.tool_invocations[fn.__name__] = self.tool_invocations.get(fn.__name__, 0) + 1
            try:
                return fn(self, *args, **kwargs)
            except EnhancedToolManager.Error as e:
                if fn.__name__ not in self.tool_failure:
                    self.tool_failure[fn.__name__] = {j:0 for j in self.Error.ErrorType.__members__}
                self.tool_failure[fn.__name__][e.error_type]+=1
                return e.message

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        wrapper.__signature__ = inspect.signature(fn)
        wrapper.__annotations__ = fn.__annotations__.copy()
        wrapper.is_tool=True

        return wrapper

    def __init__(self, **kwargs):
        pass
    
    @classmethod
    def tool_parsing(cls,fn):
        tool_schemas = None
        name = fn.__name__
        doc_fn = fn.__doc__ or ""
        doc=doc_fn.split("Arguments:")[0]
        output_description=doc_fn.split("Output:")
        if len(output_description)>1:
            output_description="Output: "+output_description[1].strip()
            doc=doc+"\n\n"+output_description
        sig = inspect.signature(fn)
        properties = {}
        required = []
        for param in sig.parameters.values():
            if param.name == 'self':
                continue
            if param.default is param.empty and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                required.append(param.name)
            type_hint = str(param.annotation) if param.annotation != param.empty else "string"
            param_description=re.search(f"{param.name}:([^\n]+)",doc_fn)
            if param_description:
                param_description=param_description.group(1)
            else:
                raise ValueError(f"Parameter description not found for {param.name} in {doc_fn}: tool name: {name}")
            if ("list" in type_hint.lower()) and ("str" in type_hint):
                properties[param.name] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": param_description
                }
                continue
            elif 'str' in type_hint:
                json_type = "string"
            elif 'int' in type_hint:
                json_type = "integer"
            elif 'float' in type_hint:
                json_type = "number"
            elif 'bool' in type_hint:
                json_type = "boolean"
            else:
                json_type = "string"
            properties[param.name] = {
                "type": json_type,
                "description": param_description
            }
        parameters = {
            "type": "object",
            "properties": properties,
            "required": required
        }
        tool_schemas={
            "name": name,
            "description": doc.strip(),
            "input_schema": parameters
        }
        
        return tool_schemas

    @classmethod
    def get_tool_args_for_tool(self,tool_name:str,required_only:bool=False)->list[str]:
        if tool_name not in self.TOOL_LIST:
            return f"Error: tool '{tool_name}' not found"
        if not required_only: 
            return list(self.TOOL_LIST[tool_name]['input_schema']['properties'].keys())
        else:
            return self.TOOL_LIST[tool_name]['input_schema']['required']

    def get_tool_docs(self)->str:
        return '\n\n'.join([json.dumps(tool_metadata, ensure_ascii=False) for _,tool_metadata in self.TOOL_LIST.items()])

    def get_tool(self,tool_name:str):
        if tool_name not in self.TOOL_LIST:
            return f"Error: tool '{tool_name}' not found"
        tool_method = getattr(self, tool_name, None)
        if tool_method is None or not callable(tool_method):
            return f"Error: tool '{tool_name}' does not exist. Please use one of the following tools: {', '.join(self.TOOL_LIST.keys())}"
        
        return tool_method
    
    def _save(self,file_path: str, content: str)->str:
        with open(file_path, "w") as file:
            file.write(content)
        return f"File {file_path} saved successfully"

    def get_final_git_patch(self) -> str:
        '''
        Generates git diff patch containing all modifications in working directory
        Useful for capturing comprehensive change summary before finalization
        '''
        try:
            command = f"""
            cp .gitignore .gitignore.backup 2>/dev/null || true
            echo 'src/agent.py' >> .gitignore
            echo 'src/agent_runner.py' >> .gitignore
            echo '.checkpoints' >> .gitignore
            echo '.observation' >> .gitignore

            rm -rf .checkpoints
            rm -rf .observation
            git add .

            git diff --cached > .patch.txt
            cat .patch.txt

            mv .gitignore.backup .gitignore 2>/dev/null || true
            """

            output = subprocess.run(["bash", "-c", command], timeout=30, capture_output=True, text=True)
            return output.stdout
        except Exception as e:

            return f"Error generating git patch: {e}"

class FixTaskEnhancedToolManager(EnhancedToolManager):

    def __init__(self, available_tools: Optional[list[str]] = [], initial_checkpoint=None, problem_statement: str = None, should_review: bool = True):
        self.new_files_created=[]
        self.available_tools = available_tools        
        self.generated_test_files=[]
        self.initial_checkpoint=initial_checkpoint
        self.observation_dir = ".observation"
        self.problem_statement = problem_statement
        self.repo_dir = "."
        self.saved_observation_counter = 0

        if should_review:
            self.is_reviewed = False
            self.function_by_function_reviewed = False
        else:
            self.is_reviewed = True
            self.function_by_function_reviewed = True

        # Create observation directory if it doesn't exist
        os.makedirs(self.observation_dir, exist_ok=True)
        
        # Initialize file operations utility
        self.file_ops = FileOperationsUtil(new_files_created=self.new_files_created)
        
        # Initialize managers
        self.search_manager = SearchManager()
        self.file_system_manager = FileSystemManager()
        self.checkpoint_manager = CheckpointManager(checkpoint_dir=".checkpoints")
        self.test_manager = TestManager(file_ops=self.file_ops)
        self.code_edit_manager = CodeEditManager(file_ops=self.file_ops)
        self.review_manager = ReviewManager()
        
        # Set manager references in file_ops for cross-manager operations
        self.file_ops.set_managers(self.file_system_manager, self.search_manager)
        
        self.TOOL_LIST = {}

        # Check all classes in the method resolution order (MRO) to include inherited tools
        for cls in self.__class__.__mro__:
            for name, attr in cls.__dict__.items():
                if getattr(attr, "is_tool", False) and name not in self.TOOL_LIST:
                    if available_tools is not None and name not in available_tools: # if available_tools is provided, only include tools in the list
                        continue
                    self.TOOL_LIST[name] = self.__class__.tool_parsing(attr)
                
        self.tool_failure={
            k:{j:0 for j in self.Error.ErrorType.__members__} for k in self.TOOL_LIST.keys()
        }

        self.tool_invocations={
          k:0 for k in self.TOOL_LIST.keys()
        }

    def _save_large_observation(self, observation: str, tool_name: str) -> str:
        """
        Save a large observation to a file in .observation directory and return the file path.
        """
        self.saved_observation_counter += 1
        filename = f"observation_{self.saved_observation_counter}_{tool_name}_{int(time.time())}.txt"
        file_path = os.path.join(self.observation_dir, filename)
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(observation)
            return file_path
        except Exception as e:

            return f"Error: Failed to save observation: {e}"
      
    def get_final_git_patch(self) -> str:
        """
        Generate a clean unified diff (staged changes only) that tools like `patch`
        or `git apply` can consume.
        """
        try:
            # Stage modified/untracked files, excluding agent files.
            exclude = {"src/agent.py", "src/agent_runner.py"}
            # Exclude any generated test files or files modified via test generation tool
            try:
                for _p in getattr(self, "generated_test_files", []):
                    # store as relative paths similar to git ls-files output
                    exclude.add(os.path.relpath(_p))
            except Exception:
                pass

            # Exclude all files in .observation directory
            observation_dir = getattr(self, "observation_dir", ".observation")
            if os.path.exists(observation_dir):
                try:
                    for root, dirs, files in os.walk(observation_dir):
                        for file in files:
                            file_path = os.path.relpath(os.path.join(root, file))
                            exclude.add(file_path)
                except Exception:
                    pass

            # Exclude all files in .checkpoints directory
            checkpoints_dir = getattr(self, "checkpoint_dir", ".checkpoints")
            if os.path.exists(checkpoints_dir):
                try:
                    for root, dirs, files in os.walk(checkpoints_dir):
                        for file in files:
                            file_path = os.path.relpath(os.path.join(root, file))
                            exclude.add(file_path)
                except Exception:
                    pass

            # Discover modified + untracked files
            ls = subprocess.run(
                ["git", "ls-files", "-m", "-o", "--exclude-standard"],
                capture_output=True, text=True, timeout=30, check=True
            ).stdout.splitlines()

            to_add = [f for f in ls if f not in exclude]
            if to_add:
                subprocess.run(["git", "add", "--"] + to_add, check=True, timeout=30)

            # Produce a clean, parseable patch (no colors; standard unified diff).
            diff = subprocess.run(
                ["git", "diff", "--cached", "--no-color", "--unified=3"],
                capture_output=True, text=True, timeout=30, check=True
            )

            patch_text = diff.stdout or ""
            return patch_text
        except Exception as e:

            return f"Error generating git patch: {e}"

    @EnhancedToolManager.tool
    def list_directory_structure(self, file_path: str = ".", depth: int = 1) -> str:
        '''
        Lists the directory structure of the repository
        Arguments:
            file_path: the directory path to list (default: ".")
            depth: maximum depth to traverse (default: 1)
        '''
        return self.file_system_manager.list_directory_structure(file_path=file_path, depth=depth)
    
    @EnhancedToolManager.tool
    def get_file_content(self,file_path: str, search_start_line: int = None, search_end_line: int = None, search_term: str = None)->str:
       
        '''
        Retrieves file contents with optional filtering based on search term and line numbers
        Arguments:
            file_path: filesystem path to target file.
            search_start_line: optional start line number to begin extraction (1-indexed)
            search_end_line: optional end line number to end extraction (1-indexed)
            search_term: optional text pattern to filter matching lines
        '''
        return self.file_ops.get_file_content(file_path,search_start_line,search_end_line,search_term, add_line_numbers=True, limit=1000)
    
    @EnhancedToolManager.tool
    def search_in_all_files_content(self, grep_search_command: str) -> str:
        '''
        Performs grep search across all files in the codebase
        Arguments:
            grep_search_command: grep search command to locate (e.g., "grep <your grep command>").
        Output:
            locations where pattern was found with file paths and line numbers
        '''
        return self.search_manager.search_in_all_files(grep_search_command)

    @EnhancedToolManager.tool
    def search_in_file(self,file_path: str, search_term: str)->str:
        '''
        Locates text patterns within a specific file
        Arguments:
            file_path: target file for pattern matching.
            search_term: text pattern to find (e.g., "def test_function", "*SomeClass*")
        Output:
            matching locations with line numbers, or error description
        '''
        return self.search_manager.search_in_file(
            file_path=file_path, 
            search_term=search_term
        )
       
    @EnhancedToolManager.tool
    def apply_code_edit(self, file_path: str, search: str, replace: str) -> str:
        '''
        Performs targeted text replacement within source files. If there are any syntax errors in the code, it rejects the edit with an error message.
        Arguments:
            file_path: target file for modification
            search: exact text pattern to locate and replace
            replace: new text content to substitute    
        Output:
            operation status - success confirmation or detailed error with guidance
        '''
        return self.code_edit_manager.apply_code_edit(
            file_path=file_path,
            search=search,
            replace=replace
        )
    
    @EnhancedToolManager.tool
    def create_checkpoint_tool(self, checkpoint_name: str, reason: str) -> str:
        '''
        Creates a checkpoint of the current state for potential rollback. Use this before attempting risky changes or when you've made significant progress you want to preserve.
        Arguments:
            checkpoint_name: short descriptive name for the checkpoint (e.g., "before_refactor", "working_tests", "initial_fix")
            reason: brief explanation of why you're creating this checkpoint (e.g., "Before attempting complex refactoring", "Tests passing, saving progress")
        Output:
            Confirmation message with checkpoint ID
        '''
        # Get current step from metadata if available
        metadata = {
            'reason': reason,
            'step': getattr(self, '_current_step', 0),
            'tool_usage': dict(self.tool_invocations)
        }
        
        # Create COT snapshot - this will be filled by the workflow
        cot_snapshot = getattr(self, '_cot_snapshot_cache', [])
        
        return self.checkpoint_manager.create_checkpoint(
            name=checkpoint_name,
            cot_snapshot=cot_snapshot,
            metadata=metadata,
            new_files_created=self.new_files_created,
            generated_test_files=self.generated_test_files,
            tool_invocations=self.tool_invocations
        )
    
    @EnhancedToolManager.tool
    def list_checkpoints_tool(self) -> str:
        '''
        Lists all available checkpoints with their metadata. Use this to see what checkpoints are available for rollback.
        Output:
            List of checkpoints with creation time, step number, and file counts
        '''
        return self.checkpoint_manager.list_checkpoints()
    
    @EnhancedToolManager.tool
    def rollback_to_checkpoint_tool(self, checkpoint_name: str) -> str:
        '''
        Rolls back to a previously created checkpoint, restoring all file changes and state. Use this when current approach isn't working and you want to try a different strategy from a known good state.
        Arguments:
            checkpoint_name: name of the checkpoint to restore (use list_checkpoints_tool to see available checkpoints)
        Output:
            Confirmation message if successful, error message if failed
        '''
        success, message, cot_snapshot, restored_state = self.checkpoint_manager.restore_checkpoint(checkpoint_name)
        
        if success:
            # Restore tool manager state
            self.new_files_created = restored_state.get('new_files_created', [])
            self.generated_test_files = restored_state.get('generated_test_files', [])
            
            # Mark that a rollback occurred so the workflow can handle it
            self._rollback_occurred = True
            self._rollback_message = message
        
        return message

    @EnhancedToolManager.tool
    def run_code(self,content:str,file_path:str)->str:
        '''
        Runs any code. You can use this tool directly to run any test code or bug reproduction code.
        Saves the code at the given file_path and then runs it. Do not use this tool to create test or files to reproduce the error unless user has specifically asked you to create test files as part of problem statement.

        Arguments:
            content: text code to write in file
            file_path: path of the file to save the code in. This file should always be in the current working directory.
        '''
        return self.test_manager.run_code(
            content=content,
            file_path=file_path,
            generated_test_files=self.generated_test_files
        )

    @EnhancedToolManager.tool
    def think(self,thought:str)->str:
        """"Use the tool to think about something. It will not obtain new information or make any changes to the repository, but just log the thought. Use it when complex reasoning or brainstorming is needed. For example, if you explore the repo and discover the source of a bug, call this tool to brainstorm several unique ways of fixing the bug, and assess which change(s) are likely to be simplest and most effective. Alternatively, if you receive some test results, call this tool to brainstorm ways to fix the failing tests.
        Arguments:
            thought: Your thoughts.
        Output:
            Confirmation that the thought has been logged.
        """
        return "ok"

    @EnhancedToolManager.tool
    def verify_understanding(self, problem_aspect: str, your_interpretation: str) -> str:
        '''
        Validates your understanding of a problem aspect through structured questioning. Use this when you need to challenge your assumptions about what the problem is asking for or how the system should behave.
        Arguments:
            problem_aspect: specific aspect of problem you want to validate (e.g., "expected behavior when input is negative", "scope of the fix", "failure conditions")
            your_interpretation: how you currently understand this aspect - be specific and detailed
        Output:
            Structured validation questions to help you verify your understanding is correct, identify edge cases you may have missed, and consider alternative interpretations
        '''
        # Store the interpretation for tracking
        if not hasattr(self, '_understanding_validations'):
            self._understanding_validations = []

        validation_entry = {
            'aspect': problem_aspect,
            'interpretation': your_interpretation,
            'timestamp': time.time()
        }
        self._understanding_validations.append(validation_entry)

        response = f"""
## Understanding Validation for: {problem_aspect}

Your current interpretation:
{your_interpretation}

### Critical Questions to Validate Your Understanding:

1. **Boundary Cases**: What happens at the extremes?
   - What if the input is empty/null/zero?
   - What if the input is at maximum size/value?
   - What edge cases does your interpretation imply should work?

2. **Alternative Interpretations**: Could this be understood differently?
   - Is there another valid way to interpret this requirement?
   - What would happen if you're wrong about this interpretation?
   - Does the problem statement provide examples that confirm/contradict your interpretation?

3. **Testable Predictions**: What specific behaviors does your interpretation predict?
   - If your interpretation is correct, what MUST be true?
   - What observable behavior would prove your interpretation wrong?
   - Can you write a test case that validates your interpretation?

4. **Consistency Check**: Does this fit with the rest of the system?
   - Is your interpretation consistent with how similar features work?
   - Does it align with the error messages or test failures you've seen?
   - Are there existing tests that validate or contradict your interpretation?

5. **Implicit Assumptions**: What are you assuming without explicit confirmation?
   - List any assumptions embedded in your interpretation
   - Which assumptions are risky if wrong?
   - How can you validate each assumption?

### Recommended Next Steps:
- Write a simple test case that validates your interpretation
- Look for similar functionality in the codebase to see how it's handled
- Check if existing tests provide clues about expected behavior
- If still uncertain, create a minimal reproduction to test your understanding

### Validation Tracking:
You have recorded {len(self._understanding_validations)} understanding validations so far.
"""
        return response

    @EnhancedToolManager.tool
    def create_minimal_repro(self, bug_description: str, current_complexity: str, simplification_strategy: str) -> str:
        '''
        Guides creation of a minimal reproduction case to isolate the root cause. Use this when dealing with complex scenarios to strip away irrelevant details and focus on the core issue.
        Arguments:
            bug_description: current understanding of what's broken (be specific about symptoms)
            current_complexity: what makes the current test case complex (e.g., "uses 3 classes, 50 lines of setup, external dependencies")
            simplification_strategy: how you plan to simplify (e.g., "remove database, inline helper functions, use hardcoded values")
        Output:
            Structured guide for creating minimal reproduction with systematic simplification steps
        '''
        if not hasattr(self, '_minimal_repro_attempts'):
            self._minimal_repro_attempts = []

        repro_entry = {
            'bug': bug_description,
            'complexity': current_complexity,
            'strategy': simplification_strategy,
            'timestamp': time.time()
        }
        self._minimal_repro_attempts.append(repro_entry)

        response = f"""
## Minimal Reproduction Guide

### Current Situation:
**Bug**: {bug_description}
**Complexity**: {current_complexity}
**Simplification Strategy**: {simplification_strategy}

### Systematic Simplification Process:

#### Phase 1: Remove External Dependencies
- [ ] Replace file I/O with in-memory strings
- [ ] Replace database calls with mock data
- [ ] Remove network requests
- [ ] Eliminate third-party library calls where possible
- [ ] Inline imported helper functions

#### Phase 2: Reduce Input Complexity
- [ ] Use smallest possible input that triggers bug
- [ ] Replace complex data structures with simple ones
- [ ] Remove optional parameters
- [ ] Use hardcoded values instead of computed ones
- [ ] Test with single item instead of collections

#### Phase 3: Isolate Components
- [ ] Extract just the failing function
- [ ] Remove class structure if possible (use standalone function)
- [ ] Eliminate inheritance/polymorphism
- [ ] Remove error handling to see raw error
- [ ] Inline all helper functions

#### Phase 4: Binary Search Removal
For each removable piece:
1. Comment it out
2. Run the test
3. If bug still occurs: permanently remove it
4. If bug disappears: restore it and mark as essential

### Template for Minimal Repro Code:

```python
# Minimal reproduction for: {bug_description}

def minimal_test_case():
    # Setup (keep only essential parts)
    # TODO: Replace complex setup with simplest possible version

    # Action that triggers bug
    # TODO: Single line that reproduces the issue

    # Observation
    # TODO: What happens vs what should happen
    pass

if __name__ == "__main__":
    minimal_test_case()
```

### Questions to Guide Simplification:

1. **Essential vs Incidental**:
   - What is the MINIMUM code needed to see the bug?
   - Which parts are essential to reproducing vs just context?

2. **Input Minimization**:
   - What's the smallest input that fails?
   - Can you replace complex objects with primitives?

3. **Dependency Elimination**:
   - Can you reproduce without external files/databases?
   - Can you inline all function calls?

4. **Binary Search Questions**:
   - If you remove this piece, does bug still happen?
   - Can you test with half the code?

### Success Criteria:
✓ Reproduction is under 20 lines
✓ Uses no external dependencies
✓ Can be run in isolation (copy-paste into Python REPL)
✓ Clearly shows actual vs expected behavior
✓ Runs in under 1 second

### Next Steps:
1. Use `run_code` tool to test your minimal reproduction
2. Systematically remove pieces using the phases above
3. Once minimal, the root cause often becomes obvious
4. Document what pieces were essential (reveals what's actually involved)

### Tracking:
You have attempted {len(self._minimal_repro_attempts)} minimal reproduction(s) so far.
"""
        return response

    @EnhancedToolManager.tool
    def analyze_solution_tradeoffs(self, proposed_solution: str, complexity_estimate: str, risk_factors: list[str], simpler_alternatives: list[str]) -> str:
        '''
        Evaluates your proposed solution against alternatives using explicit cost-benefit analysis. Use this before implementing complex solutions to ensure you're not over-engineering.
        Arguments:
            proposed_solution: detailed description of solution you're planning to implement
            complexity_estimate: estimated complexity (e.g., "3 files, 50 lines, introduces new class")
            risk_factors: list of things that could go wrong (e.g., ["breaks existing tests", "changes public API", "adds new dependency"])
            simpler_alternatives: list of simpler approaches you've considered (e.g., ["just add null check", "reuse existing function"])
        Output:
            Structured cost-benefit analysis with recommendation on whether to proceed or simplify
        '''
        # Track solution analyses
        if not hasattr(self, '_solution_analyses'):
            self._solution_analyses = []

        analysis_entry = {
            'solution': proposed_solution,
            'complexity': complexity_estimate,
            'risks': risk_factors,
            'alternatives': simpler_alternatives,
            'timestamp': time.time()
        }
        self._solution_analyses.append(analysis_entry)

        # Calculate complexity score
        complexity_indicators = {
            'files': len([x for x in complexity_estimate.lower().split() if 'file' in x]),
            'lines': 1 if 'line' in complexity_estimate.lower() else 0,
            'classes': len([x for x in complexity_estimate.lower().split() if 'class' in x]),
            'new_concepts': len([x for x in complexity_estimate.lower().split() if 'new' in x or 'introduce' in x])
        }
        complexity_score = sum(complexity_indicators.values())

        response = f"""
## Solution Cost-Benefit Analysis

### Proposed Solution:
{proposed_solution}

### Complexity Assessment:
**Estimate**: {complexity_estimate}
**Complexity Score**: {complexity_score}/10 {'⚠️ HIGH' if complexity_score > 5 else '✓ MODERATE' if complexity_score > 2 else '✓ LOW'}

### Risk Analysis:
"""

        if risk_factors:
            for i, risk in enumerate(risk_factors, 1):
                response += f"{i}. ⚠️ {risk}\n"
        else:
            response += "No risks identified (⚠️ This might mean you haven't thought deeply enough about risks)\n"

        response += f"""
### Alternative Solutions:
"""

        if simpler_alternatives:
            for i, alt in enumerate(simpler_alternatives, 1):
                response += f"{i}. {alt}\n"
        else:
            response += "No simpler alternatives considered (⚠️ RED FLAG - always consider simpler approaches)\n"

        response += f"""
### Evaluation Framework:

#### 1. Necessity Check:
- [ ] Have you tried the simplest possible fix first?
- [ ] Is the complexity justified by the problem's inherent complexity?
- [ ] Could this be solved by reusing existing code?
- [ ] Are you solving the actual problem or a symptom?

#### 2. Reversibility:
- [ ] Can this solution be easily rolled back if it doesn't work?
- [ ] Are you creating new dependencies that will be hard to remove?
- [ ] Is this a one-way door decision?

#### 3. Test Impact:
- [ ] How many existing tests might this break?
- [ ] How easy will it be to test the new code?
- [ ] Can you test incrementally?

#### 4. Simplification Opportunities:
"""

        # Generate simplification suggestions
        if 'new class' in complexity_estimate.lower():
            response += "   - Could you use a simple function instead of a new class?\n"
        if 'new file' in complexity_estimate.lower():
            response += "   - Could you add to an existing file?\n"
        if int(complexity_estimate.split()[0]) if complexity_estimate.split()[0].isdigit() else 0 > 30:
            response += "   - Could you break this into smaller incremental changes?\n"

        response += """
### Decision Matrix:

| Factor | Proposed | Simplest Alternative | Winner |
|--------|----------|---------------------|---------|
| Lines of code | """

        response += f"{complexity_estimate} | <10 lines | ? |\n"
        response += f"| Files changed | ? | 1 | ? |\n"
        response += f"| Risk level | {len(risk_factors)} risks | Lower | ? |\n"
        response += f"| Time to implement | ? | 5 min | ? |\n"

        response += f"""
### Recommendation:

"""

        # Generate recommendation
        if complexity_score > 5:
            response += "🛑 **STOP**: This solution is complex. Strongly consider simpler alternatives first.\n\n"
            response += "**Required Actions Before Proceeding:**\n"
            response += "1. Implement the simplest alternative first\n"
            response += "2. Only if that fails, then consider this complex solution\n"
            response += "3. Break complex solution into smaller incremental steps\n"
        elif complexity_score > 2:
            response += "⚠️ **CAUTION**: Moderate complexity. Verify simpler approaches won't work.\n\n"
            response += "**Before Proceeding:**\n"
            response += "1. Confirm you've tested simpler alternatives\n"
            response += "2. Ensure you can implement incrementally\n"
            response += "3. Have a rollback plan (create checkpoint before starting)\n"
        else:
            response += "✅ **PROCEED**: Solution appears appropriately scoped.\n\n"
            response += "**Best Practices:**\n"
            response += "1. Test after each small change\n"
            response += "2. Create checkpoint before starting\n"
            response += "3. Keep the implementation as simple as described\n"

        response += f"""
### Critical Questions Before Implementing:

1. **Have you tried the dumbest thing that could possibly work?**
   - What's the most naive solution?
   - Why won't that work?

2. **Are you solving the right problem?**
   - Are you fixing the root cause or a symptom?
   - Will this fix prevent similar bugs?

3. **What's your rollback plan?**
   - How will you know if this doesn't work?
   - What's your plan B?

4. **Can you implement incrementally?**
   - What's the smallest piece you can implement and test first?
   - How will you know each piece is working?

### Tracking:
You have analyzed {len(self._solution_analyses)} solution(s) so far.

### Action Required:
Based on this analysis, should you:
- [ ] Proceed with proposed solution
- [ ] Try simpler alternative first
- [ ] Break into smaller incremental changes
- [ ] Rethink the approach entirely
"""

        return response

    @EnhancedToolManager.tool
    def finish(self):
        '''
        Signals completion of the current workflow execution
        Arguments:
            None
        '''
        if not self.is_reviewed:
            review_prompt = textwrap.dedent("""
            Before finishing the workflow, please review the following points carefully:
            - Check the whole file content you've made changes to carefully, and make sure you've fixed all the occurences of the pattern in that file.
            - Check the other files to search the pattern, and make sure you've fixed all the occurences of the pattern in those files.

            This is your current patch:
            ```
            {current_patch}
            ```
            """)
            self.is_reviewed = True
            return review_prompt.format(current_patch=self.get_final_git_patch()).strip()
            
        if not self.function_by_function_reviewed:
            feedbacks = self.review_manager.review_patch_function_by_function(self.get_final_git_patch(), self.problem_statement)
            if len(feedbacks) == 0:
                return "finish"
            
            self.function_by_function_reviewed = True
            return json.dumps(feedbacks, indent=4)

        return "finish"

    @EnhancedToolManager.tool
    def finish_find_files_to_fix(self, files: List[str]):
        '''
        Signals completion of the file finding workflow execution
        Arguments:
            files: The list of files to fix.
        '''
        self.files_to_fix = files
        return files

def _generate_metacognitive_prompt(cot, step: int, interval: int, baseline_test_status, last_metacog_step: int) -> str:
    """
    Generate a meta-cognitive reflection prompt that forces the agent to evaluate its progress.

    This makes the agent explicitly think about:
    1. Are we closer to the solution than N steps ago?
    2. What assumptions might be wrong?
    3. Should we change strategies?

    COMPLETENESS CHECK:
    1. Have you searched for ALL occurrences of the pattern you modified?
    2. Have you tested ALL operations, not just construction?
    3. Did you verify the fix works in ALL code paths?
    4. List any remaining instances that might need fixing.
    """
    import textwrap

    # Analyze recent actions to provide context
    recent_steps = cot.thoughts[last_metacog_step:] if last_metacog_step > 0 else cot.thoughts

    if not recent_steps:
        return None

    # Count tool types used
    tool_usage = {}
    error_count = 0
    for thought in recent_steps:
        if isinstance(thought.next_tool_name, list):
            for tool in thought.next_tool_name:
                tool_usage[tool] = tool_usage.get(tool, 0) + 1
        else:
            tool_usage[thought.next_tool_name] = tool_usage.get(thought.next_tool_name, 0) + 1
        if thought.is_error:
            error_count += 1

    # Check if we're stuck in a pattern
    if len(tool_usage) == 1:
        pattern_warning = f"\n⚠️  WARNING: You've only used '{list(tool_usage.keys())[0]}' tool in the last {interval} steps. This may indicate stuck behavior."
    elif len(tool_usage) == 2 and sum(tool_usage.values()) > interval * 0.8:
        pattern_warning = f"\n⚠️  WARNING: You've mostly alternated between '{list(tool_usage.keys())[0]}' and '{list(tool_usage.keys())[1]}'. This may indicate circular behavior."
    else:
        pattern_warning = ""

    # Check test progress
    test_progress_note = ""
    if baseline_test_status == "FAILED":
        test_progress_note = "\n⚠️  IMPORTANT: Tests are still failing. You have not made measurable progress on test success."
    elif baseline_test_status == "PASSED":
        test_progress_note = f"\n✓  PROGRESS: Tests passed at step {step}. Good work!"

    prompt = textwrap.dedent(f"""
    ╔════════════════════════════════════════════════════════════════════════════╗
    ║                    🧠 META-COGNITIVE CHECKPOINT (Step {step})                    ║
    ╚════════════════════════════════════════════════════════════════════════════╝

    You have now completed {interval} steps since the last reflection (steps {last_metacog_step} to {step}).

    📊 ACTIVITY SUMMARY:
    • Tools used: {', '.join(f'{k}({v})' for k, v in tool_usage.items())}
    • Errors encountered: {error_count}/{len(recent_steps)} steps{pattern_warning}{test_progress_note}

    🔍 MANDATORY REFLECTION - Answer these questions in your next_thought:

    1. PROGRESS CHECK:
       → Am I measurably closer to solving this problem than {interval} steps ago?
       → What concrete evidence do I have of progress? (e.g., "tests now pass", "found root cause", "reproduced bug")
       → If NO clear progress: what assumption was WRONG?

    2. STRATEGY EVALUATION:
       → Is my current approach working, or am I stuck in a loop?
       → Have I been doing the same type of actions repeatedly without new insights?
       → Should I try a completely different strategy?

    3. NEXT DECISION:
       → What is the ONE most important thing to do next?
       → Why is this more important than other options?
       → What will I learn from this action that I don't already know?

    ⚡ CRITICAL: If you are NOT making progress, you MUST change your approach.
    Consider: reading different files, using different tools, testing different hypotheses,
    or using rollback_to_checkpoint_tool to return to a known good state.

    Your next next_thought should briefly address these reflection points before taking action.
    """).strip()

    return prompt

def fix_task_solve_workflow(problem_statement: str, *, timeout: int, run_id_1: str, enhancement: str, n_max_steps = MAX_FIX_TASK_STEPS, should_review: bool = True, initial_checkpoint=None) -> tuple[str, List[str], List[str]]:
    global run_id
    run_id=run_id_1
    cot=EnhancedCOT(latest_observations_to_keep=LATEST_OBSERVATIONS_TO_KEEP, summarize_batch_size=SUMMARIZE_BATCH_SIZE)
    tool_manager=FixTaskEnhancedToolManager(
        available_tools=[
            "get_file_content",
            "search_in_all_files_content",
            "search_in_file",
            "apply_code_edit",
            "create_checkpoint_tool",
            "list_checkpoints_tool",
            "rollback_to_checkpoint_tool",
            "run_code",
            "run_code",
            "think",
            "verify_understanding",
            "create_minimal_repro",
            "analyze_solution_tradeoffs",
            "finish"
        ],
        should_review=should_review,
        initial_checkpoint=initial_checkpoint,
        problem_statement=problem_statement
    )

    system_prompt = FIX_TASK_SYSTEM_PROMPT.format(tools_docs=tool_manager.get_tool_docs(), problem_statement=problem_statement,format_prompt=FORMAT_PROMPT)
    enhanced_problem = problem_statement
    if enhancement:
        enhanced_problem = problem_statement + "\n\n---\n\n# Enhanced Problem Analysis\n\n" + enhancement
    
    instance_prompt = FIX_TASK_INSTANCE_PROMPT_TEMPLATE.format(problem_statement=enhanced_problem)
    
    return execute_agent_workflow(
        cot,
        tool_manager,
        system_prompt,
        instance_prompt,
        n_max_steps,
        timeout,
        models=[GLM_MODEL_NAME, KIMI_MODEL_NAME],
        log_prefix="FIX_TASK_WORKFLOW",
        save_observation_to_file_token_threshold=30000
    )

def execute_agent_workflow(cot: EnhancedCOT, tool_manager: EnhancedToolManager, system_prompt: str, instance_prompt: str, n_max_steps: int, timeout: int, models: list[str] = [GLM_MODEL_NAME, KIMI_MODEL_NAME], log_prefix: str = 'AGENT', finish_tool_name="finish", reject_observation_token_threshold: int = 50000, save_observation_to_file_token_threshold: int = 4000) -> str:
    global run_id

    start_time = time.time()
    logs: List[str] = []

    raw_text = ""
    total_attempts = 0
    error_counter = {}
    next_thought = None
    next_tool_name = None
    next_tool_args = None
    
    logs.append(f"cwd: {os.getcwd()}")
    modified_files = set()
    files_with_syntax_errors = set()
    
    tool_manager.checkpoint_manager.create_checkpoint(
        name="initial_state",
        cot_snapshot=[],
        metadata={'step': 0, 'reason': 'Initial state before any changes', 'auto': True},
        new_files_created=tool_manager.new_files_created,
        generated_test_files=tool_manager.generated_test_files,
        tool_invocations=tool_manager.tool_invocations
    )
    
    consecutive_test_failures = 0
    last_successful_checkpoint = "initial_state"

    metacog_checkpoint_interval = 15  # Reflect every 15 steps
    last_metacog_step = 0
    baseline_test_status = None
    
    current_model_index = 0
    selected_model = models[current_model_index]
    
    for step in range(n_max_steps):
        elapsed_time = time.time() - start_time
        cost_usage = EnhancedNetwork.get_cost_usage()

        if cost_usage.get('used_cost_usd', 0) > cost_usage.get('max_cost_usd', 0):
            print("[COST_LIMIT_REACHED]")
            break

        if time.time() - start_time > timeout:
            print("[TIMEOUT_REACHED]")
            cot.add_action(EnhancedCOT.Action(next_thought="global timeout reached",next_tool_name="",next_tool_args={},observation="",is_error=True,inference_error_counter={},request_data=[]))
            break

        print("[BUILD_MESSAGES]")
        messages: List[Dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instance_prompt},
            ]
        messages.extend(cot.to_str())

        # META-COGNITIVE CHECKPOINT: Periodic self-reflection
        if step > 0 and (step - last_metacog_step) >= metacog_checkpoint_interval:
            metacog_prompt = _generate_metacognitive_prompt(
                cot=cot,
                step=step,
                interval=metacog_checkpoint_interval,
                baseline_test_status=baseline_test_status,
                last_metacog_step=last_metacog_step
            )
            if metacog_prompt:
                messages.append({"role": "system", "content": metacog_prompt})
                last_metacog_step = step

        messages.append({"role": "system", "content": STOP_INSTRUCTION})
        
        # Adaptive temperature and model selection strategy
        temperature = 0.0        
        
        if cot.is_thought_repeated():

            last_thought = cot.thoughts[-1]
            messages.append({"role": "user", "content": DO_NOT_REPEAT_TOOL_CALLS.format(previous_response=f"next_tool_name:{last_thought.next_tool_name}\n next_tool_args:{last_thought.next_tool_args}")})
            
            # Progressive temperature scaling
            if cot.repeated_thoughts == 1:
                temperature = 0.2
            elif cot.repeated_thoughts == 2:
                temperature = 0.4
            elif cot.repeated_thoughts == 3:
                temperature = 0.6
            else:
                temperature = min(0.7 + (cot.repeated_thoughts - 3) * 0.05, 0.9)
            
            # Model rotation after 2 repeated thoughts
            if cot.repeated_thoughts >= 2:
                # Use deterministic rotation instead of random
                model_idx = (cot.repeated_thoughts - 2) % len(models)
                selected_model = models[model_idx]
        # Also adapt if agent is stuck after many steps
        
        elif step > 200 and step % 50 == 0:
            temperature = 0.3
        
        # Track inference time and switch models if slow
        print("[INFERENCE_START]")
        inference_start_time = time.time()
        try:
            # Pass all available models to enable automatic switching on 504 errors
            # Start with selected_model, then fall back to other models
            models_to_try = [selected_model] + [m for m in models if m != selected_model]
            next_thought, next_tool_name, next_tool_args, raw_text, total_attempts, error_counter, messages, used_model = EnhancedNetwork.inference(
                messages,
                model=models_to_try,
                run_id=run_id,
                temperature=temperature
            )
            inference_duration = time.time() - inference_start_time
            print("[INFERENCE_DONE]")
            # Update selected_model to the one that was actually used
            selected_model = used_model
        except Exception as e:
            print("[INFERENCE_ERROR]")
            inference_duration = 0

        # Handle both single and multiple tool calls
        tool_names_list = next_tool_name if isinstance(next_tool_name, list) else [next_tool_name]
        tool_args_list = next_tool_args if isinstance(next_tool_args, list) else [next_tool_args]
        tool_manager._current_step = step
        tool_manager._cot_snapshot_cache = [
            {
                'thought': t.next_thought,
                'tool': t.next_tool_name,
                'args': str(t.next_tool_args)[:200],
                'success': not t.is_error
            }
            for t in cot.thoughts[-10:]
        ]
        
        all_observations = []
        all_successful = True
        
        for idx, (tool_name, tool_args) in enumerate(zip(tool_names_list, tool_args_list)):
            try:
                if '"' in tool_name or "'" in tool_name:
                    tool_name = tool_name.replace('"','').replace("'","")

                observation = tool_manager.get_tool(tool_name)(**tool_args) if tool_args else tool_manager.get_tool(tool_name)()
                if tool_name == "apply_code_edit" and tool_args and "file_path" in tool_args:
                    file_path = tool_args["file_path"]
                    if "ok, code edit applied successfully" in str(observation).lower():
                        modified_files.add(file_path)
                    elif "syntax error" in str(observation).lower():
                        files_with_syntax_errors.add(file_path)
                

                estimated_tokens = Utils.count_tokens(str(observation))
                if estimated_tokens > reject_observation_token_threshold:
                    observation = f"Error: Tool output from '{tool_name}' exceeded token limit ({estimated_tokens} tokens > 50000 tokens limit). The response is too large to process. Please use more specific queries, target smaller file ranges, or break the request into smaller operations."
                elif estimated_tokens > save_observation_to_file_token_threshold:
                    observation_path = tool_manager._save_large_observation(str(observation), tool_name)
                    observation = f"Tool output from `{tool_name}` exceeded token limit ({estimated_tokens} tokens > {save_observation_to_file_token_threshold} tokens limit). The full output has been saved to: {observation_path}. You can read this file using the get_file_content tool if needed."

                all_observations.append(observation)
                
            except EnhancedToolManager.Error as e:
                error_msg = f"Tool {idx+1} ({tool_name}) error: {e.message}"
                all_observations.append(error_msg)
                all_successful = False
                
            except Exception as e:
                import traceback
                error_traceback = traceback.format_exc()
                error_msg = f"Tool {idx+1} ({tool_name}) exception: {str(e)}\n{error_traceback}"
                all_observations.append(error_msg)
                all_successful = False
        
        # Combine observations
        print("[COMBINE_OBSERVATIONS]")
        if len(all_observations) == 1:
            combined_observation = all_observations[0]
        else:
            combined_observation = "\n\n--- Tool Call Results ---\n" + "\n\n".join([
                f"Tool {i+1} ({tool_names_list[i]}):\n{obs}"
                for i, obs in enumerate(all_observations)
            ])

        # Store in COT (errors already handled in the loop above)
        print("[ADD_TO_COT]")
        cot.add_action(EnhancedCOT.Action(
            next_thought=next_thought,
            next_tool_name=next_tool_name,  # Keep original format (list or single)
            next_tool_args=next_tool_args,
            observation=combined_observation,
            is_error=not all_successful,
            raw_response=raw_text,
            total_attempts=total_attempts,
            inference_error_counter=error_counter,
            request_data=messages
        ))
        if len(modified_files) > 0 and len(modified_files) % 3 == 0 and all_successful:
            multi_file_checkpoint_name = f"multi_file_{len(modified_files)}_files_step_{step}"
            if multi_file_checkpoint_name not in tool_manager.checkpoint_manager.checkpoints:
                tool_manager.checkpoint_manager.create_checkpoint(
                    name=multi_file_checkpoint_name,
                    cot_snapshot=tool_manager._cot_snapshot_cache,
                    metadata={
                        'step': step,
                        'reason': f'Multi-file milestone - {len(modified_files)} files modified',
                        'auto': True,
                        'multi_file': True,
                        'files_modified': len(modified_files),
                        'modified_files_list': list(modified_files)
                    },
                    new_files_created=tool_manager.new_files_created,
                    generated_test_files=tool_manager.generated_test_files,
                    tool_invocations=tool_manager.tool_invocations
                )
                
        # 2. Automatic rollback after multiple consecutive test failures
        if consecutive_test_failures >= 3 and last_successful_checkpoint != "initial_state":
            # Add a system message suggesting rollback (don't force it, let agent decide)
            rollback_suggestion = f"\n\nSYSTEM SUGGESTION: You've had {consecutive_test_failures} consecutive test failures. Consider using rollback_to_checkpoint_tool('{last_successful_checkpoint}') to return to the last known working state and try a different approach."
            combined_observation += rollback_suggestion
            consecutive_test_failures = 0  # Reset counter after suggestion
        
        # 3. Create periodic checkpoints at major milestones
        if step > 0 and step % 50 == 0 and all_successful:
            checkpoint_name = f"milestone_step_{step}"
            tool_manager.checkpoint_manager.create_checkpoint(
                name=checkpoint_name,
                cot_snapshot=tool_manager._cot_snapshot_cache,
                metadata={
                    'step': step,
                    'reason': f'Automatic milestone checkpoint at step {step}',
                    'auto': True,
                    'milestone': True
                },
                new_files_created=tool_manager.new_files_created,
                generated_test_files=tool_manager.generated_test_files,
                tool_invocations=tool_manager.tool_invocations
            )
        
        if hasattr(tool_manager, '_rollback_occurred') and tool_manager._rollback_occurred:
            tool_manager._rollback_occurred = False
            consecutive_test_failures = 0
        
        if finish_tool_name in tool_names_list:
            print(f"[FINISH_CALLED] {finish_tool_name}")
            if finish_tool_name == "finish_find_files_to_fix":
                for name, obs in zip(tool_names_list, all_observations):
                    if name == finish_tool_name:
                        return obs
            elif finish_tool_name == "finish":
                for name, obs in zip(tool_names_list, all_observations):
                    if name == finish_tool_name:
                        if obs != "finish":
                            break
                        return tool_manager.get_final_git_patch()
    return tool_manager.get_final_git_patch()
 
def process_fix_task(input_dict: Dict[str, Any], enhancement: str):
    """Main entry point for task processing and code modification.

    Parameters
    ----------
    input_dict : dict
        Configuration dictionary containing the task specification.
        Required key: 'problem_statement' with task details.
        Optional keys: 'run_id', 'instance_id' for tracking purposes.
    """
    global run_id
    # setting environment to include current working directory and lib directory
    problem_text = input_dict.get("problem_statement")
    if not problem_text:
        raise ValueError("input_dict must contain 'problem_statement'.")
    timeout = int(os.getenv("AGENT_TIMEOUT", str(DEFAULT_TIMEOUT)))
    logs = []
    patch_text = ""  # Initialize to avoid UnboundLocalError
    repo_path = os.getenv("REPO_PATH", "/sandbox/repo")
    repod_dir = repo_path.split('/')[-1]
    if os.path.exists(repod_dir):
        os.chdir(repod_dir)
    set_env_for_agent()
    cwd = os.getcwd()
    try:
        patch_text= fix_task_solve_workflow(
            problem_text,
            timeout = timeout - 60,
            run_id_1 = run_id,
            enhancement = enhancement
        )
        os.system("git reset --hard")
    except Exception as e:
        error_info = f"Error: {e}, {traceback.format_exc()}"
        logs.append(error_info)
    finally:
        os.chdir(cwd)
    return patch_text

# ============= Create Task Related Functions =============

def extract_and_write_files(initial_solution: str, base_dir: str = ".") -> list:
    def extract_file_names_using_llm(initial_solution: str) -> list:
        retry = 0
        while retry < 5:
            try:
                file_names_prompt = f"""
                Extract the file names from the initial solution. Return only the file names in a list only.
                This is the initial solution:
                ```
                {initial_solution}
                ```
                Return only the file names in a list.
                Example:
                ```
                ["a.py", "b.js"]
                ```
                """
                result, _ = EnhancedNetwork.make_request(messages=[{"role": "user", "content": file_names_prompt}], model=QWEN_MODEL_NAME)
                return json.loads(result.replace("```json", "").replace("```", "").strip())
            except Exception as e:
                retry += 1
                time.sleep(3)
        return []
    if not initial_solution.strip():
        return []
    file_names = extract_file_names_using_llm(initial_solution)
    created_files = []
    current_file, content = None, []

    def write_file():
        if current_file and content:
            path = os.path.join(base_dir, current_file)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                file_content = '\n'.join(content)
                file_content = file_content.rstrip() + '\n' if file_content.strip() else file_content
                f.write(file_content)
            created_files.append(path)
            print(f"Created file: {path}")
    filename_set = set(file_names)
    for fname in file_names:
        filename_set.add(fname.split('/')[-1])
    for line in initial_solution.split('\n'):
        stripped = line.strip()
        if stripped in filename_set:
            write_file()
            current_file = next((f for f in file_names if f == stripped or f.endswith('/' + stripped) or f.split('/')[-1] == stripped), stripped)
            current_file, content = current_file, []
        elif current_file:
            content.append(line)
    write_file()
    return created_files

def clean_code_response(response: str) -> str:
    """Clean code response by removing markdown code blocks for any language"""
    response = response.strip()
    response = re.sub(r'^```[\w-]*\n?', '', response, count=1)
    response = response.removesuffix('```').strip()
    return response

def is_all_tests_passed(output: str) -> bool:
    check_all_tests_passed_prompt = """
    Check the test output and tell me if all the tests passed successfully or there is any failure or error.
    This is the output:
    ```
    {output}
    ```
    Return only "true" or "false".
    """
    retry = 1
    while retry < 5:
        try:
            response = EnhancedNetwork.make_request(messages=[{"role": "user", "content": check_all_tests_passed_prompt.format(output=output)}], model=QWEN_MODEL_NAME)
            if isinstance(response, tuple):
                result, _ = response
            else:
                result = response
            print(f"[IS_ALL_TESTS_PASSED]: {result}")
            if result.lower() == "true":
                return True
            else:
                return False
        except Exception as e:
            print(f"[IS_ALL_TESTS_PASSED] Exception: {e}")
            retry += 1
            time.sleep(2)
    return False

def verify_solution_completeness(problem_statement: str, solution: str, test_cases: str, test_results: str = "") -> tuple[bool, str]:
    """
    Use LLM to verify if the solution is complete and comprehensive.
    Checks if solution addresses all requirements, handles edge cases, and if tests are sufficient.
    
    Arguments:
        problem_statement: The original problem statement
        solution: The generated solution code
        test_cases: The generated test cases
        test_results: Optional test execution results
    
    Returns:
        Tuple of (is_complete: bool, feedback: str) where feedback contains the reason for rejection or acceptance
    """
    VERIFIER_PROMPT = textwrap.dedent("""
    You are an expert code reviewer and test analyst. Your task is to verify if a solution is complete, comprehensive, and production-ready.
    
    Analyze the following:
    1. **Solution Completeness**: Does the solution address ALL requirements in the problem statement?
    2. **Test Coverage**: Are the test cases comprehensive enough? Do they cover:
       - Normal cases
       - Edge cases (boundary conditions, empty inputs, extreme values)
       - Error cases (invalid inputs, error handling)
       - All functionality mentioned in the problem statement
    3. **Solution Quality**: Is the solution robust and handles edge cases properly?
    4. **Missing Requirements**: Are there any requirements from the problem statement that are not addressed by the solution or tests?
    5. **Unnecessary Constraints**: Does the solution add constraints or requirements that are NOT in the problem statement?
    6. **Specification Adherence**: Does the solution follow the specification exactly without over-engineering?
    
    # Attention to Detail
    Pay close attention to subtle differences and small nuances that can cause failures:
    - Verify the exact input format expected by functions 
    - Check how test cases call your code versus how you're testing it - there may be format mismatches
    - Small differences in data representation, parameter types, or function signatures can cause all tests to fail even if logic appears correct

    # Code should follow excellent Basic Software Engineering Principles 
    - When input is invalid, the function should return an error message or raise an exception, instead of silently failing or returning incorrect results.
    - Validate all inputs and fail gracefuly on invalid ones.
    - Make error conditions visible, not hidden in the code.
    - Follow the spec exactly.

    
    Problem Statement:
    {problem_statement}
    
    Generated Solution:
    {solution}
    
    Generated Test Cases:
    {test_cases}
    
    {test_results_section}
    
    Respond with ONLY one of the following:
    - "ACCEPT" if the solution is complete, comprehensive, and production-ready
    - "REJECT: [specific reason]" if the solution is incomplete, missing edge cases, adds unnecessary constraints, or tests are insufficient
    
    Be strict: Only accept if you are confident the solution handles all requirements and edge cases comprehensively without adding unnecessary constraints.
    """).strip()
    
    test_results_section = ""
    if test_results:
        test_results_section = f"Test Execution Results:\n{test_results}"
    else:
        test_results_section = "Note: Test execution results not provided."
    
    retry = 0
    selected_model = QWEN_MODEL_NAME
    while retry < 5:
        try:
            messages = [
                {"role": "system", "content": "You are an expert code reviewer. Analyze solutions and tests for completeness and quality."},
                {"role": "user", "content": VERIFIER_PROMPT.format(
                    problem_statement=problem_statement,
                    solution=solution[:5000],  # Truncate if too long
                    test_cases=test_cases[:5000],  # Truncate if too long
                    test_results_section=test_results_section
                )}
            ]
            
            response, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
            response_original = response.strip()
            response_upper = response_original.upper()
            
            if response_upper.startswith("ACCEPT"):
                feedback = response_original.replace("ACCEPT", "").strip()
                if not feedback:
                    feedback = "Solution is complete, comprehensive, and production-ready."
                print(f"[VERIFIER] Solution accepted as complete and comprehensive: {feedback}")
                return True, feedback
            elif response_upper.startswith("REJECT"):
                # Extract the reason after "REJECT:" or "REJECT"
                feedback = response_original
                if ":" in feedback:
                    feedback = feedback.split(":", 1)[1].strip()
                else:
                    feedback = feedback.replace("REJECT", "").strip()
                if not feedback:
                    feedback = "Solution is incomplete, missing edge cases, or tests are insufficient."
                print(f"[VERIFIER] Solution rejected: {feedback}")
                return False, feedback
            else:
                # If response is unclear, be conservative and reject
                feedback = f"Unclear verifier response: {response_original}"
                print(f"[VERIFIER] Unclear response, rejecting: {feedback}")
                return False, feedback
                
        except Exception as e:
            print(f"[VERIFIER] Error during verification: {e}")
            retry += 1
            if retry < 5:
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                if other_models:
                    selected_model = other_models[random.randint(0, len(other_models) - 1)]
                time.sleep(2)
            else:
                return False, f"Verifier error after {retry} attempts: {str(e)}"
    
    return False, "Verifier failed after all retry attempts"


def extract_core_concepts_for_search(problem_statement: str) -> dict:
    """Extract core concepts"""
    EXTRACT_CONCEPTS_PROMPT = textwrap.dedent(
        """
        You are an expert at analyzing programming problems and extracting their core concepts.
        Your task is to identify the fundamental concepts and domain of the problem using the exact terminology from the problem statement.
        
        Rules:
        1. Identify the core domain related to the problem statement.
        2. Extract key algorithmic concepts related to the problem statement.
        3. Identify common edge cases that similar problems typically have
        4. Can use synonyms, related terms, or broader categories instead of exact words from the problem
        5. Focus on what types of inputs/outputs and validation might be needed
        
        Return a JSON object with:
        - "search_terms": array of 2-4 search terms
        - "domain": the problem domain in general terms
        - "common_edge_cases": array of typical edge cases for this type of problem
        
        """
    )
    retry = 0
    selected_model = GLM_MODEL_NAME
    while retry < 5:
        try:
            messages = [
                {"role": "system", "content": EXTRACT_CONCEPTS_PROMPT},
                {"role": "user", "content": f"Problem Statement:\n{problem_statement}"}
            ]
            response, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL)
            if json_match:
                try:
                    concepts = json.loads(json_match.group(0))
                    if isinstance(concepts, dict) and "search_terms" in concepts:
                        return concepts
                except json.JSONDecodeError:
                    code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                    if code_block_match:
                        try:
                            concepts = json.loads(code_block_match.group(1))
                            if isinstance(concepts, dict) and "search_terms" in concepts:
                                return concepts
                        except json.JSONDecodeError:
                            pass
            return {"search_terms": [], "domain": "", "common_edge_cases": []}
        except Exception as e:
            print(f"Concept extraction failed (retry {retry}): {e}")
            retry += 1
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(1)
    return {"search_terms": [], "domain": "", "common_edge_cases": []}

def search_for_similar_problems(concepts: dict) -> str:
    """Search for similar problems and their test cases using LLM-based knowledge."""
    if not concepts.get("search_terms"):
        return ""
    
    SEARCH_EDGE_CASES_PROMPT = textwrap.dedent(
        """
        You are an expert at identifying edge cases for programming problems.
        Based on the problem domain and common patterns, generate a comprehensive list of edge cases that similar problems typically need to handle.
        
        Think comprehensively about edge cases including:
            - Invalid or malformed inputs that don't match expected patterns
            - Incomplete sequences or data that cannot be fully processed
            - Boundary conditions (empty inputs, single elements, maximum sizes)
            - Invalid combinations that should throw errors
            - Partial processing scenarios where valid portions should be processed before invalid ones
            - Error handling for unrecognized or out-of-specification inputs
        Return a JSON array of edge case descriptions, each as a string.
        """
    )
    
    try:
        domain = concepts.get("domain", "")
        search_terms_str = ", ".join(concepts.get("search_terms", []))
        messages = [
            {"role": "system", "content": SEARCH_EDGE_CASES_PROMPT},
            {"role": "user", "content": f"Problem domain: {domain}\nRelated concepts: {search_terms_str}\n\nGenerate comprehensive edge cases that similar problems typically handle."}
        ]
        response, _ = EnhancedNetwork.make_request(messages, model=QWEN_MODEL_NAME, temperature=0.3)
        
        json_match = re.search(r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]', response, re.DOTALL)
        if json_match:
            try:
                edge_cases = json.loads(json_match.group(0))
                if isinstance(edge_cases, list) and edge_cases:
                    return "\n".join([f"- {case}" for case in edge_cases[:10]])
            except json.JSONDecodeError:
                code_block_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL)
                if code_block_match:
                    try:
                        edge_cases = json.loads(code_block_match.group(1))
                        if isinstance(edge_cases, list) and edge_cases:
                            return "\n".join([f"- {case}" for case in edge_cases[:10]])
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        print(f"Edge case generation failed: {e}")
    
    return ""


def generate_initial_solution(problem_statement: str, code_skeleton: str, temperature: float = 0.7) -> str:
    print(f"Temperature in generate_initial_solution: {temperature}")
    concepts = extract_core_concepts_for_search(problem_statement)
    print(f"Concepts in generate_initial_solution: \n {concepts}")
    search_results = search_for_similar_problems(concepts)
    print(f"Search results in generate_initial_solution: \n {search_results}")
    edge_case_guidance = ""
    if concepts.get("common_edge_cases"):
        edge_case_guidance = f"\n\n**Common Edge Cases to Consider (based on similar problems):**\n"
        for i, case in enumerate(concepts.get("common_edge_cases", []), 1):
            edge_case_guidance += f"{i}. {case}\n"
    
    if search_results:
        edge_case_guidance += f"\n**Additional Edge Cases from Similar Problems:**\n{search_results[:500]}\n"
    
    GENERATE_SOLUTION_WITH_MULTI_STEP_REASONING_PROMPT = textwrap.dedent(
        """
        You are an expert software engineer. Your task is to generate a complete, working solution for the given problem statement.
        Strict Requirements:
        1. Output the full content of files along with their file names. You **MUST** output the **file name** along with file content.
        2. Do not include explanations, comments, or markdown formatting in the main code.
        3. Use only standard libraries and frameworks (no external libraries).
        4. Implement all required classes and functions exactly with the same names as in the initial code stub.
        5. You may add helper functions or classes if needed, but do not remove or rename the original ones.
        6. Ensure the solution handles all edge cases, validates inputs, and produces correct outputs.
        7. The solution must be executable as-is with no placeholders or TODOs.
        8. **IMPORTANT**: Add clear comments above each edge case handling section to identify which specific edge case is being addressed. Use the format: `# Edge Case: [description of the edge case]`
        9. **IMPORTANT**: Always handle input flexibly—detect input in any format, and convert or preprocess accordingly so your code works for any valid input format.
        10. **IMPORTANT**: Add a comment at the end of each function/class that lists all edge cases handled, using the format: `# Handled Edge Cases: [list of edge cases]`

        Return only the final code.
        Response Examples:
        ```python
        a.py
        {{content}}
        b.py
        {{content}}
        ```
        """
    ) + edge_case_guidance
    
    INFINITE_LOOP_CHECK_PROMPT = textwrap.dedent(
        """
        You are an expert code reviewer specializing in infinite loop detection and prevention. Your task is to analyze the generated code for potential infinite loops and provide a corrected version if issues are found.
        CRITICAL INFINITE LOOP DETECTION:
        1. Check for while True: loops without guaranteed exit conditions
        2. Verify all while loops have clear termination conditions
        3. Ensure recursive functions have proper base cases
        4. Look for loops that depend on external state that might never change
        5. Check for patterns that could lead to infinite iteration
        If you find potential infinite loops:
        - Provide a corrected version of the code
        - Ensure all loops have finite termination conditions
        - Add reasonable iteration limits or timeout mechanisms where appropriate
        If no infinite loops are detected:
        - Return the original code unchanged
        STRICT REQUIREMENT: Return the final code along with file names. Do not include any explanations, comments, or additional text.
        example:
        ```python
        a.py
        {{content}}
        b.py
        {{content}}
        ```
        """
    )
    
    retry = 0
    code_generation_messages = [
        {"role": "system", "content": GENERATE_SOLUTION_WITH_MULTI_STEP_REASONING_PROMPT},
        {
            "role": "user",
            "content": f"Problem Statement:\n{problem_statement}\n\nInitial files:\n{code_skeleton}\nGenerate the complete and correct implementation in files.\n\nSTRICT REQUIREMENT: - You **MUST** output the **file name** along with file content.\nexample:\n```python\na.py\ncontents of a.py\n\nb.py\ncontents of b.py\n```",
        },
    ]
    selected_model = QWEN_MODEL_NAME
    print("[GENERATE_INITIAL_SOLUTION] Requesting code generation from model")
    while retry < 10:
        try:
            result = EnhancedNetwork.make_request(
                code_generation_messages,
                model=selected_model,
                temperature=temperature
            )
            if isinstance(result, tuple):
                code_response, _ = result
            else:
                code_response = result
            loop_check_messages = [
                {"role": "system", "content": INFINITE_LOOP_CHECK_PROMPT},
                {
                    "role": "user",
                    "content": f"Generated Code:\n{code_response}\n\nAnalyze this code for potential infinite loops and provide a corrected version if any issues are found. Return ONLY the final code.",
                },
            ]
            result2 = EnhancedNetwork.make_request(loop_check_messages, model=selected_model)
            if isinstance(result2, tuple):
                loop_check_response, _ = result2
            else:
                loop_check_response = result2
            solution = clean_code_response(loop_check_response)
            return solution
        except Exception as e:
            retry += 1
            time.sleep(2)
    if retry >= 10:
        return ""
    return ""

def generate_single_testset(problem_statement: str, files_to_test: str, code_skeleton: str, temperature: float = 0.0) -> str:
    """Generate a single test set and return testcode as string"""
    GENERATE_TESTCASES_PROMPT = textwrap.dedent(
        """
        You are an expert testcase developer.
            Important points:-
            - Follow the best practices and conventions of the language of the code skeleton.
            - you have generation limit of 2048 tokens. Hence you must stop generating more test cases when you are near the limit.
            - If you get syntax error, check if last assistant response was truncated. If yes, then skip last couple of test cases to fit in.
            - Use the only built-in testing framework for the language of the code skeleton. **MUST** use the built-in testing framework.
                - For python, use `unittest` to write a test.
                - For javascript, **MUST** use **`node:test` and `node:assert`** to write a test.
                - For other languages, use built-in test frameworks as well.
            You must respond directly with the test cases in the following format.
            =========TEST_CASES
            <<test cases>>
            Do not include anything else. For Example (JavaScript):
            =========TEST_CASES
            import { test } from 'node:test';
            import assert from 'node:assert/strict';
            import { main_func } from './main_module.js';
            test('main_func should return expected output', () => {
                assert.strictEqual(main_func(), 'expected_output');
            });
        """
    )
    retry = 0
    test_generation_messages = [
        {
            "role": "system",
            "content": GENERATE_TESTCASES_PROMPT
        },
        {
            "role": "user",
            "content": f"Problem Statement:\n{problem_statement}\n\nFiles To Test: {files_to_test}\n\nCode skeleton: \n{code_skeleton}\n\nGenerate the complete and correct testcases.\n\nSTRICT REQUIREMENT: You **MUST** output the **file name** along with file content.\nexample:\n```python\ntest_a.py\ncontents of test_a.py\n\ntest_b.py\ncontents of test_b.py\n```\n```javascript\ntest_a.js\ncontents of test_a.js\n\ntest_b.js\ncontents of test_b.js\n```"
        }
    ]
    selected_model = QWEN_MODEL_NAME
    while retry < 10:
        try:
            result = EnhancedNetwork.make_request(
                test_generation_messages,
                model=selected_model,
                temperature=temperature
            )
            if isinstance(result, tuple):
                testcode_response, _ = result
            else:
                testcode_response = result
            testcases = clean_code_response(testcode_response)
            if not testcases or not testcases.strip():
                retry += 1
                continue
            lines = testcases.split("\n")
            if not lines or len(lines) == 0:
                retry += 1
                test_generation_messages.append({"role": "assistant", "content": testcode_response})
                test_generation_messages.append({"role": "user", "content": f"Include file name in the response. example:\n```python\ntest_a.py\n{{content}}\n\ntest_b.py\n{{content}}\n```\n```javascript\ntest_a.js\n{{content}}\n\ntest_b.js\n{{content}}\n```"})
                continue
            return testcases
        except Exception as e:
            retry += 1
            print(f"Exception in generate_single_testset: {e}")
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            if other_models:
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(2)
    return ""

def basic_approach(code_skeleton: str, problem_statement: str, temperature: float = 0.0, previous_feedback: str = "") -> tuple[str, str] | tuple[None, None]:
    """Core approach for generating solutions and test cases with timing tracking."""
    attempt_start_time = time.time()
    
    if previous_feedback:
        problem_statement = f"{problem_statement}\n\n--- Previous Iteration Feedback ---\n{previous_feedback}\n\nPlease address the feedback in your solution and ensure comprehensive test coverage."
    
    # Generate initial solution
    solution_gen_start = time.time()
    initial_solution = generate_initial_solution(problem_statement, code_skeleton, temperature)
    solution_gen_time = time.time() - solution_gen_start
    print(f"================ Temperature in initial solution: {temperature} ==================")
    print(f"[TIMING] Solution generation took {solution_gen_time:.2f}s")
    print(f"initial solution: \n {initial_solution}")
    if not initial_solution:
        return (None, None, "")
    
    created_files = extract_and_write_files(initial_solution)
    print(f"="*100)
    print(f"Created files in basic_approach: {created_files}")
    
    # Generate test cases
    test_gen_start = time.time()
    test_cases = generate_single_testset(problem_statement, str(created_files), code_skeleton, temperature)
    test_gen_time = time.time() - test_gen_start
    print(f"=============== Temperature in generate_single_testset: {temperature} ====================")
    print(f"[TIMING] Test generation took {test_gen_time:.2f}s")
    print(f"Test cases in basic_approach: {test_cases}")
    if not test_cases:
        return (None, None, "")
    
    test_files = extract_and_write_files(test_cases)
    all_test_results = []
    all_tests_passed = True
    
    # Execute tests
    test_exec_start = time.time()
    for file in test_files:
        print(f"Test file in basic_approach: {file}")
        try:
            run_command = get_run_command_for_file(file)
            print(f"Run command in basic_approach: {run_command}")
            test_file_start = time.time()
            result = subprocess.run(
                run_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )
            test_file_time = time.time() - test_file_start
            print(f"[TIMING] Test execution for {file} took {test_file_time:.2f}s")
            all_test_results.append(f"Test file: {file}\n{result.stdout}")
            
            if not is_all_tests_passed(result.stdout):
                all_tests_passed = False
                test_exec_time = time.time() - test_exec_start
                attempt_time = time.time() - attempt_start_time
                print(f"[TIMING] Basic approach attempt failed after {attempt_time:.2f}s (test exec: {test_exec_time:.2f}s)")
                return (None, None, "")
        except subprocess.TimeoutExpired as e:
            test_exec_time = time.time() - test_exec_start
            attempt_time = time.time() - attempt_start_time
            print(f"[TIMING] Basic approach attempt timed out after {attempt_time:.2f}s (test exec: {test_exec_time:.2f}s)")
            return (None, None, "")
        except ValueError as e:
            test_exec_time = time.time() - test_exec_start
            attempt_time = time.time() - attempt_start_time
            print(f"[TIMING] Basic approach attempt error after {attempt_time:.2f}s (test exec: {test_exec_time:.2f}s)")
            return (None, None, "")
        except Exception as e:
            test_exec_time = time.time() - test_exec_start
            attempt_time = time.time() - attempt_start_time
            print(f"[TIMING] Basic approach attempt exception after {attempt_time:.2f}s (test exec: {test_exec_time:.2f}s)")
            return (None, None, "")

        if not is_all_tests_passed(result.stdout):
            test_exec_time = time.time() - test_exec_start
            attempt_time = time.time() - attempt_start_time
            print(f"[TIMING] Basic approach attempt failed after {attempt_time:.2f}s (test exec: {test_exec_time:.2f}s)")
            return (None, None, "")
    
    test_exec_time = time.time() - test_exec_start
    print(f"[TIMING] Total test execution took {test_exec_time:.2f}s")
    
    # Verify solution completeness
    verify_time = 0.0
    if all_tests_passed:
        combined_test_results = "\n\n".join(all_test_results)
        verify_start = time.time()
        is_complete, feedback = verify_solution_completeness(
            problem_statement=problem_statement,
            solution=initial_solution,
            test_cases=test_cases,
            test_results=combined_test_results
        )
        verify_time = time.time() - verify_start
        print(f"[TIMING] Verification took {verify_time:.2f}s")
        print(f"Feedback in basic_approach: \n {feedback}")
        if not is_complete:
            attempt_time = time.time() - attempt_start_time
            print(f"[TIMING] Basic approach attempt rejected by verifier after {attempt_time:.2f}s")
            print(f"[BASIC_APPROACH] Verifier rejected solution - tests passed but solution may be incomplete or tests insufficient. Feedback: {feedback}")
            return (None, None, feedback)
        
    attempt_time = time.time() - attempt_start_time
    print(f"[TIMING] Basic approach succeeded in {attempt_time:.2f}s (solution: {solution_gen_time:.2f}s, tests: {test_gen_time:.2f}s, exec: {test_exec_time:.2f}s, verify: {verify_time:.2f}s)")
    print("[BASIC_APPROACH] Verifier accepted solution - solution is complete and comprehensive")
    
    return (initial_solution, test_cases)

def single_process_create_task(problem_statement: str, code_skeleton: str, max_time: float = None) -> tuple[str, str] | tuple[None, None]:
    # Reduced from 10 to 6 retries to work better with 1500s timeout
    BASIC_APPROACH_RETRY = 6
    min_temperature = 0.1
    max_temperature = 1.2
    temperature_schedule = []
    warmup_steps = 2
    plateau_steps = 4
    high_steps = BASIC_APPROACH_RETRY - (warmup_steps + plateau_steps)
    if high_steps < 0:
        warmup_steps = 1
        plateau_steps = BASIC_APPROACH_RETRY // 2
        high_steps = BASIC_APPROACH_RETRY - (warmup_steps + plateau_steps)
    mid_temperature = 0.6
    for i in range(warmup_steps):
        t = min_temperature + (mid_temperature - min_temperature) * (i / max(1, warmup_steps-1))
        temperature_schedule.append(round(t, 3))
    for _ in range(plateau_steps):
        t = mid_temperature + random.uniform(-0.09, 0.09)
        t = max(min_temperature, min(max_temperature, t))
        temperature_schedule.append(round(t, 3))
    for i in range(high_steps):
        if high_steps > 1:
            t = mid_temperature + (max_temperature - mid_temperature) * (i / (high_steps-1))
        else:
            t = max_temperature
        temperature_schedule.append(round(t, 3))
    accumulated_feedback = []
    start_time = time.time()
    print(f"[TIMING] Starting single_process_create_task with {len(temperature_schedule)} attempts, max_time={max_time}s")

    for attempt, temperature in enumerate(temperature_schedule):
        attempt_start = time.time()
        elapsed_total = attempt_start - start_time
        
        # Check timeout before each attempt
        if max_time is not None and elapsed_total > max_time:
            total_time = time.time() - start_time
            print(f"[TIMING] Single process timeout reached after {attempt} attempts, total time: {total_time:.2f}s")
            break
        
        print(f"[TIMING] Starting attempt {attempt + 1}/{len(temperature_schedule)} at temperature {temperature}")
        os.system("git reset --hard")

        previous_feedback = "\n".join([f"Iteration {i+1} feedback: {fb}" for i, fb in enumerate(accumulated_feedback)]) if accumulated_feedback else ""

        result = basic_approach(
            code_skeleton, problem_statement, temperature=temperature, previous_feedback=previous_feedback
        )
        attempt_time = time.time() - attempt_start
        elapsed_total = time.time() - start_time
        
        if len(result) == 3:
            initial_solution, test_cases, feedback = result
        else:
            initial_solution, test_cases = result
            feedback = ""

        if initial_solution is not None:
            total_time = time.time() - start_time
            print(f"[TIMING] Single process succeeded on attempt {attempt + 1} in {total_time:.2f}s (this attempt: {attempt_time:.2f}s)")
            print(f"Basic approach succeeded on attempt {attempt + 1}")
            return (initial_solution, test_cases)
        
        if feedback:
            accumulated_feedback.append(feedback)
            print(f"[SINGLE_PROCESS] Accumulated feedback from attempt {attempt + 1}: {feedback}")
        
        print(f"[TIMING] Attempt {attempt + 1} failed after {attempt_time:.2f}s, total elapsed: {elapsed_total:.2f}s")
        
        # Reduced sleep time to save time - max sleep is now ~0.65s instead of ~1.55s
        sleep_time = 0.3 + 0.2 * (temperature - min_temperature)
        time.sleep(sleep_time)
    
    total_time = time.time() - start_time
    print(f"[TIMING] Single process failed after all {len(temperature_schedule)} attempts, total time: {total_time:.2f}s")
    return (None, None)

def get_run_command_for_file(file_path: str) -> list[str]:
    with open(file_path, 'r', encoding='utf-8') as f:
        file_content = f.read()
    retry = 0
    while retry < 5:
        try:
            messages = [
                {
                    "role": "user",
                    "content": f"""
                    I'd like you to respond with the command to run this file. Make your command as simple as possible.
                    ```
                    {file_path}
                    {file_content}
                    ```
                    You must respond in JSON format:
                    ```
                    {{
                        "command": ["bbb", "aaa.js"]
                    }}
                    ```
                    """
                }
            ]
            raw_text, _ = EnhancedNetwork.make_request(messages, model=QWEN_MODEL_NAME)
            json_result = json.loads(raw_text.replace("```json", "").replace("```", "").strip())
            return json_result.get('command')
        except Exception as e:
            time.sleep(2)
            retry += 1

def process_create_task(input_dict: Dict[str, Any], enhancement: str):
    global run_id

    def get_files_to_modify(problem_statement: str) -> str:
        """Get code skeleton from current directory"""
        tool_manager = FixTaskEnhancedToolManager(
            available_tools = [
                "get_file_content",
                "list_directory_structure",
                "finish_find_files_to_fix"
            ]
        )
        FIND_FILES_TO_MODIFY = textwrap.dedent(
            """
            You are a helpful assistant that finds the files to modify related to the problem statement.
            You must check the directory structure using `list_directory_structure` tool and then determine which files are needed for the problem statement.
            You must then use the `finish_find_files_to_fix` tool to signal the completion of the file finding workflow execution.
            You have access to the following tools:-
            {tools_docs}
            {format_prompt}
            """
        ).format(tools_docs=tool_manager.get_tool_docs(),format_prompt=FORMAT_PROMPT)
        try:
            cot=EnhancedCOT(latest_observations_to_keep=10, summarize_batch_size=10)
            instance_prompt = f"Problem Statement:\n{problem_statement}"
            result = execute_agent_workflow(
                cot,
                tool_manager,
                FIND_FILES_TO_MODIFY,
                instance_prompt,
                20,
                120,
                [GLM_MODEL_NAME, KIMI_MODEL_NAME],
                finish_tool_name="finish_find_files_to_fix",
                log_prefix="FINISH_FIND_FILES_TO_MODIFY",
                reject_observation_token_threshold=50000,
                save_observation_to_file_token_threshold=50000
            )
            if not result:
                return ""
            if not isinstance(result, list):
                result = [result]
            contents = []
            for file_path in result:
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        contents.append(f"{file_path}\n{{\n{f.read()}\n}}")
                except Exception as e:
                    print(f"Failed to open file {file_path}: {e}")
            return "\n\n".join(contents)
        except Exception as e:
            print(f"Error in get files to modify: {e}")
            return ""
    total_timeout = int(os.getenv("AGENT_TIMEOUT", str(DEFAULT_TIMEOUT)))
    problem_statement = input_dict.get("problem_statement", "")
    print(f"Problem statement in process_create_task: {problem_statement}")
    print(f"[TIMING] Starting process_create_task with total timeout: {total_timeout}s")
    
    workflow_start_time = time.time()
    tool_manager = EnhancedToolManager()
    
    # Phase 1: File Discovery
    file_discovery_start = time.time()
    code_skeleton = get_files_to_modify(problem_statement)
    file_discovery_elapsed = time.time() - file_discovery_start
    print(f"Code skeleton in process_create_task: {code_skeleton}")
    print(f"[TIMING] File discovery phase took {file_discovery_elapsed:.2f}s")
    
    remaining_timeout = total_timeout - file_discovery_elapsed
    timeout = int(remaining_timeout * 0.75) 
    early_exit_threshold = int(remaining_timeout * 0.6) 
    per_attempt_timeout = 180
    
    # Phase 2: Main retry loop
    success_count = 0
    initial_solutions = []
    main_loop_start = time.time()
    attempt_number = 0
    
    print(f"[TIMING] Starting main retry loop with timeout: {timeout}s, early exit: {early_exit_threshold}s")
    while success_count < 1:
        attempt_number += 1
        elapsed = time.time() - main_loop_start
        if elapsed > timeout:
            print(f"[TIMING] Main loop timeout reached after {elapsed:.2f}s")
            break
        if elapsed > early_exit_threshold and len(initial_solutions) == 0:
            print(f"[TIMING] Early exit threshold reached after {elapsed:.2f}s with no solutions")
            break
        
        remaining_for_attempt = min(per_attempt_timeout, timeout - elapsed)
        print(f"[TIMING] Starting main loop attempt {attempt_number}, remaining time: {remaining_for_attempt:.2f}s")
        
        attempt_start = time.time()
        initial_solution, _ = single_process_create_task(problem_statement, code_skeleton, max_time=remaining_for_attempt)
        attempt_time = time.time() - attempt_start
        
        print(f"[TIMING] Main loop attempt {attempt_number} completed in {attempt_time:.2f}s")
        print(f"Initial solution in process_create_task: {initial_solution}")
        
        if initial_solution is not None:
            success_count += 1
            main_loop_time = time.time() - main_loop_start
            total_time = time.time() - workflow_start_time
            print(f"[TIMING] ====== PROBLEM SOLVED ======")
            print(f"[TIMING] Total time to solve: {total_time:.2f}s")
            print(f"[TIMING]   - File discovery: {file_discovery_elapsed:.2f}s")
            print(f"[TIMING]   - Main retry loop: {main_loop_time:.2f}s ({attempt_number} attempts)")
            print(f"[TIMING] ============================")
            os.system("git reset --hard")
            extract_and_write_files(initial_solution)
            patch = tool_manager.get_final_git_patch()
            return patch
        time.sleep(3)
    
    main_loop_time = time.time() - main_loop_start
    print(f"[TIMING] Main retry loop completed after {main_loop_time:.2f}s with {attempt_number} attempts")
    
    # Phase 3: Fallback attempt
    fallback_start = time.time()
    temperature = 0.0
    print(f"[TIMING] Starting fallback attempt at temperature {temperature}")
    print(f"Temperature in process_create_task: {temperature}")
    result = basic_approach(
            code_skeleton, problem_statement, temperature=temperature
        )
    fallback_time = time.time() - fallback_start
    
    if len(result) == 3:
        initial_solution, test_cases, feedback = result
    else:
        initial_solution, test_cases = result
        feedback = ""
    
    print(f"[TIMING] Fallback attempt completed in {fallback_time:.2f}s")
    print(f"Initial solution in process_create_task: {initial_solution}")
    
    if initial_solution is not None:
        total_time = time.time() - workflow_start_time
        print(f"[TIMING] ====== PROBLEM SOLVED (FALLBACK) ======")
        print(f"[TIMING] Total time to solve: {total_time:.2f}s")
        print(f"[TIMING]   - File discovery: {file_discovery_elapsed:.2f}s")
        print(f"[TIMING]   - Main retry loop: {main_loop_time:.2f}s ({attempt_number} attempts)")
        print(f"[TIMING]   - Fallback attempt: {fallback_time:.2f}s")
        print(f"[TIMING] =======================================")
        os.system("git reset --hard")
        extract_and_write_files(initial_solution)
        patch = tool_manager.get_final_git_patch()
        return patch
    
    # Phase 4: Final fallback to fix_task_solve_workflow
    elapsed_time = time.time() - workflow_start_time
    remaining_for_fix = total_timeout - elapsed_time - 60
    print(f"[TIMING] All create task attempts failed, falling back to fix_task_solve_workflow")
    print(f"[TIMING] Total time before fallback: {elapsed_time:.2f}s, remaining: {remaining_for_fix:.2f}s")
    return fix_task_solve_workflow(problem_statement, timeout = remaining_for_fix, run_id_1=run_id, enhancement = enhancement)

#==================== Initialization Step Functions =============

def enhance_problem_statement(problem_statement: str) -> str:
    ENHANCEMENT_PROMPT = textwrap.dedent(
        """
            You are an expert at analyzing problem statements and extracting key information.
        
            Analyze the given problem statement and extract the following structured information:
        
            1. **Problem Summary** (1-2 sentences): What needs to be fixed or implemented?
        
            2. **Current Behavior**: What is happening now? (Include error messages, unexpected outputs, etc.)
        
            3. **Expected Behavior**: What should happen instead?
        
            4. **Reproduction Steps** (if applicable): Clear steps to reproduce the issue
        
            5. **Success Criteria**: How will we know the problem is solved?
               - What tests should pass?
               - What behavior should change?
               - What outputs should be different?
        
            6. **Key Requirements**:
               - Must-have functionality
               - Constraints to respect (backwards compatibility, performance, etc.)
               - Files/functions likely involved
        
            7. **Important Notes**:
               - Edge cases to consider
               - Potential pitfalls
               - Related functionality that might be affected
        
            If any section is not applicable or cannot be determined from the problem statement, write "Not specified" for that section.
        
            Format your response as markdown with clear section headers.
            Be concise but complete. Extract information that's present, don't invent details.
            """
    )

    retry = 0
    selected_model = QWEN_MODEL_NAME
    while retry < 10:
        try:
            messages = [{"role": "system", "content": ENHANCEMENT_PROMPT}, {"role": "user", "content": f"Problem Statement:\n\n{problem_statement}"}]

            enhanced, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)            

            return enhanced

        except Exception as e:
            retry += 1
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            selected_model = other_models[random.randint(0, len(other_models) - 1)]

            time.sleep(2)
    return ""

def get_problem_type(problem_statement: str, enhancement: str) -> str:
    retry = 0
    PROBLEM_TYPE_CHECK_PROMPT = textwrap.dedent(
        '''
        You are a helpful Problem Classifier to find a Task Name from PROJECT DESCRIPTION and project structure.

        Classify development tasks as either:
        - FIX: If the PROJECT DESCRIPTION is about fixing a bug, creating a new functionality or improving the existing codebase.
        - CREATE: If the PROJECT DESCRIPTION is about creating a new functionality from scratch.

        Output ONLY: "CREATE" or "FIX"
        '''
    )
    selected_model = QWEN_MODEL_NAME
    while retry < 10:
        try:
            messages = [
                {"role": "system", "content": PROBLEM_TYPE_CHECK_PROMPT},
                {"role": "user", "content": f"{problem_statement}\n# Enhanced Problem: \n{enhancement}"}
            ]
            
            response, _ = EnhancedNetwork.make_request(messages, model=selected_model)              

            if response not in [PROBLEM_TYPE_CREATE, PROBLEM_TYPE_FIX]:
                retry += 1
            else:
                return response
        except Exception as e:

            retry += 1
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            selected_model = other_models[random.randint(0, len(other_models) - 1)]        
            time.sleep(2)     

    return PROBLEM_TYPE_FIX

def check_problem_type(problem_statement): 
    type_count = {PROBLEM_TYPE_CREATE: 0, PROBLEM_TYPE_FIX: 0}
    enhancement = enhance_problem_statement(problem_statement)
    
    for _ in range(3):
        problem_type = get_problem_type(problem_statement, enhancement)
        type_count[problem_type] += 1

    if type_count[PROBLEM_TYPE_CREATE] > type_count[PROBLEM_TYPE_FIX]:
        return PROBLEM_TYPE_CREATE, enhancement
    elif type_count[PROBLEM_TYPE_FIX] > type_count[PROBLEM_TYPE_CREATE]:
        return PROBLEM_TYPE_FIX, enhancement
    
    return PROBLEM_TYPE_FIX, enhancement

def set_env_for_agent():
    if os.getcwd() not in os.environ.get("PYTHONPATH",""):
        os.environ["PYTHONPATH"]=os.environ.get("PYTHONPATH","")+":"+os.getcwd()
    if Path(os.getcwd()+"/lib").exists() and os.getcwd()+"/lib" not in os.environ.get("PYTHONPATH",""):
        os.environ["PYTHONPATH"]=os.environ["PYTHONPATH"]+":"+os.getcwd()+"/lib"
    work_dir = os.getcwd()
    original_cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        if not os.path.exists(".git"):
            subprocess.run(["git", "init"], check=True)
            subprocess.run(["git", "config", "--global", "--add", "safe.directory", work_dir])
            subprocess.run(["git", "config", "--global", "user.email", "agent@sandbox.local"], check=True)
            subprocess.run(["git", "config", "--global", "user.name", "sandbox_agent"], check=True)
            subprocess.run(["git", "add", "."], check=True)
            result = subprocess.run(["git", "commit", "-m", "Initial commit"], check=False, capture_output=True, text=True)
        else:
            subprocess.run(["git", "config", "--global", "--add", "safe.directory", work_dir])
    except Exception as e:
        pass
    finally:
        os.chdir(original_cwd)

# ==================== Main Agent Function =============

def agent_main(input_dict: Dict[str, Any], repo_dir: str = "repo"):
    """Legacy interface wrapper for backwards compatibility."""
    global DEFAULT_PROXY_URL, DEFAULT_TIMEOUT, run_id
    enhancement = ""
    run_id = os.getenv("EVALUATION_RUN_ID", "")
    repo_dir = os.path.abspath(repo_dir)
    sys.path.insert(0, repo_dir)
    if os.path.exists(repo_dir):
        os.chdir(repo_dir)
    set_env_for_agent()
    try:
        problem_type, enhancement = check_problem_type(input_dict.get("problem_statement"))
        print(f"Determined problem type: {problem_type}")
        if problem_type == PROBLEM_TYPE_FIX:
            result = process_fix_task(input_dict, enhancement)
        else:
            result = process_create_task(input_dict, enhancement)
    except Exception as e:
        print(f"Error in agent_main: {e}")
        result = process_fix_task(input_dict, enhancement)
    os.system("git reset --hard")
    return result
    