from __future__ import annotations
import ast
import json
import os
import requests
import subprocess
import ast, sys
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
import logging
from uuid import uuid4

GLM_V46_MODEL = "zai-org/GLM-4.6-FP8"
GLM_V45_MODEL = "zai-org/GLM-4.5-FP8"
KIMI_MODEL = "moonshotai/Kimi-K2-Instruct"
DEEPSEEK_MODEL = "deepseek-ai/DeepSeek-V3-0324"
QWEN_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"
AGENT_MODELS = [m for m in [GLM_V45_MODEL, KIMI_MODEL, GLM_V46_MODEL, QWEN_MODEL] for _ in range(2)]

WORKFLOW_STEP_LIMIT = 200
HISTORY_WINDOW_SIZE = 15
COMPRESS_CHUNK_SIZE = 5
MAX_COMPRESSED_CHUNKS = 6

DEFAULT_PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
DEFAULT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "2200"))
PROBLEM_TYPE_CREATE = "CREATE"
PROBLEM_TYPE_FIX = "FIX"

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

for h in list(logger.handlers):
    logger.removeHandler(h)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setLevel(logging.DEBUG)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)
run_id=None
workflow_start_time=None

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
    tool_name: run_repo_tests
    tool_args: {"file_paths": ["path/to/file.js"]}

✅ **Good - Batch Multiple Searches**:
next_thought: I need to find all references to the function
tool_call_1:
    tool_name: search_in_all_files_content
    tool_args: {"search_term": "def problematic_func"}
tool_call_2:
    tool_name: search_in_all_files_content
    tool_args: {"search_term": "problematic_func("}
tool_call_3:
    tool_name: get_file_content
    tool_args: {"file_path": "abcd.py"}

❌ **Bad - One tool per response (too slow)**:
Response 1:
next_thought: Let me edit the file
next_tool_name: apply_code_edit
next_tool_args: {"file_path": "aaa.py", ...}

Response 2 (next turn):
next_thought: Now let me test it
next_tool_name: run_repo_tests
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

FIX_TASK_INSTANCE_PROMPT_TEMPLATE = textwrap.dedent("""
Now let's start.
```
{problem_statement}
```
""")

FIX_TASK_SYSTEM_PROMPT = textwrap.dedent("""
Role: You are a senior bug-fix engineer working on an repository.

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
- Run tests frequently using the available testing tools (for example, by calling the `run_repo_tests`.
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
- Be aware that there are additional hidden tests that must also pass for the solution to be successful.
- Do not assume the task is complete just because the visible tests pass; continue refining until you are confident the fix is robust and comprehensive.

# Tool Documentation
You have access to the following tools:-
{tools_docs}
                                         
# Tool Usage Guidelines
- Use appropriate tools to gather context before making changes.
- If required parameters are missing, infer them from the problem statement and code.
- Use exact values provided by the user (especially in quotes).
- Don't make up values for or ask about optional parameters.
- Use `search_in_all_files_content` to find all occurrences of an issue before fixing.
- For comprehensive understanding: use `bidirectional_search(function_name="...")`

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
Every 25 steps, you will receive a META-COGNITIVE CHECKPOINT that analyzes your recent activity and progress:
- **Progress Analysis**: Shows what tools you've used and whether you're making measurable progress
- **Pattern Detection**: Alerts you if you're stuck in repetitive behavior (e.g., using same tools repeatedly)
- **Mandatory Reflection**: You MUST address these reflection questions in your next_thought:
  1. Am I measurably closer to solving this problem than 25 steps ago?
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

PYTEST_COMMAND_TEMPLATE = textwrap.dedent("""\
python -c "{version_compatibility_fix}
sys.exit(pytest.main([{file_paths}, '-vv', '-s', '--tb=long', '-W', 'ignore']))"\
""")

class COT:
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

    def __init__(self, recent_window=5, batch_len=10):
        self.entries: list[COT.Action] = []
        self.recent_window = recent_window
        self.dup_counter = 0
        self.batch_len = batch_len
        self.digests: dict[tuple[int, int], str] = {}
        self.digest_spans: list[tuple[int, int]] = []

    def add_action(self, action: COT.Action) -> bool:
        self.entries.append(action)
        total_thoughts = len(self.entries)
        if total_thoughts >= self.recent_window + self.batch_len:
            self._check_and_summarize_if_needed()
        return True
    
    def _check_and_summarize_if_needed(self):
        """Check if we need to summarize older messages and trigger summarization."""
        total_thoughts = len(self.entries)
        cutoff_idx = total_thoughts - self.recent_window
        
        if cutoff_idx < self.batch_len:
            return  # Not enough messages to summarize yet
        
        oldest_unsummarized = 0
        for start, end in sorted(self.digest_spans):
            if start <= oldest_unsummarized < end:
                oldest_unsummarized = end
            elif start > oldest_unsummarized:
                break
        
        if oldest_unsummarized >= cutoff_idx:
            return
        
        summarize_start = oldest_unsummarized
        summarize_end = min(summarize_start + self.batch_len, cutoff_idx)
        
        batch_size = summarize_end - summarize_start
        if batch_size >= self.batch_len:
            range_key = (summarize_start, summarize_end)
            if range_key not in self.digests:
                summary = self._summarize_messages_batch(summarize_start, summarize_end)
                if summary:
                    self.digests[range_key] = summary
                    self.digest_spans.append(range_key)
                    self.digest_spans.sort()
    
    def _summarize_messages_batch(self, start_idx: int, end_idx: int) -> Optional[str]:
        """Summarize a batch of messages using LLM."""
        if start_idx >= end_idx or end_idx > len(self.entries):
            return None
        
        # Build the conversation to summarize
        conversation_parts = []
        for i in range(start_idx, end_idx):
            thought = self.entries[i]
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
        
        conversation_text = ""
        for i, part in enumerate(conversation_parts, 1):
            conversation_text += f"\n--- Step {i} ---\n"
            conversation_text += f"Assistant: {part['assistant']}\n"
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
                    response, _ = Network.make_request(messages, model=DEEPSEEK_MODEL, temperature=0.0)                    
                    return response.strip()

                except Exception as e:
                    retry += 1                    
                    time.sleep(2)            
        except Exception as e:
            return None
        
        return None
    
    def _get_summary_for_index(self, idx: int) -> Optional[str]:
        """Get the summary for a given message index if it exists."""
        for (start, end), summary in self.digests.items():
            if start <= idx < end:
                return summary
        return None
        
    def is_thought_repeated(self)->bool:
        if len(self.entries) < 2:
            self.dup_counter = 0
            return False
        last = self.entries[-1]
        prev = self.entries[-2]
        if last.next_tool_name == prev.next_tool_name and last.next_tool_args == prev.next_tool_args:
            self.dup_counter += 1
            return True
        self.dup_counter = 0
        return False

    def to_str(self):
        messages=[]
        last_summary_range = None
        # Only include summaries for the last N summarized ranges to keep context bounded
        if self.digest_spans:
            allowed_summary_ranges = set(self.digest_spans[-MAX_COMPRESSED_CHUNKS:])
        else:
            allowed_summary_ranges = set()
        
        for i,thought in enumerate(self.entries):
            if thought.is_deleted:
                continue
            
            if i<len(self.entries)-self.recent_window:
                summary = self._get_summary_for_index(i)
                
                if summary:
                    found_range = False
                    for (start, end), summ in self.digests.items():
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
                            break
                    
                    if found_range:
                        continue
                
                assistant_str = f"next_thought:{thought.next_thought}\nnext_tool_name:{thought.next_tool_name}\nnext_tool_args:{thought.next_tool_args}"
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
                if thought.is_error is None or i==len(self.entries)-1:
                    assistant_str=f"next_thought:{thought.next_thought}\nnext_tool_name:{thought.next_tool_name}\nnext_tool_args:{thought.next_tool_args}"
                    if isinstance(thought.observation, (list, tuple)):
                        try:
                            obs_render=json.dumps(list(thought.observation), ensure_ascii=False)
                        except Exception:
                            obs_render=str(thought.observation)
                    else:
                        obs_render=str(thought.observation)
                    user_str=f"observation: {obs_render}"
                else:
                    if self.entries[-1].is_error==None and thought.is_error!=None:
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

class Network:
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
    def is_valid_response(cls,raw_text:str)->bool:
        if type(raw_text) is dict and raw_text.get("error",None) is not None and raw_text.get("error")!="":
            return False,cls.ErrorType.EMPTY_RESPONSE.name
        
        stripped = raw_text.strip()
        has_next_thought = "next_thought" in raw_text.lower() or "<next_thought>" in raw_text.lower()
        has_next_tool_name = "next_tool_name" in raw_text.lower() or "<next_tool_name>" in raw_text.lower()
        has_next_tool_args = "next_tool_args" in raw_text.lower() or "<next_tool_args>" in raw_text.lower()
        
        valid_ending = (stripped.endswith("}") or stripped.endswith("}]") or 
                       stripped.endswith("</next_tool_args>") or stripped.endswith(">"))
        
        if len(raw_text)==0:
            return False, cls.ErrorType.EMPTY_RESPONSE.name
        if has_next_thought and has_next_tool_name and has_next_tool_args and not valid_ending:
            return False, "Incomplete response, your response must be shorter to fit within context limit"
        if "<|reserved_token_" in raw_text:
            return False, cls.ErrorType.RESERVED_TOKEN_PRESENT.name
        if 'API request failed with status 429' in raw_text:
            return False, cls.ErrorType.RATE_LIMIT_EXCEEDED.name
        if 'Read timed out' in raw_text:
            return False, cls.ErrorType.TIMEOUT.name
        if 'Network unreachable' in raw_text or 'Connection refused' in raw_text:
            return False, cls.ErrorType.NETWORK_ERROR.name
        return True, None

    @classmethod
    def get_error_counter(cls)->dict[str,int]:
        return {
            k:0 for k in cls.ErrorType.__members__
        }   

    @classmethod
    def fix_json_string_with_llm(cls,json_string:str,attempt:int=0)->dict:
        messages=[
            {"role":"system", "content":"Fix the json string sent by the user.  Reply only with the json string and nothing else."},
            {"role":"user", "content":json_string}
        ]

        selected_model = QWEN_MODEL
        retry = 0
        while retry < 10:
            try:
                response, _ = cls.make_request(messages, model=selected_model)                
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                retry += 1
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(2)

        try:
            response=response.replace('```json','').strip('```')
            response=json.loads(response)
            return response
        except JSONDecodeError as e:
            logger.error(f"Error fixing json string: {e},trying again..")
            logger.error(f"json string is :{json_string}")
            logger.error(f"LLM response is :{response}")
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
            logger.error(f"Error getting model info: {e}")
            return f"ERROR: Error getting model info: {e}"

    @classmethod
    def make_request(cls,messages:list,model:str,attempt:int=0, temperature:float=0.0, timeout:int=180, tool_mode: str = "none", tool_docs: list = [])->str:
        global run_id, workflow_start_time
        
        if workflow_start_time and time.time() - workflow_start_time > DEFAULT_TIMEOUT:
            logger.warning(f"Workflow timeout exceeded in make_request ({time.time() - workflow_start_time:.1f}s > {DEFAULT_TIMEOUT}s)")
            return "ERROR: Workflow timeout exceeded"
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/inference"
        
        attempts = max(1, attempt or 1)
        
        request_data = {
            "evaluation_run_id": run_id if run_id else str(uuid4()),
            "messages": messages,
            "temperature": temperature,
            "model": model,
            "tool_mode": tool_mode,
            "tools":  tool_docs
        }

        headers = {
            "Content-Type": "application/json"
        }
        
        start_time = time.time()
        for i in range(attempts):
            try:
                response = requests.post(
                    url,
                    json=request_data,
                    timeout=(60, timeout),  # (connect timeout, read timeout)
                    headers=headers
                )
                response.raise_for_status()
                try:
                    response_json = response.json()
                except JSONDecodeError as e:
                    if i >= attempts - 1:
                        elapsed = time.time() - start_time
                        raise ValueError(f"HTTP ERROR: Invalid JSON response for model {model} after {attempts} attempts: {e}")
                    continue

                try:
                    raw_text = response_json["content"]
                    tool_calls = response_json["tool_calls"]
                except Exception as e:
                    print(f"### Response parse error: {str(e)}")
                    raise RuntimeError(f"HTTP ERROR: Response Parse Error timeout for model {model} after {attempts} attempts")
                
                if (tool_mode == "none" and (raw_text is None or raw_text == "")) or (tool_mode != "none" and (tool_calls is None or len(tool_calls) == 0)):
                    raise RuntimeError(f"HTTP ERROR: NO RESPONSE FOUND Tool model {model} after {attempts} attempts")
                
                elapsed = time.time() - start_time
                return raw_text, tool_calls
                
            except requests.exceptions.Timeout:
                elapsed = time.time() - start_time
                if i >= attempts - 1:
                    raise RuntimeError(f"HTTP ERROR: Request timeout for model {model} after {attempts} attempts")
                time.sleep(5)
                continue
                
            except requests.exceptions.ConnectionError as e:
                elapsed = time.time() - start_time
                if i >= attempts - 1:
                    raise RuntimeError(f"HTTP ERROR: Connection error for model {model} after {attempts} attempts: {e}")
                time.sleep(10)
                continue
                
            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else "unknown"
                elapsed = time.time() - start_time
                error_msg = f"HTTP ERROR: HTTP ERROR {status_code} for model {model}"
                
                if status_code == 504:
                    if i >= attempts - 1:
                        raise RuntimeError(f"HTTP ERROR 504: Gateway Timeout for model {model} after {attempts} attempts: {e}")
                    time.sleep(10)
                    continue
                
                if i >= attempts - 1:
                    raise RuntimeError(f"{error_msg} after {attempts} attempts: {e}")
                time.sleep(10)
                continue
                
            except requests.exceptions.RequestException as e:
                elapsed = time.time() - start_time
                if i >= attempts - 1:
                    raise RuntimeError(f"HTTP ERROR: Request failed for model {model} after {attempts} attempts: {e}")
                time.sleep(10)
                continue

        raise RuntimeError(f"HTTP ERROR: Failed to get response for model {model} after {attempts} attempts")


    @classmethod
    def _request_next_action_with_retry(cls, messages: dict, 
                            models: List[str],
                            max_retries: int = 3, 
                            base_delay: float = 1.0,
                            temperature: float = 0.0) -> str:
        global workflow_start_time
        raw_text='not defined'
        error_counter=cls.get_error_counter()
        next_thought, next_tool_name, next_tool_args = None, None, None
        total_attempts=0
        current_model_idx = 0
        used_model = models[0] if models else None
        
        for attempt in range(max_retries):
            if workflow_start_time and time.time() - workflow_start_time > DEFAULT_TIMEOUT:
                logger.warning(f"Workflow timeout exceeded in retry loop ({time.time() - workflow_start_time:.1f}s > {DEFAULT_TIMEOUT}s)")
                error_counter[cls.ErrorType.TIMEOUT.name]+=1
                raise RuntimeError(f"Workflow timeout exceeded after {time.time() - workflow_start_time:.1f} seconds")
            try:
                total_attempts+=1
                current_model = models[current_model_idx] if current_model_idx < len(models) else models[-1]
                used_model = current_model
                logger.info(f"[RETRY] Attempt {attempt + 1}/{max_retries} using model: {current_model}")
                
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
                logger.error(f"Error: {error_body}")
                
                is_504_error = "504" in error_body or "HTTP ERROR 504" in error_body or "Gateway Timeout" in error_body
                
                if is_504_error and current_model_idx < len(models) - 1:
                    logger.warning(f"[MODEL SWITCH] 504 error detected with model {current_model}. Switching to next model...")
                    current_model_idx += 1
                    logger.info(f"[MODEL SWITCH] Switched to model: {models[current_model_idx]}")
                    time.sleep(3)
                    continue
                
                if attempt < max_retries - 1:
                    delay = base_delay
                    logger.info(error_body)
                    logger.error("--------------------------------")
                    logger.error(f"response: {raw_text}")
                    logger.error("--------------------------------")
                    logger.info(f"[agent] Retrying in 3 seconds... (attempt {attempt + 1}/{max_retries})") 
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
            next_tool_args = TextHelper.load_json(next_tool_args.strip())
        except JSONDecodeError as e:
            error_msg=f"Invalid JSON: {next_tool_args}"    
            try:
                next_tool_args = cls.parse_malformed_json(ToolRegistry.get_tool_args_for_tool(tool_name,required=True), next_tool_args)
            except ToolRegistry.Error as e:
                raise Exception(e.message)
            except Exception as e:
                raise Exception(error_msg)
        return next_tool_args

    @classmethod
    def inference(cls, messages: List[Dict[str, Any]], model: str, run_id: str = str(uuid4()), temperature:float=0.0) -> dict:
        """Prod inference with caching"""
        models = [model] if isinstance(model, str) else model
        logger.debug(f"Inference called with models={models}, temperature={temperature}, messages={len(messages)}")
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
            logger.error("No valid messages after cleaning")
            raise RuntimeError("No valid messages to send to proxy.")

        total_tokens = sum(TextHelper.count_tokens(msg.get("content", "")) for msg in cleaned_msgs)
        print(f"[INFERENCE] Input token size: {total_tokens} tokens (models={models}, messages={len(cleaned_msgs)})")
        
        logger.debug(f"Cleaned messages: {len(cleaned_msgs)} messages")
        next_thought,next_tool_name,next_tool_args,raw_text,total_attempts,error_counter,messages,used_model = cls._request_next_action_with_retry(cleaned_msgs, models=models, temperature=temperature)
        logger.debug(f"Inference completed: tool_name={next_tool_name}, total_attempts={total_attempts}, used_model={used_model}")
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
            logger.info(f"next_thought not found in {text_resp[:50]}, adding it")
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
        
        tool_call_pattern = r'tool_call_(\d+)\s*:'
        tool_call_matches = list(re.finditer(tool_call_pattern, text_resp, re.IGNORECASE))
        
        if tool_call_matches:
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
            
            tool_names = [call["tool_name"] for call in tool_calls]
            tool_args_list = [call["tool_args"] for call in tool_calls]
            
            if len(tool_names) == 1:
                return next_thought, tool_names[0], tool_args_list[0], error_msg
            else:
                return next_thought, tool_names, tool_args_list, error_msg
        
        if "next_tool_name:" in text_resp and "next_tool_args:" in text_resp:
            if text_resp.find("next_thought:") < text_resp.find("next_tool_name:") < text_resp.find("next_tool_args:"):
                next_tool_name_raw = text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0].strip().strip("\n")
                next_tool_args_raw = text_resp.split("next_tool_args:")[1].strip().split("next_thought:")[0].strip().strip("\n")
                
                try:
                    # Handle array format
                    if next_tool_name_raw.startswith("["):
                        next_tool_names = TextHelper.load_json(next_tool_name_raw)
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
                    TextHelper.log_to_failed_messages(text_resp)
                    return next_thought, None, None, error_msg
        
        if "next_thought:" not in text_resp:
            error_msg = "Invalid response. next_thought not found"
        elif "next_tool_name:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. No tool calls found (expected next_tool_name: or tool_call_N:)"
        elif "next_tool_args:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. next_tool_args not found"
        else:
            error_msg = "Invalid response format. Could not parse tool calls."
        
        TextHelper.log_to_failed_messages(text_resp)
        return next_thought, None, None, error_msg

class TextHelper:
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
                logger.info(f"unable to fix manually, trying with llm")
                fixed_json=Network.fix_json_string_with_llm(json_string)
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
        
        tokens = re.findall(r'\w+|[^\w\s]|\s+', text)
        
        count = 0
        for token in tokens:
            if token.isspace():
                continue 
            elif len(token) == 1:
                count += 1 
            else:
                count += max(1, (len(token) + 2) // 3)
        
        return count

class FileIO:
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
    
    def check_syntax_error(self, content: str, file_path: str = "<unknown>") -> tuple[bool, any]:
        """
        Check if code has syntax errors.
        
        Arguments:
            content: code to check
            file_path: file path for error messages
        
        Returns:
            Tuple of (is_error: bool, error: Error or None)
        """
        try:
            ast.parse(content, filename=file_path)
            return False, None
        except SyntaxError as e:
            logger.error(f"Syntax error: {e}")
            return True, ToolRegistry.Error(
                ToolRegistry.Error.ErrorType.SYNTAX_ERROR.name,
                f"Syntax error. {str(e)}"
            )
    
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
        is_syntax_error, error = self.check_syntax_error(content)
        if not is_syntax_error:
            with open(file_path, "w") as file:
                file.write(content)
            self.new_files_created.append(file_path)
            return f"File {file_path} saved successfully"
        else:
            logger.error(f"Error saving file: {error.message}")
            error.message = "Error saving file. " + error.message
            raise ToolRegistry.Error(
                ToolRegistry.Error.ErrorType.SYNTAX_ERROR.name,
                error.message
            )
    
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
            structural_truncation: whether to use structural truncation
        
        Returns:
            File content as string
        """
        search_callback = lambda fp, st: self.search_manager.search_in_file(
            fp, st, self.file_system_manager.get_function_ranges
        )
        
        return self.file_system_manager.get_file_content(
            file_path=file_path,
            search_start_line=search_start_line,
            search_end_line=search_end_line,
            search_term=search_term,
            limit=limit,
            add_line_numbers=add_line_numbers,
            structural_truncation=structural_truncation,
            get_function_ranges_callback=self.file_system_manager.get_function_ranges,
            search_in_file_callback=search_callback
        )

class CodeFinder:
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
        
        # Check for command execution errors (return codes other than 0 and 1)
        # Note: grep returns 1 when no matches are found, which is not an error
        if result.returncode > 1:
            error_msg = result.stderr.strip() if result.stderr.strip() else "Unknown error"
            return f"Error: Grep command failed with return code {result.returncode}: {error_msg}"
        
        output = result.stdout
        lines = [l for l in output.splitlines()]
        
        if not lines:
            return f"No matches found for pattern in codebase."
        
        if TextHelper.count_tokens(output) > 3000:
            return f"Search results are too long. Please refine your search term into more specific terms."
        else:
            return output
    
    def search_in_file(self, file_path: str, search_term: str, get_function_ranges_callback=None) -> str:
        """
        Locates text patterns within a specific file.
        
        Arguments:
            file_path: target file for pattern matching
            search_term: text pattern to find
            get_function_ranges_callback: callback to get function ranges from file
        
        Returns:
            Matching locations with line numbers and context, or error message
        """
        def extract_function_matches(file_path: str, search_term: str, *, max_output_lines: int = 1000) -> str:
            '''
            Return the source code of any function definitions that contain `search_term`.
            If a match occurs outside of a function, only that line is returned. The final
            output is truncated with `limit_strings` to avoid excessive verbosity.
            '''
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    source_lines = f.read().splitlines()
            except Exception as e:
                logger.error(f"Error reading '{file_path}': {e}")
                raise ToolRegistry.Error(ToolRegistry.Error.ErrorType.FILE_NOT_FOUND.name, f"Error reading '{file_path}': {e}")

            # Identify all lines that contain the search term.
            escaped_search_term = re.escape(search_term)
            match_lines = [idx + 1 for idx, line in enumerate(source_lines) if escaped_search_term in line]
            if not match_lines:
                raise ToolRegistry.Error(ToolRegistry.Error.ErrorType.SEARCH_TERM_NOT_FOUND.name, f"'{search_term}' not found in file '{file_path}'")

            func_ranges = []
            if get_function_ranges_callback:
                func_ranges = get_function_ranges_callback(file_path)

            def _containing_function(line_no: int):
                for start, end, name in func_ranges:
                    if start <= line_no <= end:
                        return (start, end, name)
                return None

            functions_to_return: list[tuple[int, int, str]] = []
            standalone_lines: list[int] = []
            for ln in match_lines:
                info = _containing_function(ln)
                if info and info not in functions_to_return:
                    functions_to_return.append(info)
                elif not info:
                    standalone_lines.append(ln)

            chunks: list[str] = []
            for start, end, name in functions_to_return:
                func_src = "\n".join(source_lines[start - 1:end])
                chunks.append(f"(lines {start}-{end}):\n{func_src}")

            for ln in standalone_lines:
                chunks.append(f"{ln}:{source_lines[ln - 1]}")

            return TextHelper.limit_strings("\n\n".join(chunks), n=max_output_lines)
        
        output = extract_function_matches(file_path, search_term)

        if TextHelper.count_tokens(output) > 3000:
            return f"Search results are too long. Please refine your search term into more specific terms."
        else:
            return output

class DirBrowser:
    """
    Manages file system navigation and reading operations.
    Handles directory listing, file content retrieval, and structural analysis.
    """
    
    def __init__(self):
        pass
    
    def get_function_ranges(self, file_path: str) -> list[tuple[int, int, str]]:
        """
        Parse a script file and extract function ranges.
        
        Arguments:
            file_path: path to script file to analyze
        
        Returns:
            List of tuples (start_line, end_line, function_name)
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source_lines = f.read().splitlines()
        except Exception as e:
            raise ToolRegistry.Error(ToolRegistry.Error.ErrorType.FILE_NOT_FOUND.name, f"Error reading '{file_path}': {e}")
        
        try:
            tree = ast.parse("\n".join(source_lines), filename=file_path)
        except SyntaxError as e:
            raise ToolRegistry.Error(ToolRegistry.Error.ErrorType.SYNTAX_ERROR.name, f"Error parsing '{file_path}': {e}, {traceback.format_exc()}")

        func_ranges: list[tuple[int, int, str]] = []  # (start, end, name)
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = getattr(node, 'lineno', None)
                    end = getattr(node, 'end_lineno', None)
                    if start is not None and end is not None:
                        func_ranges.append((start, end, node.name))
        return func_ranges
    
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
                items = sorted(os.listdir(path))
                dirs = [i for i in items if not i.startswith('.') and os.path.isdir(os.path.join(path, i))]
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
                        structural_truncation: bool = False, get_function_ranges_callback=None, 
                        search_in_file_callback=None) -> str:
        """
        Retrieves file contents with optional filtering based on search term and line numbers.
        
        Arguments:
            file_path: filesystem path to target file
            search_start_line: optional start line number to begin extraction (1-indexed)
            search_end_line: optional end line number to end extraction (1-indexed)
            search_term: optional text pattern to filter matching lines
            limit: maximum output size (-1 for unlimited)
            add_line_numbers: whether to add line numbers to output
            structural_truncation: whether to show skeleton for large files
            get_function_ranges_callback: callback to get function ranges from file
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
        
        def format_class_skeleton(node, source: str) -> str:
            """Format class with method signatures."""
            import ast
            lines = source.splitlines()
            result = [f"\n## Line {node.lineno}: class {node.name}:"]
            
            # Get docstring if exists
            docstring = ast.get_docstring(node)
            if docstring:
                first_line = docstring.split('\n')[0]
                result.append(f'    """{first_line}..."""\n')
            
            # List all methods
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [arg.arg for arg in item.args.args]
                    result.append(f"    Line {item.lineno}: def {item.name}({', '.join(args)})")
            
            return "\n".join(result) + "\n"
        
        def format_function_skeleton(node, source: str) -> str:
            """Format function signature with docstring."""
            import ast
            args = [arg.arg for arg in node.args.args]
            signature = f"Line {node.lineno}: def {node.name}({', '.join(args)})"
            
            docstring = ast.get_docstring(node)
            if docstring:
                first_line = docstring.split('\n')[0]
                return f"{signature}\n    '''{first_line}...'''\n"
            return f"{signature}\n"
        
        def show_head_tail_summary(lines: list, file_path: str) -> str:
            """Show first 500 and last 500 lines with summary in middle."""
            total = len(lines)
            head = lines[:500]
            tail = lines[-500:]
            
            result = f"=== {file_path} ({total} lines) ===\n\n"
            result += "=== First 500 lines ===\n"
            result += "".join(head)
            result += f"\n\n... [{total - 1000} lines omitted] ...\n\n"
            result += "=== Last 500 lines ===\n"
            result += "".join(tail)
            result += "\n\nTIP: Use get_file_content with start_line/end_line to view specific sections"
            
            return result
        
        if search_term and search_in_file_callback:
            return search_in_file_callback(file_path, search_term)
        
        if search_start_line is None and search_end_line is None and structural_truncation == True:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                line_count = sum(1 for _ in f)
            
            if line_count > 1000:
                return show_head_tail_summary(lines, file_path)

        if get_function_ranges_callback:
            func_ranges = get_function_ranges_callback(file_path)

            if search_start_line is not None:
                for start, end, name in func_ranges:
                    if start <= search_start_line <= end and start < search_start_line:
                        logger.debug(f"Adjusting start line {search_start_line} to {start} (function {name})")
                        search_start_line = start

            if search_end_line is not None:
                for start, end, name in func_ranges:
                    if start <= search_end_line <= end and end > search_end_line:
                        logger.debug(f"Adjusting end line {search_end_line} to {end} (function {name})")
                        search_end_line = end

        logger.debug(f"search start line: {search_start_line}, search end line: {search_end_line}")

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            if search_start_line is not None or search_end_line is not None:
                lines = f.readlines()
                start_idx = max(0, (search_start_line or 1) - 1)
                end_idx = min(len(lines), search_end_line or len(lines))
                content = "".join(lines[start_idx:end_idx])
                if add_line_numbers:
                    numbered_content = add_line_numbers_to_content(content, start_idx + 1)
                    result = f"Lines {start_idx+1}-{end_idx} of {file_path}:\n{numbered_content}"
                else:
                    result = f"Lines {start_idx+1}-{end_idx} of {file_path}:\n{content}"
            else:
                content = f.read()
                if add_line_numbers:
                    numbered_content = add_line_numbers_to_content(content, 1)
                    result = numbered_content
                else:
                    result = content

        return TextHelper.limit_strings(result, n=limit) if limit != -1 else result
 
class SnapshotStore:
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
            
            logger.info(f"Checkpoint created: {name} (ID: {checkpoint_id})")
            
            files_count = len(new_files_created or [])
            return f"Checkpoint '{name}' created successfully (ID: {checkpoint_id}). State saved including {files_count} modified files."
            
        except Exception as e:
            error_msg = f"Failed to create checkpoint '{name}': {str(e)}"
            logger.error(error_msg)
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
                
                if result.returncode != 0:
                    logger.warning(f"Git stash apply had issues: {result.stderr}")
            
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
            
            logger.info(success_msg)
            return True, success_msg, cot_snapshot, restored_state
            
        except Exception as e:
            error_msg = f"Failed to restore checkpoint '{name}': {str(e)}"
            logger.error(error_msg)
            return False, error_msg, [], {}

class TestRunner:
    """
    Manages test-related operations including running code, generating tests, and executing repository tests.
    Handles test file creation, syntax validation, and test execution with various test runners.
    """
    
    def __init__(self, test_runner: str = "pytest", test_runner_mode: str = "FILE", file_ops: 'FileIO' = None):
        self.test_runner = test_runner
        self.test_runner_mode = test_runner_mode
        self.file_ops = file_ops
    
    def _check_dependency_errors(self, output: str, custom_signatures: list[str] = []) -> bool:
        """
        Check if the output contains dependency errors.
        Includes both Python and JavaScript error patterns.
        """
        dependency_error_signatures = [
            # Python errors
            "ModuleNotFoundError",
            "No module named",
            "ImportError: cannot import name",
            "ImportError: No module named",
            "ImportError: attempted relative import",
            "ImportError: cannot import module",
            "ImportError: attempted import error",
            "ImportError: DLL load failed",
            "ImportError: dynamic module does not define",
            "ImportError: cannot import",
            "ImportError: missing dependency",
            "ImportError: failed to import",
            "ImportError: cannot open shared object file",
            "ImportError: cannot load library",
            "ImportError: undefined symbol",
            "ImportError: bad magic number",
            "ImportError: incompatible library",
            "pkg_resources.DistributionNotFound",
            "pkg_resources.VersionConflict",
            "ModuleNotFoundError:",
            "ImportError:",
            "INTERNALERROR",
            "No module named",
            "Could not find a version that satisfies the requirement",
            "ERROR: Could not find a version that satisfies the requirement",
            "ERROR: No matching distribution found for",
            "ImportError",
            "not configured",
            "ModuleNotFoundError",
            "No module named",
            "missing module named",
            "missing dependency",
            "Failed to import",
            "Could not import",
            "cannot import",
            "cannot open shared object file",
            "undefined symbol",
            "bad magic number",
            "incompatible library",
            # JavaScript/Node.js errors
            "Cannot find module",
            "Error: Cannot find module",
            "MODULE_NOT_FOUND",
            "npm ERR",
            "yarn error",
            "yarn ERR",
            "pnpm ERR",
            "command not found:",
            "command not found: jest",
            "command not found: mocha",
            "command not found: node",
            "command not found: npx",
            "Error: Cannot resolve module",
            "Module not found:",
            "Cannot resolve",
            "ENOENT",
            "npm error code",
            "npm ERR! code",
        ]
        output_lower = output.lower()
        return any(sig.lower() in output_lower for sig in (dependency_error_signatures + custom_signatures))
    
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
    
    def generate_tests(self, file_path: str, test_code: str, generated_test_files: list) -> str:
        """
        Create a new test script to the specified test file.
        
        Arguments:
            file_path: path to the test file to create or modify
            test_code: the full test code block to insert
            generated_test_files: list to track generated test files
        
        Returns:
            Success message with context or error message
        """
        # Ensure directory exists
        dir_name = os.path.dirname(file_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)

        # Normalize newline handling
        test_fn = (test_code or "").strip()
        if not test_fn:
            return "Error: test_function_code cannot be empty."

        new_content = test_fn + "\n"
        # Validate standalone content before writing
        is_err, err = self.file_ops.check_syntax_error(new_content)
        if is_err:
            return f"Error: generated test function has syntax error: {err}"

        self.file_ops.save(file_path, new_content)

        # Track for exclusion from final patch
        rel = os.path.relpath(file_path)
        if rel not in generated_test_files:
            generated_test_files.append(rel)

        # For new files, show first 50 lines
        lines = new_content.split('\n')
        context_lines = []
        for i in range(min(50, len(lines))):
            line_num = i + 1
            context_lines.append(f">>> {line_num:4}| {lines[i]}")
        context = "\n".join(context_lines)
        return f"Tests created in '{rel}'.\n\nHere is the created test file (lines 1-{min(50, len(lines))}):\n\n{context}"
    
    def run_repo_tests(self, file_paths: List[str]) -> str:
        """
        Runs the tests for the repository using the configured test runner.
        
        Arguments:
            file_paths: list of test file paths to run
        
        Returns:
            Test execution results or summary
        """
        def summarize_test_results(output: str) -> str:
            """Summarize the test results."""
            summary_test_results_prompt = textwrap.dedent("""
            You are a test result analyzer. You will be provided with the raw output of the tests. Your task is to analyze the test results and provide a summary of the test results including:
            - Total number of tests
            - Total number of passed tests
            - Total number of failed tests
                - For each failed test, provide the test name, error message, the root cause of the failure, and traceback of the failure.
                - Gropu the failures by the same root cause of the failure.
            - Total number of errored tests
                - For each errored test, provide the test name, error message, and the root cause of the error.
                - Gropu the errored tests by the same root cause of the error.
            **DO NOT INCLUDE xfailed tests, and skipped tests in the summary.**

            Here is the test results:
            {output}
            """).strip()

            retry = 1
            while retry < 5:
                try:                    
                    raw_text, _ = Network.make_request(messages=[{"role": "user", "content": summary_test_results_prompt.format(output=output)}], model=DEEPSEEK_MODEL)
                    return raw_text
                except Exception as e:
                    logger.error(f"Exception in summarize_test_results: {e}")
                    retry += 1

            return "Error: Test result are too big. Please try again with a smaller test suite."
    
        if self.test_runner == "pytest":
            file_paths_str = ", ".join([f"'{f}'" for f in file_paths])
            cmd = PYTEST_COMMAND_TEMPLATE.format(file_paths=file_paths_str, version_compatibility_fix=VERSION_COMPATIBILITY_FIX)
            print(f"Running command: {cmd}")
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=150)
            output = (result.stdout or "") + (result.stderr or "")
        elif self.test_runner == "unittest":
            output = ""
            for file_path in file_paths:
                result = subprocess.run(
                    ["python", file_path],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                current_output = (result.stdout or "") + (result.stderr or "")
                output += current_output
        elif self.test_runner in ("node", "jest", "mocha", "vitest", "npx jest", "npx mocha", "npx vitest"):
            output = ""
            for file_path in file_paths:
                # Handle different JavaScript test runners
                if self.test_runner in ("jest", "npx jest"):
                    # Jest supports file paths directly
                    cmd = f"npx jest {file_path} --no-coverage"
                elif self.test_runner in ("mocha", "npx mocha"):
                    # Mocha supports file paths directly
                    cmd = f"npx mocha {file_path}"
                elif self.test_runner in ("vitest", "npx vitest"):
                    # Vitest supports file paths directly
                    cmd = f"npx vitest run {file_path}"
                elif self.test_runner == "node":
                    # Direct node execution
                    cmd = f"node {file_path}"
                else:
                    # Fallback for other JS runners
                    cmd = f"{self.test_runner} {file_path}"
                
                print(f"Running command: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=150)
                current_output = (result.stdout or "") + (result.stderr or "")
                output += current_output
        else:
            if self.test_runner_mode == "MODULE":
                modules = [filepath_to_module(f, os.getcwd(), self.test_runner) for f in file_paths]
                cmd = f"{self.test_runner} {' '.join(modules)}"
                print(f"Running command: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=150)
                output = (result.stdout or "") + (result.stderr or "")
            else:
                files_to_test = [clean_filepath(f, os.getcwd(), self.test_runner) for f in file_paths]
                cmd = f"{self.test_runner} {' '.join(files_to_test)}"
                print(f"Running command: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=150)
                output = (result.stdout or "") + (result.stderr or "")
            if self._check_dependency_errors(output):
                file_paths_str = ", ".join([f"'{f}'" for f in file_paths])
                cmd = PYTEST_COMMAND_TEMPLATE.format(file_paths=file_paths_str, version_compatibility_fix=VERSION_COMPATIBILITY_FIX)
                print(f"Running command: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=150)
                output = (result.stdout or "") + (result.stderr or "")

        output = self._truncate_output(output)

        number_of_tokens = TextHelper.count_tokens(output) 
        if number_of_tokens > 3000:
            logger.info(f"Test output is too big, summarizing the test results. Number of tokens: {number_of_tokens}")
            return summarize_test_results(output)
        else:
            return output

class SourcePatcher:
    """
    Manages code editing operations including targeted text replacement and syntax validation.
    Handles search/replace operations with similarity matching and error detection.
    """
    
    def __init__(self, file_ops: 'FileIO' = None):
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
                    is_error, error = self.file_ops.check_syntax_error(new_content)
                    if not is_error:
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
                    else:
                        error.message = "code edit failed. " + error.message
                        raise error
                except Exception as e:
                    return f"Error: syntax error in file {file_path}. {str(e)}"
            case num_hits:
                return f"Error: search string found {num_hits} times in file '{file_path}'.\nPlease reformulate your search and replace to apply only one change."

class ToolRegistry:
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
            except ToolRegistry.Error as e:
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
    
    def _check_syntax_error(self,content:str,file_path:str="<unknown>")->bool:
        try:
            ast.parse(content, filename=file_path)
            return False, None
        except SyntaxError as e:
            logger.error(f"Syntax error: {e}")
            return True, f"Syntax error. {str(e)}"

    def _save(self,file_path: str, content: str)->str:
        is_syntax_error, error = self._check_syntax_error(content)
        if not is_syntax_error:
            with open(file_path, "w") as file:
                file.write(content)
            # self.new_files_created.append(file_path)
            return f"File {file_path} saved successfully"
        else:
            logger.error(f"Error saving file: {error.message}")
            error.message="Error saving file. "+error.message
            raise ToolRegistry.Error(ToolRegistry.Error.ErrorType.SYNTAX_ERROR.name,error.message)

    def get_final_git_patch(self) -> str:
        '''
        Generates git diff patch containing all modifications in working directory
        Useful for capturing comprehensive change summary before finalization
        '''
        try:
            # Generate git add commands for all code file extensions plus config files
            command = f"""
            shopt -s globstar

            cp .gitignore .gitignore.backup 2>/dev/null || true
            echo 'src/agent.py' >> .gitignore
            echo 'src/agent_runner.py' >> .gitignore
            
            git add * 2>/dev/null || true

            git diff --cached > .patch.txt
            cat .patch.txt

            mv .gitignore.backup .gitignore 2>/dev/null || true
            """
            print("Generating git patch...")
            output = subprocess.run(["bash", "-c", command], timeout=30, capture_output=True, text=True)
            
            # output = output.stdout.decode("utf-8") + '\n' + output.stderr.decode("utf-8")
            return output.stdout
        except Exception as e:
            logger.error(f"Error generating git patch: {e}")
            return f"Error generating git patch: {e}"

def _build_reflection_prompt(cot, step: int, interval: int, baseline_test_status, last_metacog_step: int) -> str:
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
    recent_steps = cot.entries[last_metacog_step:] if last_metacog_step > 0 else cot.entries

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

class TaskToolkit(ToolRegistry):

    def __init__(self, available_tools: Optional[list[str]] = [], test_runner: str = "pytest", test_runner_mode: str = "FILE", initial_checkpoint=None):
        self.new_files_created=[]
        self.available_tools = available_tools
        self.test_runner=test_runner
        self.test_runner_mode=test_runner_mode
        self.generated_test_files=[]
        self.initial_checkpoint=initial_checkpoint
        self.observation_dir = ".observation"
        self.repo_dir = "."
        self.saved_observation_counter = 0
        # Create observation directory if it doesn't exist
        os.makedirs(self.observation_dir, exist_ok=True)
        
        # Initialize file operations utility
        self.file_ops = FileIO(new_files_created=self.new_files_created)
        
        # Initialize managers
        self.search_manager = CodeFinder()
        self.file_system_manager = DirBrowser()
        self.checkpoint_manager = SnapshotStore(checkpoint_dir=".checkpoints")
        self.test_manager = TestRunner(test_runner=test_runner, test_runner_mode=test_runner_mode, file_ops=self.file_ops)
        self.code_edit_manager = SourcePatcher(file_ops=self.file_ops)
        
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
            logger.info(f"Saved large observation to {file_path} ({len(observation)} characters)")
            return file_path
        except Exception as e:
            logger.error(f"Failed to save observation to {file_path}: {e}")
            return f"Error: Failed to save observation: {e}"
      
    def get_final_git_patch(self) -> str:
        """
        Generate a clean unified diff (staged changes only) that tools like `patch`
        or `git apply` can consume.
        """
        try:
            exclude = {"src/agent.py", "src/agent_runner.py"}
            try:
                for _p in getattr(self, "generated_test_files", []):
                    exclude.add(os.path.relpath(_p))
            except Exception:
                pass

            observation_dir = getattr(self, "observation_dir", ".observation")
            if os.path.exists(observation_dir):
                try:
                    for root, dirs, files in os.walk(observation_dir):
                        for file in files:
                            file_path = os.path.relpath(os.path.join(root, file))
                            exclude.add(file_path)
                except Exception:
                    pass
            logger.debug(f"Excluding files from patch: {exclude}")

            to_add = subprocess.run(
                ["git", "ls-files", "-m", "-o", "--exclude-standard"],
                capture_output=True, text=True, timeout=30, check=True
            ).stdout.splitlines()

            if to_add:
                subprocess.run(["git", "add", "--"] + to_add, check=True, timeout=30)

            diff = subprocess.run(
                ["git", "diff", "--cached", "--no-color", "--unified=3"],
                capture_output=True, text=True, timeout=30, check=True
            )

            if diff.stderr:
                logger.warning("git diff (stderr): %s", diff.stderr.strip())

            patch_text = diff.stdout or ""
            return patch_text
        except Exception as e:
            logger.exception("Error generating git patch")
            return f"Error generating git patch: {e}"

    @ToolRegistry.tool
    def list_directory_structure(self, file_path: str = ".", depth: int = 1) -> str:
        '''
        Lists the directory structure of the repository
        Arguments:
            file_path: the directory path to list (default: ".")
            depth: maximum depth to traverse (default: 1)
        '''
        return self.file_system_manager.list_directory_structure(file_path=file_path, depth=depth)
    
    @ToolRegistry.tool
    def get_file_content(self,file_path: str, search_start_line: int = None, search_end_line: int = None, search_term: str = None)->str:
       
        '''
        Retrieves file contents with optional filtering based on search term and line numbers
        Arguments:
            file_path: filesystem path to target file.
            search_start_line: optional start line number to begin extraction (1-indexed)
            search_end_line: optional end line number to end extraction (1-indexed)
            search_term: optional text pattern to filter matching lines
        '''
        return self.file_ops.get_file_content(file_path,search_start_line,search_end_line,search_term, add_line_numbers=True, limit=1000, structural_truncation=True)
    
    @ToolRegistry.tool
    def search_in_all_files_content(self, grep_search_command: str) -> str:
        '''
        Performs grep search across all files in the codebase
        Arguments:
            grep_search_command: grep search command to locate (e.g., "grep -rn --include='*.py' . -e 'search_pattern'")
        Output:
            locations where pattern was found with file paths and line numbers
        '''
        return self.search_manager.search_in_all_files(grep_search_command)

    @ToolRegistry.tool  
    def bidirectional_search(self, function_name: str, search_context: str = "") -> str:
        '''
        Performs comprehensive bidirectional search: finds both the implementation (backward) and all usages (forward) of a function/method. Use this when you need complete understanding of how a component works and where it's used.
        Arguments:
            function_name: Function or method name to search for
            search_context: Optional context about what you're investigating
        Output:
            Combined backward (implementation) and forward (usage) analysis
        '''
        logger.info(f"Bidirectional search for: {function_name}, context: {search_context}")
        
        backward_cmd = f"grep -rn --include='*.py' . -e 'def {function_name}('"
        backward_results = self.search_in_files(backward_cmd)
        
        forward_cmd = f"grep -rn --include='*.py' . -e '.{function_name}('"
        forward_results = self.search_in_files(forward_cmd)
        
        forward_cmd2 = f"grep -rn --include='*.py' . -e '{function_name}('"
        forward_results2 = self.search_in_files(forward_cmd2)
        
        def count_matches(result_str):
            if "No matches found" in result_str or "Error:" in result_str:
                return 0
            lines = result_str.strip().split('\n')
            count = 0
            for line in lines:
                line = line.strip()
                if line and ':' in line and not line.startswith('#'):
                    parts = line.split(':', 2)
                    if len(parts) >= 2:
                        count += 1
            return count
        
        impl_count = count_matches(backward_results)
        usage_count = count_matches(forward_results) + count_matches(forward_results2)
        
        backward_failed = "Error:" in backward_results
        forward_failed = "Error:" in forward_results and "Error:" in forward_results2
        
        analysis = textwrap.dedent(f"""
        Bidirectional Search Results for: {function_name}
        {'='*60}
        {f"Context: {search_context}" if search_context else ""}
        
        ## Summary
        - Implementations found: {impl_count}
        - Usage locations found: {usage_count}
        """)
        
        if backward_failed or forward_failed:
            analysis += textwrap.dedent(f"""
        
        ⚠️  **WARNING: Grep search encountered errors**
        - This may result in incomplete or inaccurate counts
        - Recommendation: Manually verify with direct search_in_files() calls
        
        """)
        
        analysis += textwrap.dedent(f"""
        
        ## BACKWARD: Implementation (Where is it defined?)
        
        {backward_results}
        
        ## FORWARD: Usages (Where is it called?)
        
        {forward_results}
        
        {forward_results2 if usage_count > 5 else ""}
        
        ## Impact Radius Assessment
        
        """)
        
        if usage_count == 0 and not forward_failed:
            analysis += "❌ **ERROR**: No usages found. This might be dead code or wrong function name.\n"
        elif usage_count == 0 and forward_failed:
            analysis += textwrap.dedent(f"""
            ❌ **ERROR**: Grep search failed - cannot determine usage count
            
            **REQUIRED ACTION**: Manually search for usages:
            1. Try: search_in_files("grep -rn --include='*.py' . -e '{function_name}'")
            2. Count the number of results manually
            3. Use that count to make your decision
            
            **DO NOT proceed with fixes until you know the actual usage count.**
            
            """)
        elif usage_count <= 3:
            analysis += f"✓ **Low Impact** ({usage_count} call sites)\n"
            analysis += f"   - Fixing at call sites MAY be acceptable\n"
            analysis += f"   - But FIRST check: Does the method handle edge cases properly?\n"
            analysis += f"   - If you fix one caller, will others need the same fix?\n"
        elif usage_count <= 10:
            analysis += f"⚠️  **Medium Impact** ({usage_count} call sites)\n"
            analysis += f"   - ⚠️  WARNING: Fixing each caller individually is error-prone\n"
            analysis += f"   - RECOMMENDED: Fix the method itself to avoid code duplication\n"
            analysis += f"   - You would need to modify {usage_count} locations - high risk of missing some\n"
        else:
            analysis += f"🔴 **High Impact** ({usage_count}+ call sites)\n"
            analysis += f"   - ⛔ MANDATORY: You MUST fix the method itself, NOT individual callers\n"
            analysis += f"   - Fixing {usage_count}+ call sites individually is NOT acceptable\n"
            analysis += f"   - This is a clear sign the method needs better edge case handling\n"
        
        analysis += textwrap.dedent(f"""
        
        ## 🎯 DECISION: Where Should You Fix This?
        
        Based on {usage_count} call sites found:
        """)
        
        if usage_count <= 3:
            analysis += textwrap.dedent("""
        
        **Decision: MAY fix at call sites, but verify first**
        
        ✓ Action Plan:
        1. Read the method implementation (get_file_content)
        2. Check: Does it handle edge cases for default/empty parameters?
        3. If NO: Consider fixing the method instead (benefits all callers)
        4. If YES and issue is caller-specific: OK to fix at call site
        """)
        elif usage_count <= 10:
            analysis += textwrap.dedent(f"""
        
        **Decision: SHOULD fix the method itself (recommended)**
        
        ⚠️  Warning: Fixing {usage_count} call sites is error-prone
        
        ✓ Action Plan:
        1. Read the method implementation
        2. Identify what edge case handling is missing
        3. Fix the method to handle defaults/empty parameters properly
        4. Test thoroughly (affects {usage_count} call sites)
        5. Verify no regressions
        """)
        else:
            analysis += textwrap.dedent(f"""
        
        **Decision: MUST fix the method itself (mandatory)**
        
        ⛔ STOP: Do NOT attempt to fix {usage_count}+ individual call sites
        
        ✓ Action Plan:
        1. Read the method implementation (get_file_content)
        2. Identify what edge case handling is missing
        3. Add proper fallback logic in the method
        4. **This is the ONLY acceptable approach**
        5. Test thoroughly (affects {usage_count}+ call sites)
        """)
        
        return analysis

    @ToolRegistry.tool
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
            search_term=search_term, 
            get_function_ranges_callback=self.file_system_manager.get_function_ranges
        )
       
    @ToolRegistry.tool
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
    
    @ToolRegistry.tool
    def create_checkpoint_tool(self, checkpoint_name: str, reason: str) -> str:
        '''
        Creates a checkpoint of the current state for potential rollback. Use this before attempting risky changes or when you've made significant progress you want to preserve.
        Arguments:
            checkpoint_name: short descriptive name for the checkpoint (e.g., "before_refactor", "working_tests", "initial_fix")
            reason: brief explanation of why you're creating this checkpoint (e.g., "Before attempting complex refactoring", "Tests passing, saving progress")
        Output:
            Confirmation message with checkpoint ID
        '''
        metadata = {
            'reason': reason,
            'step': getattr(self, '_current_step', 0),
            'tool_usage': dict(self.tool_invocations)
        }
        
        cot_snapshot = getattr(self, '_cot_snapshot_cache', [])
        
        return self.checkpoint_manager.create_checkpoint(
            name=checkpoint_name,
            cot_snapshot=cot_snapshot,
            metadata=metadata,
            new_files_created=self.new_files_created,
            generated_test_files=self.generated_test_files,
            tool_invocations=self.tool_invocations
        )
    
    @ToolRegistry.tool
    def list_checkpoints_tool(self) -> str:
        '''
        Lists all available checkpoints with their metadata. Use this to see what checkpoints are available for rollback.
        Output:
            List of checkpoints with creation time, step number, and file counts
        '''
        return self.checkpoint_manager.list_checkpoints()
    
    @ToolRegistry.tool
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
            self.new_files_created = restored_state.get('new_files_created', [])
            self.generated_test_files = restored_state.get('generated_test_files', [])
            self._rollback_occurred = True
            self._rollback_message = message
        
        return message

    @ToolRegistry.tool
    def generate_tests(self, file_path: str, test_code: str) -> str:
        '''
        Create a new test script to the specified test file. If the test_code content is large, please generate small test files multiple times instead of generating a large test file at once.

        Arguments:
            file_path: path to the test file to create or modify
            test_code: the full test code block to create (class(es), function(s), and/or helpers)
        '''
        return self.test_manager.generate_tests(
            file_path=file_path,
            test_code=test_code,
            generated_test_files=self.generated_test_files
        )

    @ToolRegistry.tool
    def run_repo_tests(self,file_paths:List[str])->str:
        '''
        Runs the tests for the repository. This tool will only run the tests for the files provided.
        Arguments:
            file_paths: path of the files to run the tests for.
        Output:
            Returns the stdout/stderr from the executed files.
        '''
        return self.test_manager.run_repo_tests(file_paths=file_paths)

    @ToolRegistry.tool
    def think(self,thought:str)->str:
        """"Use the tool to think about something. It will not obtain new information or make any changes to the repository, but just log the thought. Use it when complex reasoning or brainstorming is needed. For example, if you explore the repo and discover the source of a bug, call this tool to brainstorm several unique ways of fixing the bug, and assess which change(s) are likely to be simplest and most effective. Alternatively, if you receive some test results, call this tool to brainstorm ways to fix the failing tests.
        Arguments:
            thought: Your thoughts.
        Output:
            Confirmation that the thought has been logged.
        """
        return "ok"

    @ToolRegistry.tool
    def finish(self):
        '''
        Signals completion of the current workflow execution
        Arguments:
            None
        '''
        return "finish"

    @ToolRegistry.tool
    def finish_test_runner_and_mode(self, test_runner: str, test_runner_mode: str, example_test_file: str):
        '''
        Signals completion of the test runner and mode finding workflow execution
        Arguments:
            test_runner: The test runner command. Maybe you need to find the full path of the file from the root of the repository.
            test_runner_mode: The test runner mode. Either 'FILE' or 'MODULE' (default is FILE)
            example_test_file: One example test file full path to test the test runner and mode. It must be a test file that actually exists in the repository.
        '''
        file_paths = [example_test_file]
        
        # Handle JavaScript test runners
        js_test_runners = ["jest", "mocha", "vitest", "node", "npx jest", "npx mocha", "npx vitest"]
        is_js_runner = any(js_runner in test_runner.lower() for js_runner in js_test_runners)
        
        if test_runner != 'pytest' and test_runner != 'unittest':
            # For JavaScript runners, always use FILE mode
            if is_js_runner:
                test_runner_mode = "FILE"
                # Build command for JavaScript test runners
                if "jest" in test_runner.lower():
                    cmd = f"npx jest {example_test_file} --no-coverage"
                elif "mocha" in test_runner.lower():
                    cmd = f"npx mocha {example_test_file}"
                elif "vitest" in test_runner.lower():
                    cmd = f"npx vitest run {example_test_file}"
                elif "node" in test_runner.lower():
                    cmd = f"node {example_test_file}"
                else:
                    cmd = f"{test_runner} {example_test_file}"
            else:
                # For other runners (Python custom runners, etc.)
                if test_runner_mode == "MODULE":
                    _file_paths = [filepath_to_module(f, self.repo_dir, test_runner) for f in file_paths]
                else:
                    _file_paths = [clean_filepath(f, self.repo_dir, test_runner) for f in file_paths]
                cmd = f"{test_runner} {' '.join(_file_paths)}"
            
            try:
                logger.info(f"Get Test Runner Mode Command: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                output = (result.stdout or "") + (result.stderr or "")

                logger.info(f"Get Test Runner Mode Output: {output}")
                # For JavaScript, check for different error patterns
                js_error_patterns = ["invalid command", "command not found", "Cannot find module", 
                                   "Error: Cannot find module", "npm ERR", "yarn error",
                                   "command not found: jest", "command not found: mocha"]
                has_dependency_error = self.test_manager._check_dependency_errors(output, js_error_patterns if is_js_runner else ["invalid command", "command not found"])
                if not has_dependency_error:
                    return test_runner, test_runner_mode, False
            except Exception as e:
                logger.info(f"Error getting test runner mode: {e}")
        
        # Only fallback to pytest for Python projects, not JavaScript
        if not is_js_runner:
            try:
                file_paths_str = f"'{example_test_file}'"
                cmd = PYTEST_COMMAND_TEMPLATE.format(
                    file_paths=file_paths_str, 
                    version_compatibility_fix=VERSION_COMPATIBILITY_FIX
                )
                cmd = cmd.replace("pytest.main([", "pytest.main(['-q', '--collect-only', ")
                
                logger.info(f"Testing pytest fallback: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                output = (result.stdout or "") + (result.stderr or "")
                
                logger.info(f"Pytest fallback output: {output}")
                has_dependency_error = self.test_manager._check_dependency_errors(output)
            except Exception as e:
                logger.warning(f"Error testing pytest fallback: {e}")
                has_dependency_error = True

            return "pytest", "FILE", has_dependency_error
        else:
            # For JavaScript projects, fallback to jest
            try:
                cmd = f"npx jest {example_test_file} --no-coverage"
                logger.info(f"Testing jest fallback: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                output = (result.stdout or "") + (result.stderr or "")
                logger.info(f"Jest fallback output: {output}")
                js_error_patterns = ["Cannot find module", "Error: Cannot find module", "npm ERR", 
                                   "command not found: jest", "command not found: npx"]
                has_dependency_error = self.test_manager._check_dependency_errors(output, js_error_patterns)
            except Exception as e:
                logger.warning(f"Error testing jest fallback: {e}")
                has_dependency_error = True
            
            return "jest", "FILE", has_dependency_error

def filepath_to_module(file_path: str, repo_path: str, test_runner: str) -> str:
    """Convert file path to module notation."""
    root_path = os.path.abspath(repo_path)
    abs_filepath = os.path.abspath(file_path)
    module_path = os.path.splitext(abs_filepath)[0]
    if module_path.startswith(root_path):
        module_path = module_path[len(root_path):].lstrip(os.path.sep)
    else:
        parent_path = os.path.dirname(root_path)
        if module_path.startswith(parent_path):
            module_path = module_path[len(parent_path):].lstrip(os.path.sep)
    test_runner_dir = os.path.dirname(test_runner)
    if test_runner_dir and module_path.startswith(test_runner_dir):
        module_path = module_path[len(test_runner_dir):].lstrip(os.path.sep)
    
    result = module_path.replace(os.path.sep, '.')
    print("final module: ", result)
    return result

def clean_filepath(file_path: str, repo_path: str, test_runner: str) -> str:
    root_path = os.path.abspath(repo_path)
    abs_filepath = os.path.abspath(file_path)
    
    module_path = os.path.splitext(abs_filepath)[0]
    if module_path.startswith(root_path):
        module_path = module_path[len(root_path):].lstrip(os.path.sep)

    test_runner_dir = os.path.dirname(test_runner)
    if test_runner_dir and module_path.startswith(test_runner_dir):
        module_path = module_path[len(test_runner_dir):].lstrip(os.path.sep)

    return module_path

def strip_code_markers(response: str) -> str:
    """Clean code response by removing markdown code blocks for multiple languages"""
    response = response.strip()
    
    lines = response.split('\n')
    filtered_lines = [line for line in lines if '```' not in line]
    response = '\n'.join(filtered_lines).strip()
    
    return response

def run_fix_workflow(problem_statement: str, *, timeout: int, run_id_1: str,\
    test_runner: str = "pytest", test_runner_mode: str = "FILE", n_max_steps = WORKFLOW_STEP_LIMIT, initial_checkpoint=None) -> tuple[str, List[str], List[str]]:
    global run_id, workflow_start_time
    run_id=run_id_1
    workflow_start_time = time.time()
    cot=COT(recent_window=HISTORY_WINDOW_SIZE, batch_len=COMPRESS_CHUNK_SIZE)
    tool_manager=TaskToolkit(
        available_tools=[
            "get_file_content",
            "search_in_all_files_content",
            "search_in_specified_file_v2",
            "apply_code_edit",
            "create_checkpoint_tool",
            "list_checkpoints_tool",
            "rollback_to_checkpoint_tool",
            "generate_tests",
            "bidirectional_search",
            "run_repo_tests",
            "think",
            "finish"
        ],
        initial_checkpoint=initial_checkpoint,
        test_runner=test_runner,
        test_runner_mode=test_runner_mode
    )
    logger.info(f"Available tools: {tool_manager.available_tools}")
    
    system_prompt = FIX_TASK_SYSTEM_PROMPT.format(tools_docs=tool_manager.get_tool_docs(), problem_statement=problem_statement,format_prompt=FORMAT_PROMPT)
    instance_prompt = FIX_TASK_INSTANCE_PROMPT_TEMPLATE.format(problem_statement=problem_statement)
    return run_agent_loop(
        cot,
        tool_manager,
        system_prompt,
        instance_prompt,
        n_max_steps,
        timeout,
        [GLM_V46_MODEL, KIMI_MODEL],
        log_prefix="FIX_MAIN_AGENT"
    )

def extract_and_write_files(solution_text: str, target_directory: str = ".") -> list:
    import os
    import re
    if not solution_text.strip():
        return []
    output_files = []

    def save_file(filename: str, content: str):
        if not filename or not content.strip():
            return
        full_path = os.path.join(target_directory, filename)
        dir_path = os.path.dirname(full_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content.strip() + '\n')
        output_files.append(full_path)
        print(f"Created file: {full_path}")

    lines = solution_text.split('\n')
    current_file = None
    current_content = []

    for line in lines:
        stripped = line.strip()
        if not current_file:
            current_file = stripped
            continue
        if stripped.startswith('************'):
            if current_file:
                save_file(current_file, '\n'.join(current_content))
            current_file = None
            current_content = []
            continue
        if current_file:
            current_content.append(line)

    if current_file:
        save_file(current_file, '\n'.join(current_content))

    return output_files

def generate_initial_code(problem_desc: str, skeleton_code: str, temp: float = 0.7) -> str:
    print("[GENERATE_INITIAL_SOLUTION] Starting solution generation >>>")
    SOLUTION_GENERATION_PROMPT = textwrap.dedent(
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
        9. **IMPORTANT**: Add a comment at the end of each function/class that lists all edge cases handled, using the format: `# Handled Edge Cases: [list of edge cases]`

        Return only the final code.
        
        Response Examples:
        ```
        file1
        {{content}}
        ************
        file2
        {{content}}
        ```
        """
    )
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
        ```
        file1
        {{content}}
        ************
        file2
        {{content}}
        ```
        """
    )
    attempt_count = 0
    generation_payload = [
        {"role": "system", "content": SOLUTION_GENERATION_PROMPT},
        {
            "role": "user",
            "content": f"Problem Statement:\n{problem_desc}\n\nInitial files:\n{skeleton_code}\nGenerate the complete and correct implementation in files.\n\nSTRICT REQUIREMENT: - You **MUST** output the **file name** along with file content.\nexample:\n```\nfile1\ncontents of file1\n************\nfile2\ncontents of file2\n```",
        },
    ]
    chosen_model = QWEN_MODEL
    print("[GENERATE_INITIAL_SOLUTION] Requesting code generation from model")
    while attempt_count < 10:
        try:
            api_result = Network.make_request(
                generation_payload,
                model=chosen_model,
                temperature=temp
            )
            if isinstance(api_result, tuple):
                generated_code, _ = api_result
            else:
                generated_code = api_result
            validation_payload = [
                {"role": "system", "content": INFINITE_LOOP_CHECK_PROMPT},
                {
                    "role": "user",
                    "content": f"Generated Code:\n{generated_code}\n\nAnalyze this code for potential infinite loops and provide a corrected version if any issues are found. Return ONLY the final code.",
                },
            ]
            validation_result = Network.make_request(validation_payload, model=chosen_model)
            if isinstance(validation_result, tuple):
                validated_code, _ = validation_result
            else:
                validated_code = validation_result
            print("[GENERATE_INITIAL_SOLUTION] Processing and validating response")
            final_solution = strip_code_markers(validated_code)
            print("[GENERATE_INITIAL_SOLUTION] Solution generated successfully")
            print("[GENERATE_INITIAL_SOLUTION] Final solution:", final_solution)
            return final_solution
        except Exception as e:
            attempt_count += 1
            time.sleep(2)
    if attempt_count >= 10:
        return ""
    return ""

def process_create_task(input_dict: Dict[str, Any]):
    """Improved handle_create_task"""
    
    def get_skeleton_files() -> str:
        """Get code skeleton from current directory"""
        skeleton_text = ""
        for root_dir, _, file_list in os.walk("."):
            for filename in file_list:
                full_path = os.path.join(root_dir, filename)
                try:
                    with open(full_path, "r", encoding='utf-8', errors='replace') as f:
                        file_content = f.read()
                    skeleton_text += f"{filename}\n{{\n{file_content}\n}}\n\n"
                except Exception as e:
                    print(f"Error reading {full_path}: {e}")
        return skeleton_text

    problem_desc = input_dict.get("problem_statement", "")

    tool_mgr = ToolRegistry()
    skeleton_code = get_skeleton_files()
    
    solution_code = generate_initial_code(problem_desc, skeleton_code, temp=0.3)
    
    os.system("git reset --hard")
    extract_and_write_files(solution_code)
    return tool_mgr.get_final_git_patch()

def detect_project_type(repo_path: str = ".") -> str:
    """
    Detects the primary project type (Python or JavaScript) using LLM analysis of repository structure.
    
    This function uses an LLM to analyze the repository structure and determine if it's primarily 
    a Python or JavaScript project. The LLM examines the directory structure, file types, and 
    configuration files to make an intelligent determination without hardcoded patterns.
    
    Arguments:
        repo_path: Path to the repository root (default: ".")
    
    Returns:
        "python" or "javascript" based on detected project type
    """
    try:
        # Collect repository structure information for LLM analysis
        repo_structure = []
        
        # Get top-level files and directories
        try:
            top_level_items = sorted(os.listdir(repo_path))
            for item in top_level_items:
                if item.startswith('.'):
                    continue  # Skip hidden files
                item_path = os.path.join(repo_path, item)
                if os.path.isdir(item_path):
                    # Check if it's a significant directory (skip build/cache dirs)
                    if item not in ['.git', '__pycache__', '.pytest_cache', '.mypy_cache', 'node_modules', 'dist', 'build', '.venv', 'venv']:
                        repo_structure.append(f"DIR: {item}/")
                        # Sample a few files from any directory to help LLM understand structure
                        try:
                            sub_items = os.listdir(item_path)[:3]  # Limit to first 3 items per directory
                            for sub_item in sub_items:
                                if not sub_item.startswith('.'):
                                    sub_path = os.path.join(item_path, sub_item)
                                    if os.path.isfile(sub_path):
                                        ext = os.path.splitext(sub_item)[1]
                                        repo_structure.append(f"  FILE: {item}/{sub_item} ({ext})")
                        except Exception:
                            pass
                else:
                    ext = os.path.splitext(item)[1]
                    repo_structure.append(f"FILE: {item} ({ext})")
        except Exception as e:
            logger.warning(f"Error listing directory structure: {e}")
        
        # Sample some source files to understand the codebase better
        source_files_sample = []
        file_extensions_found = set()
        
        try:
            for root, dirs, files in os.walk(repo_path):
                # Skip common directories
                dirs[:] = [d for d in dirs if d not in ['.git', 'node_modules', '__pycache__', '.venv', 'venv', 'env', '.env', '.pytest_cache', 'dist', 'build']]
                
                for file in files:
                    if file.startswith('.'):
                        continue
                    
                    ext = os.path.splitext(file)[1]
                    file_extensions_found.add(ext)
                    
                    # Sample key configuration and source files
                    if ext in ['.py', '.js', '.ts', '.jsx', '.tsx'] or file in ['package.json', 'requirements.txt', 'setup.py', 'pyproject.toml', 'tsconfig.json', 'jest.config.js', 'pytest.ini']:
                        rel_path = os.path.relpath(os.path.join(root, file), repo_path)
                        if len(source_files_sample) < 20:  # Limit to 20 files
                            source_files_sample.append(rel_path)
                
                if len(source_files_sample) >= 20:
                    break
        except Exception as e:
            logger.warning(f"Error sampling source files: {e}")
        
        # Build context for LLM
        structure_text = "\n".join(repo_structure[:50])  # Limit structure to 50 items
        files_text = "\n".join(source_files_sample[:20])  # Limit files to 20
        extensions_text = ", ".join(sorted(file_extensions_found))
        
        # Create LLM prompt
        project_type_prompt = textwrap.dedent(f"""
        Analyze the following repository structure and determine if this is primarily a Python or JavaScript/TypeScript project.
        
        Repository Structure:
        {structure_text}
        
        Sample Files Found:
        {files_text}
        
        File Extensions Found: {extensions_text}
        
        Instructions:
        1. Examine the directory structure, file names, and file extensions
        2. Consider configuration files, source code organization, and project structure
        3. Determine the PRIMARY project type - even if both Python and JavaScript files exist, identify which is the main language
        4. Consider that some projects may have unused files from other languages
        
        Respond with ONLY one word: "python" or "javascript"
        Do not include any explanation, just the single word.
        """).strip()
        
        # Call LLM to analyze
        messages = [
            {"role": "system", "content": "You are a repository analyzer. Analyze the repository structure and determine the primary programming language. Respond with only 'python' or 'javascript'."},
            {"role": "user", "content": project_type_prompt}
        ]
        
        retry_count = 0
        max_retries = 3
        selected_model = QWEN_MODEL  # Use a lightweight model for this task
        
        while retry_count < max_retries:
            try:
                response, _ = Network.make_request(messages, model=selected_model, temperature=0.0, timeout=60)
                response = response.strip().lower()
                
                # Extract the project type from response
                if "javascript" in response or "js" in response:
                    result = "javascript"
                elif "python" in response or "py" in response:
                    result = "python"
                else:
                    # If unclear, try to parse the response
                    logger.warning(f"Unclear LLM response for project type: {response}")
                    retry_count += 1
                    if retry_count < max_retries:
                        continue
                    result = "python"  # Default fallback
                
                logger.info(f"LLM detected project type: {result} (response: {response})")
                return result
                
            except Exception as e:
                logger.error(f"Error calling LLM for project type detection (attempt {retry_count + 1}/{max_retries}): {e}")
                retry_count += 1
                if retry_count < max_retries:
                    # Try a different model
                    other_models = [m for m in [GLM_V46_MODEL, KIMI_MODEL, DEEPSEEK_MODEL] if m != selected_model]
                    if other_models:
                        selected_model = other_models[0]
                    time.sleep(1)
                else:
                    break
        
        # Fallback to Python if LLM fails
        logger.warning("LLM project type detection failed, defaulting to Python")
        return "python"
            
    except Exception as e:
        logger.error(f"Error detecting project type: {e}, {traceback.format_exc()}")
        # Default to Python for backward compatibility
        return "python"

def detect_test_framework(project_type: str = None) -> tuple[str, str, bool]:
    """
    Detects the test framework for the repository.
    
    Arguments:
        project_type: "python" or "javascript" - if None, will be auto-detected
    
    Returns:
        Tuple of (test_runner, test_runner_mode, has_dependency_error)
    """
    global run_id
    
    # Auto-detect project type if not provided
    if project_type is None:
        project_type = detect_project_type()
        logger.info(f"Auto-detected project type: {project_type}")
    
    tool_manager = TaskToolkit(
        available_tools=[
            "get_file_content",
            "list_directory_structure",
            "finish_test_runner_and_mode"
        ],
    )

    # Build project-specific guidance
    project_guidance = ""
    default_runner = "pytest"
    default_mode = "FILE"
    
    if project_type == "javascript":
        project_guidance = """
        
        **This is a JavaScript/TypeScript project.**
        Common JavaScript test runners include:
        - `jest` or `npx jest` - Most common, uses FILE mode
        - `mocha` or `npx mocha` - Uses FILE mode
        - `vitest` or `npx vitest` - Uses FILE mode
        - `node` - Direct execution, uses FILE mode
        - `npm test` or `yarn test` - Check package.json scripts first
        
        For JavaScript projects:
        1. Check package.json for "test" or "test:unit" scripts
        2. Look for test files ending in .test.js, .spec.js, .test.ts, .spec.ts
        3. Check for jest.config.js, mocha.opts, vitest.config.ts configuration files
        4. Test runner mode is almost always FILE for JavaScript projects
        """
        default_runner = "jest"
    else:
        project_guidance = """
        
        **This is a Python project.**
        Common Python test runners include:
        - `pytest` - Most common, uses FILE mode
        - `unittest` or `python -m unittest` - Uses MODULE mode
        - `python` - Direct execution, uses FILE mode
        
        For Python projects:
        1. Check for pytest.ini, setup.cfg, or pyproject.toml configuration
        2. Look for test files starting with test_ or ending with _test.py
        3. Check requirements.txt or setup.py for test dependencies
        """
    
    FIND_TEST_RUNNER_SYSTEM_PROMPT = textwrap.dedent(
        """
        You are a helpful assistant tasked with figuring out how to run the test for the given repository. You have to figure out test runner command and test runner mode.
        
        Test runner mode can be one of the following. No other texts are allowed.
        - MODULE: When the test runner requires a module path to run the test.
        - FILE: When the test runner requires a file path to run the test.
        {project_guidance}
        
        Follow the below steps to figure out how to run the test:
        - Check the repository files to find out instruction documentations that tells you how to run the test.
        - If you find any instruction documentation contains how to run the test, extract the test run command first. (e.g. example.py example_test_file or jest test_file.js)
        - After extracting the test run command, determine the test runner mode by checking the test runner file or configuration.
        - Finish the task with `finish_test_runner_and_mode` tool.

        You have access to the following tools:-
        {tools_docs}

        {format_prompt}
        """
    ).format(
        project_guidance=project_guidance,
        tools_docs=tool_manager.get_tool_docs(),
        format_prompt=FORMAT_PROMPT
    )
    
    try:
        cot=COT(recent_window=10, batch_len=10)
        instance_prompt = "Find the test runner and test runner mode for the given repository"
        result = run_agent_loop(
            cot,
            tool_manager,
            FIND_TEST_RUNNER_SYSTEM_PROMPT,
            instance_prompt,
            20,
            300,
            [GLM_V46_MODEL, KIMI_MODEL],
            finish_tool_name="finish_test_runner_and_mode",
            log_prefix="FIND_TEST_RUNNER_AND_MODE",
            reject_observation_token_threshold=50000,
            save_observation_to_file_token_threshold=50000
        )
        if result is None or result == "":
            return default_runner, default_mode, True
        else:
            return result[0], result[1], result[2]
    except Exception as e:
        logger.error(f"Error finding test runner and mode: {e}")
        return default_runner, default_mode, False

def run_agent_loop(cot: COT, tool_manager: ToolRegistry, system_prompt: str, instance_prompt: str, n_max_steps: int, timeout: int, models: List[str], log_prefix: str = 'AGENT', finish_tool_name="finish", reject_observation_token_threshold: int = 50000, save_observation_to_file_token_threshold: int = 4000) -> str:
    global run_id, workflow_start_time
    workflow_start_time = time.time()
    logger.info(f"{log_prefix} Starting agent execution... ")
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
    last_test_status = {}
    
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
    baseline_test_status = None  # Track if we're making progress on tests
    
    current_model_index = 0
    selected_model = models[current_model_index]
    
    for step in range(n_max_steps):
        elapsed_time = time.time() - start_time
        if time.time() - workflow_start_time > timeout:
            cot.add_action(COT.Action(next_thought="global timeout reached",next_tool_name="",next_tool_args={},observation="",is_error=True,inference_error_counter={},request_data=[]))
            break
        logger.info("="*40 + f"[{log_prefix}] Step {step}" + "="*40)
        cost_usage = Network.get_cost_usage()
        logger.info(f"[{log_prefix}] Elapsed time: {elapsed_time}, Usage: {cost_usage.get('used_cost_usd', 0)}/ {cost_usage.get('max_cost_usd', 0)} USD")

        if cost_usage.get('used_cost_usd', 0) > cost_usage.get('max_cost_usd', 0):
            logger.warning(f"[{log_prefix}] Usage exceeded limit: {cost_usage.get('used_cost_usd', 0)}/ {cost_usage.get('max_cost_usd', 0)} USD")
            break

        if time.time() - start_time > timeout:
            cot.add_action(COT.Action(next_thought="global timeout reached",next_tool_name="",next_tool_args={},observation="",is_error=True,inference_error_counter={},request_data=[]))
            break
    
        messages: List[Dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instance_prompt},
            ]
        messages.extend(cot.to_str())

        if step > 0 and (step - last_metacog_step) >= metacog_checkpoint_interval:
            metacog_prompt = _build_reflection_prompt(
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
        
        temperature = 0.0        
        
        if cot.is_thought_repeated():
            logger.info(f"[ADAPTIVE_STRATEGY] Thought repeated {cot.dup_counter} times")
            last_thought = cot.entries[-1]
            messages.append({"role": "user", "content": DO_NOT_REPEAT_TOOL_CALLS.format(previous_response=f"next_tool_name:{last_thought.next_tool_name}\n next_tool_args:{last_thought.next_tool_args}")})
            
            if cot.dup_counter == 1:
                temperature = 0.2
            elif cot.dup_counter == 2:
                temperature = 0.4
            elif cot.dup_counter == 3:
                temperature = 0.6
            else:
                temperature = min(0.7 + (cot.dup_counter - 3) * 0.05, 0.9)
            
            if cot.dup_counter >= 2:
                model_idx = (cot.dup_counter - 2) % len(models)
                selected_model = models[model_idx]
            
            logger.info(f"[ADAPTIVE_STRATEGY] Using temperature={temperature:.2f} and model={selected_model}")
        
        elif step > 200 and step % 50 == 0:
            temperature = 0.3
            logger.info(f"[ADAPTIVE_STRATEGY] Many steps completed ({step}), increasing temperature to {temperature}")
        
        inference_start_time = time.time()
        try:
            models_to_try = [selected_model] + [m for m in models if m != selected_model]
            next_thought, next_tool_name, next_tool_args, raw_text, total_attempts, error_counter, messages, used_model = Network.inference(
                messages, 
                model=models_to_try, 
                run_id=run_id, 
                temperature=temperature
            )
            inference_duration = time.time() - inference_start_time
            selected_model = used_model
        except Exception as e:
            logger.error(f"[{log_prefix}] Inference error: {e}")
            inference_duration = 0

        tool_names_list = next_tool_name if isinstance(next_tool_name, list) else [next_tool_name]
        tool_args_list = next_tool_args if isinstance(next_tool_args, list) else [next_tool_args]
        
        logger.info(f"[{log_prefix}] Used model: {selected_model}, Inference time: {inference_duration:.2f}s")
        logger.info(f"[{log_prefix}] Next thought: {next_thought}\n\n")
        logger.info(f"[{log_prefix}] About to execute {len(tool_names_list)} tool call(s): {tool_names_list}\n")
        logger.info(f"[{log_prefix}] Tool arguments: {json.dumps(tool_args_list, indent=4)}\n\n")
        
        tool_manager._current_step = step
        tool_manager._cot_snapshot_cache = [
            {
                'thought': t.next_thought,
                'tool': t.next_tool_name,
                'args': str(t.next_tool_args)[:200],
                'success': not t.is_error
            }
            for t in cot.entries[-10:]
        ]
        
        all_observations = []
        all_successful = True
        test_execution_detected = False
        
        for idx, (tool_name, tool_args) in enumerate(zip(tool_names_list, tool_args_list)):
            try:
                if '"' in tool_name or "'" in tool_name:
                    tool_name = tool_name.replace('"','').replace("'","")
                
                if tool_name == "run_repo_tests":
                    test_execution_detected = True
                
                observation = tool_manager.get_tool(tool_name)(**tool_args) if tool_args else tool_manager.get_tool(tool_name)()

                if tool_name == "apply_code_edit" and tool_args and "file_path" in tool_args:
                    file_path = tool_args["file_path"]
                    if "ok, code edit applied successfully" in str(observation).lower():
                        modified_files.add(file_path)
                        logger.info(f"[PROGRESS] File modified: {file_path}. Total files modified: {len(modified_files)}")
                    elif "syntax error" in str(observation).lower():
                        files_with_syntax_errors.add(file_path)
                        logger.warning(f"[PROGRESS] Syntax error in: {file_path}")
                
                # Track test execution results
                if tool_name == "run_repo_tests" and tool_args and "file_paths" in tool_args:
                    for test_file in tool_args["file_paths"]:
                        if "passed" in str(observation).lower() and "failed" not in str(observation).lower():
                            last_test_status[test_file] = "PASSED"
                        else:
                            last_test_status[test_file] = "FAILED"

                estimated_tokens = TextHelper.count_tokens(str(observation))
                if estimated_tokens > reject_observation_token_threshold:
                    observation = f"Error: Tool output from '{tool_name}' exceeded token limit ({estimated_tokens} tokens > 50000 tokens limit). The response is too large to process. Please use more specific queries, target smaller file ranges, or break the request into smaller operations."
                    logger.warning(f"Tool output exceeded token limit: {estimated_tokens} tokens for tool '{tool_name}'")
                elif estimated_tokens > save_observation_to_file_token_threshold:
                    # Save the large observation to a file
                    observation_path = tool_manager._save_large_observation(str(observation), tool_name)
                    observation = f"Tool output from `{tool_name}` exceeded token limit ({estimated_tokens} tokens > 4000 tokens limit). The full output has been saved to: {observation_path}. You can read this file using the get_file_content tool if needed."

                all_observations.append(observation)
                
            except ToolRegistry.Error as e:
                error_msg = f"Tool {idx+1} ({tool_name}) error: {e.message}"
                logger.error(error_msg)
                all_observations.append(error_msg)
                all_successful = False
                
            except Exception as e:
                import traceback
                error_traceback = traceback.format_exc()
                error_msg = f"Tool {idx+1} ({tool_name}) exception: {str(e)}\n{error_traceback}"
                logger.error(error_msg)
                all_observations.append(error_msg)
                all_successful = False
        
        # Combine observations
        if len(all_observations) == 1:
            combined_observation = all_observations[0]
        else:
            combined_observation = "\n\n--- Tool Call Results ---\n" + "\n\n".join([
                f"Tool {i+1} ({tool_names_list[i]}):\n{obs}" 
                for i, obs in enumerate(all_observations)
            ])
        
        logger.info(f"[{log_prefix}] Combined observation:\n\n {combined_observation}")
        
        # Store in COT (errors already handled in the loop above)
        cot.add_action(COT.Action(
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
        
        if test_execution_detected and all_successful:
            if any(keyword in str(combined_observation).upper() for keyword in ['PASSED', 'OK', 'SUCCESS']):
                if not any(keyword in str(combined_observation).upper() for keyword in ['FAILED', 'ERROR', 'TRACEBACK']):
                    checkpoint_name = f"tests_passed_step_{step}"
                    print(f"[CHECKPOINT] Tests passed! Creating automatic checkpoint: {checkpoint_name}")
                    tool_manager.checkpoint_manager.create_checkpoint(
                        name=checkpoint_name,
                        cot_snapshot=tool_manager._cot_snapshot_cache,
                        metadata={
                            'step': step,
                            'reason': 'Automatic checkpoint - tests passed',
                            'auto': True,
                            'test_success': True
                        },
                        new_files_created=tool_manager.new_files_created,
                        generated_test_files=tool_manager.generated_test_files,
                        tool_invocations=tool_manager.tool_invocations
                    )
                    last_successful_checkpoint = checkpoint_name
                    consecutive_test_failures = 0
                    baseline_test_status = "PASSED"  # Update baseline for metacognitive tracking
                else:
                    consecutive_test_failures += 1
                    print(f"[CHECKPOINT] Test failures detected. Consecutive failures: {consecutive_test_failures}")
                    baseline_test_status = "FAILED"  # Update baseline for metacognitive tracking
            else:
                consecutive_test_failures += 1
                baseline_test_status = "FAILED"  # Update baseline for metacognitive tracking
        
        # Create checkpoint when multiple files have been modified successfully
        if len(modified_files) > 0 and len(modified_files) % 3 == 0 and all_successful:
            # Check if we haven't created a multi-file checkpoint at this count yet
            multi_file_checkpoint_name = f"multi_file_{len(modified_files)}_files_step_{step}"
            if multi_file_checkpoint_name not in tool_manager.checkpoint_manager.checkpoints:
                logger.info(f"[CHECKPOINT] Multi-file milestone: {len(modified_files)} files modified. Creating checkpoint.")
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
            print(f"[CHECKPOINT] {consecutive_test_failures} consecutive test failures detected. Suggesting rollback to: {last_successful_checkpoint}")
            # Add a system message suggesting rollback (don't force it, let agent decide)
            rollback_suggestion = f"\n\nSYSTEM SUGGESTION: You've had {consecutive_test_failures} consecutive test failures. Consider using rollback_to_checkpoint_tool('{last_successful_checkpoint}') to return to the last known working state and try a different approach."
            combined_observation += rollback_suggestion
            consecutive_test_failures = 0  # Reset counter after suggestion
        
        # 3. Create periodic checkpoints at major milestones
        if step > 0 and step % 50 == 0 and all_successful:
            checkpoint_name = f"milestone_step_{step}"
            print(f"[CHECKPOINT] Milestone reached at step {step}. Creating checkpoint: {checkpoint_name}")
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
        
        # 4. Handle manual rollback requests
        if hasattr(tool_manager, '_rollback_occurred') and tool_manager._rollback_occurred:
            logger.info(f"[CHECKPOINT] Rollback detected: {tool_manager._rollback_message}")
            # Reset rollback flag
            tool_manager._rollback_occurred = False
            # Reset consecutive failures since we're starting fresh
            consecutive_test_failures = 0
        
        # Check if finish was called in any of the tool calls
        if finish_tool_name in tool_names_list:
            logger.info(f"[{log_prefix}] Finish tool called: {finish_tool_name}")
            if finish_tool_name == "finish_test_runner_and_mode":
                for name, obs in zip(tool_names_list, all_observations):
                    if name == finish_tool_name:
                        return obs
            elif finish_tool_name == "finish":
                return tool_manager.get_final_git_patch()

    logger.info(f"[{log_prefix}] Maximum steps reached. Returning final git patch.")

    return tool_manager.get_final_git_patch()
 
def process_fix_task(input_dict: Dict[str, Any]):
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
    configure_environment()
    cwd = os.getcwd()
    logger.info(f"Current working directory: {cwd} and environ:{os.environ}")
    try:
        logger.info(f"current files:{os.listdir()}")
        logger.info(f"About to execute workflow...")

        # Detect project type first
        project_type = detect_project_type()
        logger.info(f"Detected project type: {project_type}")
        
        # Detect test framework based on project type
        test_runner, test_runner_mode, _ = detect_test_framework(project_type=project_type)
        logger.info(f"Test runner: {test_runner}, Test runner mode: {test_runner_mode}")

        patch_text= run_fix_workflow(
            problem_text,
            timeout=timeout,
            run_id_1=run_id,
            test_runner=test_runner,
            test_runner_mode=test_runner_mode
        )
        logger.info(f"workflow execution completed, patch length: {len(patch_text)}")
        os.system("git reset --hard")
    except Exception as e:
        error_info = f"Error: {e}, {traceback.format_exc()}"
        logger.error(f"[CRITICAL] Exception in task processing: {error_info}")
        logs.append(error_info)
    finally:
        os.chdir(cwd)
    print(f"[CRITICAL] task processor returning patch length: {len(patch_text)}")
    print(f"[CRITICAL] patch: {patch_text}")
    return patch_text

def classify_task_type(problem_statement):
    def get_problem_type(problem_statement: str) -> str:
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
        selected_model = QWEN_MODEL
        while retry < 10:
            try:
                messages = [
                    {"role": "system", "content": PROBLEM_TYPE_CHECK_PROMPT},
                    {"role": "user", "content": f"{problem_statement}"}
                ]
                
                response, _ = Network.make_request(messages, model=selected_model)              

                if response not in [PROBLEM_TYPE_CREATE, PROBLEM_TYPE_FIX]:
                    retry += 1
                else:
                    return response
            except Exception as e:
                logger.error(f"Error in get_problem_type: {e}")
                retry += 1
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]        
                time.sleep(2)     

        return PROBLEM_TYPE_FIX


    return get_problem_type(problem_statement)

def configure_environment():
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
        logger.error(f"ERROR: Could not initialize git repository: {e}")
    finally:
        os.chdir(original_cwd)

def agent_main(input_dict: Dict[str, Any], repo_dir: str = "repo"):
    """Legacy interface wrapper for backwards compatibility."""
    global DEFAULT_PROXY_URL, DEFAULT_TIMEOUT, run_id

    run_id = os.getenv("EVALUATION_RUN_ID", "")
    repo_dir = os.path.abspath(repo_dir)
    sys.path.insert(0, repo_dir)
    if os.path.exists(repo_dir):
        os.chdir(repo_dir)
    configure_environment()
    try:
        problem_type = classify_task_type(input_dict.get("problem_statement"))
        if problem_type == PROBLEM_TYPE_FIX:
            result = process_fix_task(input_dict)
        else:
            result = process_create_task(input_dict)
    except Exception as e:
        logger.error(f"Exception in agent_main: {e}")
        result = process_fix_task(input_dict)
    os.system("git reset --hard")
    print(result)
    return result
    

    # This is not completed, we can reference later if needed