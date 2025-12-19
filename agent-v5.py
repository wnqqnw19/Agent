from __future__ import annotations
import json
import os
import requests
import subprocess
import sys
import textwrap

import time
import traceback
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from json import JSONDecodeError
import re
import inspect
import random
from enum import Enum
import logging
from uuid import uuid4
import threading

run_id = None
agent_start_time = None
_current_tool_manager = None

DEFAULT_PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
PROBLEM_TYPE_CREATE = "CREATE"
PROBLEM_TYPE_FIX = "FIX"

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
for h in list(logger.handlers):
    logger.removeHandler(h)

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setLevel(logging.DEBUG)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

MAX_FIX_TASK_STEPS = 200
LATEST_OBSERVATIONS_TO_KEEP = 15
SUMMARIZE_BATCH_SIZE = 5
MAX_SUMMARY_RANGES = 6

GLM_MODEL_NAME = "zai-org/GLM-4.6-FP8"
GLM_OLD_MODEL_NAME = "zai-org/GLM-4.5-FP8"
KIMI_MODEL_NAME = "moonshotai/Kimi-K2-Instruct"
QWEN_MODEL_NAME = "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"
AGENT_MODELS = [
    model
    for model in [GLM_MODEL_NAME, GLM_OLD_MODEL_NAME, KIMI_MODEL_NAME, QWEN_MODEL_NAME]
    for _ in range(2)
]

FIX_TASK_INSTANCE_PROMPT_TEMPLATE = textwrap.dedent("""
Now let's start.
```
{problem_statement}
```
""")

DO_NOT_REPEAT_TOOL_CALLS=textwrap.dedent("""
You are making same mistakes.
Your previous response: 
{previous_response}

**Critical**:
1. Notice what you are going to do.
2. Find the reason the same mistake is repeated.
3. Don't make the same mistakes any more and make a real progress.
""")

STOP_INSTRUCTION = textwrap.dedent("""
# 🎯 RESPONSE REQUIREMENTS
- DO NOT generate `observation:` - it will be provided by the system
- You can make MULTIPLE tool calls in one response using tool_call_1, tool_call_2, tool_call_3, etc.
- For efficiency: Batch related operations together (e.g., edit + test in ONE response)
- Format: next_thought: ... followed by one or more tool_call_N blocks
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
- **RECOMMENDED**: After localizing the issue, use `create_fix_plan` to generate a structured to-do list.
- Use `get_todo_list` to view your plan, `get_next_todo` to get the next task, and `update_todo_status` to track progress.

## 4. Making Code Changes
- Before editing, always read the relevant file contents or section to ensure complete context.
- If a patch is not applied correctly, attempt to reapply it.
- Make small, testable, incremental changes that logically follow from your investigation and plan.

## 5. Debugging
- Make code changes only if you have high confidence they can solve the problem
- When debugging, try to determine the root cause rather than addressing symptoms
- Debug for as long as needed to identify the root cause and identify a fix
- Use print statements, logs, or temporary code to inspect program state, including descriptive statements or error messages to understand what's happening
- Revisit your assumptions if unexpected behavior occurs.

## 6. Testing
- Run tests frequently using the available testing tools (for example, by calling the `run_code` tools).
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

# Planning Tools (RECOMMENDED for Complex Fixes)
For complex issues, use these tools to create and manage a structured plan:
1. **create_fix_plan(localized_code_summary, affected_files)**: After localizing the issue, create a detailed to-do list with priorities and dependencies.
2. **get_todo_list(status_filter)**: View your current plan (optionally filter by status: pending/in_progress/completed/cancelled).
3. **get_next_todo()**: Get the next available task based on priorities and completed dependencies.
4. **update_todo_status(todo_id, status, notes)**: Update task status as you work through the plan.

These tools help you:
- Break down complex fixes into manageable steps
- Track progress systematically
- Ensure dependencies are completed in order
- Maintain focus on the current task

# Cognitive Tools (IMPORTANT for Better Problem Solving)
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

# Tool Usage Guidelines
- Use appropriate tools to gather context before making changes.
- **Choose the right tool for the job**:
  - Use `get_file_content` for reading arbitrary file sections, entire files, or specific code areas.
- If required parameters are missing, infer them from the problem statement and code.
- Use exact values provided by the user (especially in quotes).
- Don't make up values for or ask about optional parameters.
- Use `search_in_all_files_content` to find all occurrences of an issue before fixing.

# Critical Requirements
- Fix must be backward compatible unless stated otherwise.
- Ensure changes are exhaustive and don't break other functionality.
- Don't edit test files directly - use the dedicated test generation tool when needed.
- Don't create new files unless absolutely necessary.
- Check both expected output in the problem statement AND in relevant test cases.

Here is the problem statement:
{problem_statement}

# Response Format Requirements
{format_prompt}
""")

CREATE_TASK_SYSTEM_PROMPT = textwrap.dedent(
    """
# Hey there! You're a Coding Assistant 🚀. You will be provided with a problem statement and need to create/fix code to implement the requirements.

**CRITICAL CONTEXT:**
This workflow involves an initial solution and test cases that were generated automatically. Both the source code files AND the test files may contain errors or incorrect implementations. The problem statement is the authoritative source of truth.

## Follow these steps to solve the problem:
1. **Understand the problem deeply** - Carefully read the problem statement and identify potential misunderstanding points, ambiguous requirements, and edge cases that might be overlooked.
2. **Review the initial solution** - Examine the automatically generated source code and test files. Both may contain errors.
3. **Identify edge cases and misunderstanding points** - Before coding, think about:
   - Boundary conditions (empty inputs, null values, maximum/minimum sizes)
   - Invalid inputs and error handling
   - Ambiguous requirements that could be misinterpreted
   - Common pitfalls and corner cases
   - Edge cases that might break the solution
   - Complex scenarios that might not be handled
4. Exception cases that might not be handled
   - If there is no exception implemented in the initial solution, identity the opportunities to implement exceptions. But this should not break the existing non-exception functionality.
   - If there is already exception implemented in the initial solution, identify similar or more opportunities to improve the exception handling. But this should not break the existing non-exception functionality.
5. **Fix source code** - Edit the source code to correctly implement the requirements, handling all identified edge cases.
6. **Fix test files if needed** - If test cases conflict with the problem statement, fix them using `modify_test_case` tool. If source code doesn't match requirements, fix the source code.
7. **Test thoroughly** - Run tests after each change. Test edge cases explicitly - empty inputs, boundary values, invalid inputs, and corner cases. Test exception cases explicitly.
8. **Iterate until perfect** - Continue refining until all tests pass and edge cases are handled. Failing to test edge cases rigorously is the NUMBER ONE failure mode.
9. **Final validation** - Ensure the solution handles all edge cases, matches the problem statement exactly, and all tests pass. Be aware there are hidden tests that must also pass.

## Edge Cases and Misunderstanding Points (CRITICAL):
- **Always identify and handle edge cases first** before implementing the main logic:
  * Empty/null inputs
  * Boundary values
  * Invalid inputs
  * Special conditions
  * Overflow/underflow conditions for numeric operations
- **Watch for common misunderstandings**:
  * Ambiguous requirements - clarify assumptions explicitly
  * Off-by-one errors in loops and indexing
  * Case sensitivity in string comparisons
  * Type coercion and implicit conversions
  * Default parameter behavior vs explicit values
- **Test edge cases explicitly** - Don't assume they're covered. Write test cases for each edge case you identify.

## Critical Requirements:
- Code must always be backward compatible unless explicitly mentioned otherwise in the problem statement.
- Thoroughly check the entire codebase to ensure changes are exhaustive and don't break other functionality.
- If a test case fails several times consecutively, review it against the problem statement. If it's incorrect, fix the test file directly using `modify_test_case`.
- Do not create new files unless absolutely necessary.
- Always check both expected output mentioned in the problem statement AND the output in the most relevant test case.
- If you find errors while running the run_code tool due to missing dependencies, do not try to solve it as you don't have any internet access.

## Step Efficiency:
You have a limited step budget (target: 5 steps, maximum: 15 steps). Prioritize simpler, faster solutions and make forward progress with each step. Test frequently to catch issues early. Don't over-investigate - once you understand the issue, implement the fix.

You have access to the following tools:-
{tools_docs}

Here is the problem statement:
{problem_statement}

# Response Format Requirements
{format_prompt}
"""
)
 
FORMAT_PROMPT_FIX = textwrap.dedent("""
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
    tool_args: {"content": "test_content", "file_path": "file.js", "run_command": ["node", "file.js"]}
✅ **Good - Batch Multiple Searches**:
next_thought: I need to find all references to the function
tool_call_1:
    tool_name: search_in_all_files_content
    tool_args: {"grep_search_command": "grep -r 'function problematic_func' ."}
tool_call_2:
    tool_name: search_in_all_files_content
    tool_args: {"grep_search_command": "grep -r 'problematic_func(' ."}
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

FORMAT_PROMPT_CREATE = textwrap.dedent("""
**Default: Use single tool call format. Use multiple tool calls ONLY when searching multiple files at once for time efficiency.**

## Response Formats

### Format 1: Single Tool Call (DEFAULT - Use this for most operations)
next_thought: [Your detailed reasoning]
next_tool_name: [exact tool name]
next_tool_args: {valid JSON}

### Format 2: Multiple Tool Calls (ONLY for multi-file searches)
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

## When to Use Multiple Tool Calls

**ONLY use multiple tool calls when:**
- Searching multiple files at once (e.g., codebase_search on multiple files/directories simultaneously)

**Examples:**

✅ **Good - Multiple file searches (time efficient)**:
next_thought: I need to find all references to the function
tool_call_1:
    tool_name: search_in_all_files_content
    tool_args: {"grep_search_command": "grep -r 'function function_name' ."}
tool_call_2:
    tool_name: search_in_all_files_content
    tool_args: {"grep_search_command": "grep -r 'function_name(' ."}
tool_call_3:
    tool_name: get_file_content
    tool_args: {"file_path": "file_name.js"}

✅ **Good - Single tool call (default)**:
next_thought: I'll read this file to understand the code
next_tool_name: get_file_content
next_tool_args: {"file_path": "aaa.py"}

✅ **Good - Single tool to edit file**:
next_thought: I'll edit the file
next_tool_name: apply_code_edit
next_tool_args: {"file_path": "aaa.py", "search": "old_code", "replace": "new_code"}

✅ **Good - Single tool call to verify**:
next_thought: I'll run a command to verify the changes
next_tool_name: run_bash
next_tool_args: {"bash_command": ["ls", "-l"]}

## Critical Rules
- Default to single tool call format (next_tool_name, next_tool_args)
- Use multiple tool calls ONLY for parallel multi-file searches
- All JSON must be properly formatted with quotes
- Tool names must match exactly (case-sensitive)
""")

REVIEW_PROMPT = textwrap.dedent("""
# 🔍 SOLUTION REVIEW PHASE

Before finalizing, you MUST conduct a comprehensive step-by-step review of your solution process:

1. **Root Causes Analysis**
    - Verify that you have identified and addressed the actual root cause(s) of the problem
    - Ensure you're not just treating symptoms but fixing the underlying issue
    - Check if there are any deeper architectural or design issues that need attention
    - Confirm that your fix addresses the root cause completely, not partially

2. **Edge Cases Verification**
    - Review all conditional branches and boundary conditions in your solution
    - Test edge cases: empty inputs, null values, maximum/minimum sizes, boundary values
    - Check for off-by-one errors, index out of bounds, division by zero, etc.
    - Verify handling of special characters, whitespace, and unusual input formats
    - Ensure your solution handles both typical and extreme input scenarios

3. **Exception Cases Verification**
    - Review all exception cases and ensure they are handled correctly
    - Test exception cases: empty inputs, null values, maximum/minimum sizes, boundary values
    - Check for off-by-one errors, index out of bounds, division by zero, etc.
    - Verify handling of special characters, whitespace, and unusual input formats
    - Ensure your solution handles both typical and extreme input scenarios

4. **Untested Hypotheses**
    - Identify any assumptions you made during the solution process
    - Test each hypothesis explicitly - don't assume it's correct
    - Verify that your understanding of the problem matches the actual requirements
    - Check if there are alternative interpretations of the problem statement
    - Validate that your solution approach is sound, not just that it passes visible tests

5. **Solution Process Review**
    - Trace through your entire solution step by step
    - Verify each modification you made is necessary and correct
    - Check for any unintended side effects of your changes
    - Ensure all code paths are reachable and tested
    - Review error handling and exception cases

6. **Completeness Check**
    - Verify that all requirements from the problem statement are met
    - Check if there are any hidden requirements or implicit expectations
    - Ensure backward compatibility if required
    - Confirm that your solution doesn't break existing functionality
    - Validate that all test cases (both visible and hidden) would pass

7. **Code Quality Review**
    - Check for code smells, potential bugs, or logical errors
    - Verify proper error handling and edge case coverage
    - Ensure code is maintainable and follows best practices
    - Review for any performance issues or inefficiencies

**Action Required**: Go through each of these review points systematically. If you find any issues, fix them before calling finish again. Only call finish when you are confident the solution is complete, correct, and robust.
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

from tree_sitter import Parser
from tree_sitter_language_pack import get_language
_codeparse_util_language_cache = {}
 
class CodeParseUtil:
    def __init__(self):
        self._parsers = {}
        
    def _classify_node_type(self, node) -> tuple[str, int | None]:
        node_type_str = node.type.lower()
        if "function" in node_type_str or "method" in node_type_str:
            for i, child in enumerate(node.children):
                if self._is_identifier_node(child):
                    return ("function", i)
            return ("function", None)
        elif "class" in node_type_str:
            for i, child in enumerate(node.children):
                if self._is_identifier_node(child):
                    return ("class", i)
            return ("class", None)
        return ("other", None)

    def _get_parser(self, language: str):
        if Parser is None or get_language is None:
            return None
        if language not in self._parsers:
            try:
                lang_obj = get_language(language)
                if lang_obj is None:
                    return None 
                parser = Parser(lang_obj)
                self._parsers[language] = parser
            except Exception as e:
                logger.warning(f"Error creating parser for {language}: {e}")
                return None
        return self._parsers[language]
         
    def _is_identifier_node(self, node) -> bool:
        return "identifier" in node.type.lower()

    def check_language(self, source: str, file_path: str | None = None) -> str | None:
        global _codeparse_util_language_cache
        if file_path and not os.path.exists(file_path) or not source or not source.strip():
            return None
        if file_path:
            file_path = os.path.abspath(file_path) if file_path else None
            if file_path and file_path in _codeparse_util_language_cache:
                return _codeparse_util_language_cache[file_path] 
        stripped_source = source.strip()
        sample = stripped_source if len(stripped_source) <= 1000 else f"{stripped_source[:500]}\n\n... [middle content omitted] ...\n\n{stripped_source[-500:]}"
        prompt = f"""Detect the programming language of the following code sample.
        Analyze the code and determine which programming language it is written in.
        Return ONLY the language name in lowercase.
        If you cannot determine the language, return "unknown".

        Code sample:
        ```
        {sample}
        ```

        Return ONLY the language name in lowercase, no other text or explanation."""
        
        retry = 0 
        messages = [{"role": "user", "content": prompt}] 
        models_to_try = [KIMI_MODEL_NAME, GLM_MODEL_NAME]
        while retry < 3:
            try:
                result, _ = EnhancedNetwork.make_request(messages=messages, model=models_to_try[retry % len(models_to_try)], temperature=0.0)
                cleaned = result.strip().lower()
                cleaned = cleaned.removeprefix("```").removesuffix("```").strip() 
                cleaned = cleaned.strip('"').strip("'").strip() 

                if cleaned and ' ' not in cleaned and cleaned.isalpha():
                    detected_language = cleaned if cleaned != 'unknown' else None
                else:
                    retry += 1
                    if retry < 3:
                        messages.append({"role": "assistant", "content": result})
                        messages.append({"role": "user", "content": "Please return ONLY the language name as a single word in lowercase. No other text."})
                        time.sleep(1)
                    continue
                
                if file_path:
                    _codeparse_util_language_cache[file_path] = detected_language
                return detected_language
                        
            except Exception as e:
                logger.warning(f"Error detecting language with LLM (attempt {retry + 1}/3): {e}")
                retry += 1
                if retry < 3:
                    time.sleep(1)
                continue
        return None
 
    def _find_specific_function(self, node, source_lines: list[str], target_qualified: str, target_simple: str, class_name: str = "", parent_node = None) -> dict | None:
        if not node.children:
            return None
        node_type, name_child_index = self._classify_node_type(node)
        if node_type == "class":
            name = None
            if name_child_index is not None and name_child_index < len(node.children):
                name_child = node.children[name_child_index]
                name_start, name_end = name_child.start_point, name_child.end_point
                if name_start[0] < len(source_lines):
                    line = source_lines[name_start[0]]
                    name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
            if not name and parent_node:
                for child in parent_node.children:
                    if self._is_identifier_node(child) and child != node:
                        name_start, name_end = child.start_point, child.end_point
                        if name_start[0] < len(source_lines):
                            line = source_lines[name_start[0]]
                            name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
                            if name: break
            if name:
                new_class_name = f"{class_name}.{name}" if class_name else name
                for child in node.children:
                    result = self._find_specific_function(child, source_lines, target_qualified, target_simple, new_class_name, node)
                    if result is not None:
                        return result

        elif node_type == "function":
            name = internal_name = None
            if name_child_index is not None and name_child_index < len(node.children):
                name_child = node.children[name_child_index]
                name_start, name_end = name_child.start_point, name_child.end_point
                if name_start[0] < len(source_lines):
                    line = source_lines[name_start[0]]
                    internal_name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
            if parent_node:
                for child in parent_node.children:
                    if self._is_identifier_node(child) and child != node:
                        name_start, name_end = child.start_point, child.end_point
                        if name_start[0] < len(source_lines):
                            line = source_lines[name_start[0]]
                            name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
                            if name: break
            if not name:
                name = internal_name
            if name:
                qualified_name = f"{class_name}.{name}" if class_name else name
                is_qualified_target = '.' in target_qualified
                is_match = qualified_name == target_qualified or (not is_qualified_target and name == target_simple)
                if is_match:
                    at_start = node.start_point[0]
                    for i in range(at_start - 1, -1, -1):
                        if source_lines[i].strip().startswith('@'):
                            at_start = i
                        elif source_lines[i].strip():
                            break
                    return {'start_line': at_start + 1, 'end_line': node.end_point[0] + 1}
            for child in node.children:
                result = self._find_specific_function(child, source_lines, target_qualified, target_simple, class_name, node)
                if result is not None:
                    return result
        for child in node.children:
            result = self._find_specific_function(child, source_lines, target_qualified, target_simple, class_name, node)
            if result is not None:
                return result
        return None

    def get_function_body(self, file_path: str, function_name: str, add_line_numbers: bool = False) -> str:
        if not function_name or not os.path.exists(file_path):
            return ""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
        except Exception as e:
            logger.warning(f"Error reading file {file_path}: {e}")
            return ""

        if not source or Parser is None:
            return ""
        try:
            source_bytes, source_lines = bytes(source, 'utf8'), source.splitlines()
            language = self.check_language(source, file_path=file_path)
            if not language:
                return ""
            parser = self._get_parser(language)
            if parser is None:
                return ""
            tree = parser.parse(source_bytes)
            target_qualified, target_simple = function_name, function_name.split('.')[-1]
            func_info = self._find_specific_function(tree.root_node, source_lines, target_qualified, target_simple)
            if func_info is None:
                return ""
            start_idx, end_idx = func_info['start_line'] - 1, func_info['end_line'] - 1 
            if 0 <= start_idx < len(source_lines) and 0 <= end_idx < len(source_lines): 
                body_lines = source_lines[start_idx:end_idx + 1]
                return '\n'.join(f"{start_idx + i + 1}| {line}" for i, line in enumerate(body_lines)) if add_line_numbers else '\n'.join(body_lines)
        except Exception as e:
            logger.warning(f"Error finding function {function_name} in {file_path}: {e}")
        return ""

    def _get_definition_line(self, node, source_lines: list[str], include_at_lines: bool = False) -> tuple[str, bool]:
        at_start = node.start_point[0]
        starts_with_at = False
        if include_at_lines:
            for i in range(at_start - 1, -1, -1):
                if source_lines[i].strip().startswith('@'): 
                    at_start, starts_with_at = i, True 
                elif source_lines[i].strip():
                    break
        if at_start < len(source_lines):
            line = source_lines[at_start].strip()
            if line.startswith('@') and not include_at_lines:
                starts_with_at = True
                for i in range(at_start + 1, len(source_lines)):
                    next_line = source_lines[i].strip()
                    if next_line and not next_line.startswith('@'):
                        return (next_line, False)
            if line.startswith('@'):
                starts_with_at = True 
            return (line, starts_with_at) 
        return ("", False)
        
    def _extract_skeleton_structure(self, node, source_lines: list[str], classes: list, functions: list, class_name: str = "", current_class_methods: list = None, parent_node = None, processed_nodes = None, processed_classes = None):
        if processed_nodes is None:
            processed_nodes = set()
        if processed_classes is None:
            processed_classes = set()
        node_key = (node.start_point[0], node.start_point[1], node.end_point[0], node.end_point[1])
        if node_key in processed_nodes:
            return
        processed_nodes.add(node_key)
        if not node.children: return
        node_type, name_child_index = self._classify_node_type(node)
        if node_type == "class":
            name = None
            if name_child_index is not None and name_child_index < len(node.children):
                name_child = node.children[name_child_index]
                name_start, name_end = name_child.start_point, name_child.end_point
                if name_start[0] < len(source_lines): 
                    line = source_lines[name_start[0]] 
                    name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
            if not name and parent_node:
                for child in parent_node.children:
                    if self._is_identifier_node(child) and child != node:
                        name_start, name_end = child.start_point, child.end_point
                        if name_start[0] < len(source_lines):
                            line = source_lines[name_start[0]]
                            name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
                            if name: break
            if name:
                class_line = node.start_point[0] + 1
                class_key = (name, class_line)
                if class_key not in processed_classes:
                    processed_classes.add(class_key)
                    def_line, starts_with_at = self._get_definition_line(node, source_lines)
                    if starts_with_at:
                        return
                    methods = []
                    new_class_name = f"{class_name}.{name}" if class_name else name
                    for child in node.children:
                        self._extract_skeleton_structure(child, source_lines, classes, functions, new_class_name, methods, node, processed_nodes, processed_classes)
                    classes.append({'name': name, 'line': class_line, 'definition': def_line, 'methods': methods})
                return

        elif node_type == "function":
            name = None
            internal_name = None
            if name_child_index is not None and name_child_index < len(node.children):
                name_child = node.children[name_child_index]
                name_start, name_end = name_child.start_point, name_child.end_point 
                if name_start[0] < len(source_lines):
                    line = source_lines[name_start[0]]
                    internal_name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
            
            if parent_node:
                for child in parent_node.children:
                    if self._is_identifier_node(child) and child != node:
                        name_start, name_end = child.start_point, child.end_point
                        if name_start[0] < len(source_lines):
                            line = source_lines[name_start[0]]
                            name = line[name_start[1]:name_end[1]].strip() if name_start[0] == name_end[0] else line[name_start[1]:].strip()
                            if name: break

            if not name:
                name = internal_name
            if name:
                def_line, starts_with_at = self._get_definition_line(node, source_lines)
                if starts_with_at:
                    return
                func_info = {'name': name, 'line': node.start_point[0] + 1, 'definition': def_line}
                if current_class_methods is not None:
                    current_class_methods.append(func_info)
                else: 
                    functions.append(func_info) 
                return
        for child in node.children:
            self._extract_skeleton_structure(child, source_lines, classes, functions, class_name, current_class_methods, node, processed_nodes, processed_classes)

class TestManager:
    def __init__(self, runner_hint: str | None = None, runner_mode_hint: str | None = None, file_ops: "FileOperationsUtil" = None):
        self.runner_hint = runner_hint 
        self.runner_mode_hint = runner_mode_hint 
        self.file_ops = file_ops

    def run_code(self, content: str, file_path: str, generated_test_files: list, run_command: list[str]) -> str:
        if file_path.endswith((".py", ".pyw", ".pyx", ".pyi", ".pxd", ".pxi", ".pyz")):
            content = VERSION_COMPATIBILITY_FIX + "\n\n" + content
        file_exists = os.path.exists(file_path) and os.path.isfile(file_path)
        self.file_ops.save(file_path, content)
        if file_path not in generated_test_files and not file_exists:
            generated_test_files.append(file_path)
        try:
            result = subprocess.run(
                run_command, capture_output=True, text=True, check=False, timeout=60
            )
            if result.returncode != 0:
                output = "Error running code: {}".format(result.stderr)
            else:
                output = "{}\n".format(result.stdout)
            
            estimated_tokens = Utils.count_tokens(output)
            if estimated_tokens > 3000:
                logger.info("Test output is too large ({} tokens), summarizing...".format(estimated_tokens))
                return self.summarize_test_results(output)
            
            return output
        except Exception as e:
            return f"Error: {e}" 

    def summarize_test_results(self, output: str) -> str:
        """
        Summarizes long test outputs when they exceed token limits.
        Preserves important information while preventing token overflow.
        """
        summary_prompt = textwrap.dedent("""
        You are a test result analyzer. You will be provided with the raw output of the tests. 
        Your task is to analyze the test results and provide a concise summary including:
        - Total number of tests
        - Total number of passed tests
        - Total number of failed tests
          - For each failed test, provide the test name, error message, and the root cause of the failure
          - Group failures by the same root cause
        - Total number of errored tests
          - For each errored test, provide the test name, error message, and the root cause of the error
          - Group errors by the same root cause
        **DO NOT INCLUDE xfailed tests and skipped tests in the summary.**
        **Keep the summary concise but preserve all critical failure information.**

        Here is the test results:
        {output}
        """).strip().format(output=output[:50000]) 
        
        retry = 0
        selected_model = QWEN_MODEL_NAME
        while retry < 5:
            try:
                messages = [{"role": "user", "content": summary_prompt}]
                summary, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
                if summary and len(summary.strip()) > 50:
                    return "Test output summarized (original was too large):\n\n{}".format(summary)
            except Exception as exc:
                logger.warning("Error summarizing test results (attempt {}/5): {}".format(retry + 1, exc))
                retry += 1
                if retry < 5:
                    other_models = [m for m in [KIMI_MODEL_NAME, GLM_MODEL_4_6_NAME] if m != selected_model]
                    if other_models:
                        selected_model = other_models[retry % len(other_models)]
                    time.sleep(1)
        
        truncated = output[:2000] + "\n\n... [output truncated due to size, {} more characters] ...".format(len(output) - 2000)
        return "Test output too large to summarize. Truncated version:\n\n{}".format(truncated)


class SearchManager:
    def search_in_all_files(self, grep_search_command: str) -> str:
        cmd = grep_search_command.lstrip()
        if not cmd.startswith("grep"):
            return f"Error: Invalid command. Expected a grep command but got: '{grep_search_command}'"
        try:
            result = subprocess.run(
                ["bash", "-c", grep_search_command],
                capture_output=True,
                text=True,
                timeout=45
            )
        except Exception as e:
            return f"Error: Failed to execute grep command: {e}"
        if result.returncode > 1: 
            error_msg = result.stderr.strip() or "Unknown error"
            return f"Error: Grep command failed with return code {result.returncode}: {error_msg}"
        output = result.stdout

        if not output.strip():
            return "No matches found for pattern in codebase."
        if Utils.count_tokens(output) > 3000:
            return "Search results are too long. Please refine your search term into more specific terms."
        return output

    def search_in_file(self, file_path: str, search_term: str) -> str:
        def extract_matches(filepath, term, max_output_lines=1000):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    lines = f.read().splitlines() 
            except Exception as e:
                return f"Error reading '{filepath}': {e}"

            match = re.escape(term)
            match_lines = [i + 1 for i, line in enumerate(lines) if match in line]
            if not match_lines:
                return f"'{term}' not found in file '{filepath}'"

            context = 20
            seen = set()
            chunks = []
            for ln in match_lines:
                start = max(1, ln - context)
                end = min(len(lines), ln + context)
                rkey = (start, end)
                if rkey in seen:
                    continue
                seen.add(rkey)
                chunk = lines[start - 1:end]
                chunks.append(f"(lines {start}-{end}):\n" + "\n".join(chunk))
            return Utils.limit_strings("\n\n".join(chunks), n=max_output_lines)

        output = extract_matches(file_path, search_term)
        if Utils.count_tokens(output) > 3000:
            return "Search results are too long. Please refine your search term into more specific terms."
        return output

class Utils:
    @classmethod
    def limit_strings(cls, strings: str, n=1000) -> str:
        strings_list = strings.split("\n")
        if len(strings_list) > n:
            return (
                "\n".join(strings_list[:n])
                + "\n..."
                + f"({len(strings_list)-n} more lines)"
            )
        else:
            return strings
 
    @classmethod
    def count_tokens(cls, messages: list | str) -> int:
        import re 
 
        if isinstance(messages, list):
            text = " ".join(
                str(m.get("content", "") if isinstance(m, dict) else m)
                for m in messages
            )
        else:
            text = messages

        tokens = re.findall(r"\w+|[^\w\s]|\s+", text)
        count = 0
        for token in tokens:
            if token.isspace():
                continue
            elif len(token) == 1:
                count += 1
            else:
                count += max(1, (len(token) + 2) // 3)
        return count
 
    @classmethod
    def load_json(cls, json_string: str) -> dict:
        try:
            return json.loads(json_string)
        except Exception as e:
            try:
                return eval(json_string)
            except Exception as e:

                fixed_json = EnhancedNetwork.fix_json_string_with_llm(json_string)
                if fixed_json:
                    return fixed_json
                else:
                    raise JSONDecodeError("Invalid JSON", json_string, 0)

class EnhancedCOT:
    def __init__(self, latest_observations_to_keep=5, summarize_batch_size=10):
        self.thoughts = []
        self.latest_observations_to_keep = latest_observations_to_keep
        self.repeated_thoughts = 0
        self.summarize_batch_size = summarize_batch_size 
        self.summaries = {} 
        self.summarized_ranges = []

    def _get_summary_for_index(self, idx):
        for (start, end), summary in self.summaries.items():
            if start <= idx < end:
                return summary
        return None

    def _check_and_summarize_if_needed(self):
        total_thoughts = len(self.thoughts)
        cutoff_idx = total_thoughts - self.latest_observations_to_keep
        if cutoff_idx < self.summarize_batch_size:
            return
        unsummarized = 0
        for s, e in sorted(self.summarized_ranges):
            if s <= unsummarized < e:
                unsummarized = e
            elif s > unsummarized: 
                break
        if unsummarized >= cutoff_idx: 
            return
        summarize_start = unsummarized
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

    def _summarize_messages_batch(self, start_idx, end_idx):
        if start_idx >= end_idx or end_idx > len(self.thoughts):
            return None
        conversation_parts = []
        for i in range(start_idx, end_idx):
            thought = self.thoughts[i]
            if getattr(thought, 'is_deleted', False):
                continue
            assistant_part = (f"next_thought: {thought.next_thought}\n"
                              f"next_tool_name: {thought.next_tool_name}\n" 
                              f"next_tool_args: {thought.next_tool_args}\n") 
            obs = thought.observation
            if isinstance(obs, (list, tuple)):
                try:
                    obs_render = json.dumps(list(obs), ensure_ascii=False)
                except Exception:
                    obs_render = str(obs)
            else:
                obs_render = str(obs) if obs else ""
            if len(obs_render) > 40000:
                obs_render = obs_render[:40000] + "... [truncated for summarization]"
            user_part = f"observation: {obs_render}"
            conversation_parts.append(
                {
                    "assistant": assistant_part,
                    "user": user_part,
                    "is_error": getattr(thought, 'is_error', False),
                }
            )
        if not conversation_parts:
            return None
        conv_lines = []
        for idx, part in enumerate(conversation_parts, 1):
            conv_lines.append(f"\n--- Step {idx} ---")
            conv_lines.append(f"Assistant: {part['assistant']}")
            user_obs = part["user"] 
            if len(user_obs) > 40000:
                user_obs = user_obs[:40000] + "... [truncated]" 
            conv_lines.append(f"User: {user_obs}")
            if part.get("is_error"):
                conv_lines.append("[Error occurred]")
        conversation_text = "\n".join(conv_lines)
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
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that summarizes conversation history concisely.",
            },
            {"role": "user", "content": summarization_prompt},
        ]
        for _ in range(3):
            try:
                response, _ = EnhancedNetwork.make_request(
                    messages, model=QWEN_MODEL_NAME, temperature=0.0
                )
                return response.strip() 
            except Exception:
                time.sleep(1) 
        return None

    def is_thought_repeated(self):
        if len(self.thoughts) < 2:
            self.repeated_thoughts = 0
            return False
        last = self.thoughts[-1]
        prev = self.thoughts[-2]
        if (last.next_tool_name == prev.next_tool_name and
            last.next_tool_args == prev.next_tool_args):
            self.repeated_thoughts += 1
            return True
        self.repeated_thoughts = 0
        return False 
 
    def add_action(self, action):
        self.thoughts.append(action)
        if len(self.thoughts) >= self.latest_observations_to_keep + self.summarize_batch_size:
            self._check_and_summarize_if_needed()
        return True

    def to_str(self):
        messages = []
        last_summary_range = None

        allowed_ranges = set(self.summarized_ranges[-MAX_SUMMARY_RANGES:]) if self.summarized_ranges else set()
        total = len(self.thoughts)
        keep_last = self.latest_observations_to_keep

        for i, thought in enumerate(self.thoughts):
            if getattr(thought, 'is_deleted', False):
                continue

            recent = i >= total - keep_last

            if not recent:
                summary = self._get_summary_for_index(i)
                if summary:
                    found_range = False
                    for (start, end), _ in self.summaries.items():
                        if start <= i < end:
                            cur_range = (start, end)
                            if cur_range not in allowed_ranges:
                                found_range = True
                                break 
                            if cur_range != last_summary_range:
                                messages.append({ 
                                    "role": "system",
                                    "content": f"[Summarized conversation history (steps {start+1} to {end}):\n{summary}\n]"
                                })
                                last_summary_range = cur_range
                            found_range = True
                            break
                    if found_range:
                        continue
                assistant_str = (f"next_thought:{thought.next_thought}\n"
                                 f"next_tool_name:{thought.next_tool_name}\n"
                                 f"next_tool_args:{thought.next_tool_args}")

                obs = thought.observation
                if isinstance(obs, (list, tuple)):
                    try:
                        obs_render = json.dumps(list(obs), ensure_ascii=False)
                    except Exception:
                        obs_render = str(obs)
                else:
                    obs_render = str(obs) if obs else ""
                user_str = f"observation: {obs_render}"

                messages.append({"role": "assistant", "content": assistant_str})
                messages.append({"role": "user", "content": user_str})
            else:
                if thought.is_error is None or i == total - 1:
                    assistant_str = (f"next_thought:{thought.next_thought}\n"
                                     f"next_tool_name:{thought.next_tool_name}\n"
                                     f"next_tool_args:{thought.next_tool_args}")
 
                    obs = thought.observation
                    if isinstance(obs, (list, tuple)):
                        try:
                            obs_render = json.dumps(list(obs), ensure_ascii=False)
                        except Exception:
                            obs_render = str(obs)
                    else:
                        obs_render = str(obs)
                    user_str = f"observation: {obs_render}"
                else:
                    if self.thoughts[-1].is_error is None and thought.is_error is not None:
                        assistant_str = (f"next_thought:{thought.next_thought}\n"
                                         f"next_tool_name:{thought.next_tool_name}\n"
                                         f"next_tool_args:{thought.next_tool_args}") 
                        obs = thought.observation
                        if obs is None: 
                            obs_len = 0
                        elif isinstance(obs, (list, tuple)):
                            obs_len = len(obs)
                        else:
                            obs_len = len(str(obs).splitlines())
                        user_str = f"observation: error ocurred. detailed output omitted ({obs_len}) lines\n"
                    else:
                        assistant_str = (f"next_thought:{thought.next_thought}\n"
                                         f"next_tool_name:{thought.next_tool_name}\n"
                                         f"next_tool_args:{thought.next_tool_args}")
                        obs = thought.observation
                        if isinstance(obs, (list, tuple)):
                            try:
                                obs_render = json.dumps(list(obs), ensure_ascii=False)
                            except Exception:
                                obs_render = str(obs)
                        else:
                            obs_render = str(obs)
                        user_str = f"observation: {obs_render}"
                messages.append({"role": "assistant", "content": assistant_str})
                messages.append({"role": "user", "content": user_str})

        return messages

    class Action:
        def __init__( 
            self,
            next_thought: str,
            next_tool_name: str,
            next_tool_args: dict, 
            observation,
            is_error: bool = False,
            raw_response: str = None,
            total_attempts: int = 0,
            inference_error_counter: dict = None,
            request_data: list = None,
        ):
            self.next_thought = next_thought
            self.next_tool_name = next_tool_name
            self.next_tool_args = next_tool_args
            self.observation = ";".join(observation) if isinstance(observation, list) else observation
            self.is_error = is_error
            self.raw_response = raw_response
            self.total_attempts = total_attempts
            self.inference_error_counter = inference_error_counter
            self.request_data = request_data
            self.is_deleted = False

class FileSystemManager:
    def __init__(self):
        pass

    def get_file_content(
        self,
        file_path: str,
        search_start_line: int = None,
        search_end_line: int = None,
        search_term: str = None,
        limit: int = 1000,
        add_line_numbers: bool = False,
        search_in_file_callback=None,
    ) -> str:
        
        def add_line_numbers_to_content(content: str, start_line: int = 1) -> str:
            lines = content.splitlines()
            numbered_lines = []
            for i, line in enumerate(lines):
                line_num = start_line + i
                numbered_lines.append(f"{line_num:6}|{line}")
            return "\n".join(numbered_lines)

        if search_term and search_in_file_callback:
            return search_in_file_callback(file_path, search_term)

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            if search_start_line is not None or search_end_line is not None:

                lines = f.readlines()
                start_idx = max(0, (search_start_line or 1) - 1)
                end_idx = min(len(lines), search_end_line or len(lines))
                content = "".join(lines[start_idx:end_idx])
                if add_line_numbers:
                    result = add_line_numbers_to_content(content, start_idx + 1)
                else:
                    result = content
            else:
                content = f.read()
                if add_line_numbers: 
                    result = add_line_numbers_to_content(content, 1)
                else: 
                    result = content

        return Utils.limit_strings(result, n=limit) if limit != -1 else result

    def list_directory_structure(self, directory_path: str, max_depth: int = 0) -> str:
        if not os.path.exists(directory_path):
            return f"Error: Directory '{directory_path}' does not exist."
        if not os.path.isdir(directory_path):
            return f"Error: '{directory_path}' is not a directory."
        
        ignore = {
            ".git",
            "__pycache__",
            ".pytest_cache",
            "node_modules",
            ".tox",
            ".venv",
            "venv", 
            ".eggs"
        } 

        def tree(path: str, prefix: str = "", depth: int = 0, current_max_depth: int = 0) -> list[str]:
            if depth > current_max_depth:
                return []

            try:
                items = sorted(os.listdir(path))
            except (PermissionError, OSError) as e:
                return [f"{prefix}[Error reading directory: {str(e)}]"]

            dirs = [
                i for i in items
                if os.path.isdir(os.path.join(path, i))
                and not i.startswith(".")
                and i not in ignore 
                and not i.endswith(".egg-info") 
            ]

            files = [
                i for i in items
                if os.path.isfile(os.path.join(path, i))
                and not i.startswith(".")
            ]

            lines: list[str] = []

            for idx, d in enumerate(dirs):
                is_last = (idx == len(dirs) - 1) and not files
                branch = "└── " if is_last else "├── "
                new_prefix = prefix + ("    " if is_last else "│   ")

                lines.append(f"{prefix}{branch}{d}/")
                lines.extend(tree(os.path.join(path, d), new_prefix, depth + 1, current_max_depth))

            for idx, f in enumerate(files):
                is_last = idx == len(files) - 1 
                branch = "└── " if is_last else "├── "
                lines.append(f"{prefix}{branch}{f}") 

            return lines

        def count_tokens(text: str) -> int:
            try:
                if 'Utils' in globals() and hasattr(Utils, 'count_tokens'):
                    return Utils.count_tokens(text)
            except (NameError, AttributeError):
                pass
            return len(text) // 4
        MAX_TOKENS = 3000
        current_depth = max_depth
        while current_depth >= 0:
            entries = tree(directory_path, "", 0, current_depth)
            result = f"Directory structure (depth={current_depth}):\n{directory_path}/\n" + "\n".join(entries)
            
            token_count = count_tokens(result)
            
            if token_count <= MAX_TOKENS:
                if current_depth < max_depth:
                    result += f"\n\n[Note: Requested depth {max_depth} exceeded token limit. Showing depth {current_depth} instead ({token_count} tokens).]"
                return result
            
            if current_depth == 0:
                result += f"\n\n[Warning: Result exceeds token limit ({token_count} tokens > {MAX_TOKENS} tokens). Consider using a more specific directory_path.]"
                return result
            current_depth -= 1
        entries = tree(directory_path, "", 0, 0)
        result = f"Directory structure (depth=0):\n{directory_path}/\n" + "\n".join(entries)
        return result

class FileOperationsUtil:
    def __init__(self, new_files_created: list):
        self.new_files_created = new_files_created
        self.file_system_manager = None
        self.search_manager = None

    def get_file_content(
        self,
        file_path: str, 
        search_start_line: int = None,
        search_end_line: int = None,
        search_term: str = None, 
        limit: int = 1000,
        add_line_numbers: bool = False,
    ) -> str:
        search_callback = lambda fp, st: self.search_manager.search_in_file(fp, st)
        return self.file_system_manager.get_file_content(
            file_path=file_path,
            search_start_line=search_start_line,
            search_end_line=search_end_line,
            search_term=search_term,
            limit=limit,
            add_line_numbers=add_line_numbers,
            search_in_file_callback=search_callback,
        )

    def save(self, file_path: str, content: str) -> str:
        with open(file_path, "w") as file:
            file.write(content)
        self.new_files_created.append(file_path)
        return f"File {file_path} saved successfully"
 
    def set_managers(self, file_system_manager, search_manager):
        """Set manager references after initialization to avoid circular dependencies."""
        self.file_system_manager = file_system_manager
        self.search_manager = search_manager

class CodeEditManager:
    def __init__(self, file_ops: "FileOperationsUtil" = None):
        self.file_ops = file_ops

    def apply_code_edit(self, file_path: str, search: str, replace: str) -> str:
        def add_context_to_similar_match(
            original_content: str, formatted_match: str, context_lines: int = 2
        ) -> str:
            """Add context lines around a similar match for better understanding."""
            lines = original_content.split("\n")
            match_lines = formatted_match.split("\n") 
            if len(match_lines) < 2:
                return formatted_match 
            actual_content_lines = match_lines[1:]
            actual_content = "\n".join(actual_content_lines)
            best_match_start = -1
            best_similarity = 0

            for i in range(len(lines) - len(actual_content_lines) + 1):
                candidate_lines = lines[i : i + len(actual_content_lines)]
                candidate_content = "\n".join(candidate_lines)
                import difflib

                similarity = difflib.SequenceMatcher(
                    None, actual_content.strip(), candidate_content.strip()
                ).ratio()
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_start = i
            if best_match_start == -1:
                return formatted_match  
            
            start_line = max(0, best_match_start - context_lines)
            end_line = min(
                len(lines), best_match_start + len(actual_content_lines) + context_lines
            )
            context_lines_list = []
            for i in range(start_line, end_line):
                line_num = i + 1
                prefix = (
                    ">>> "
                    if best_match_start
                    <= i
                    < best_match_start + len(actual_content_lines)
                    else "    "
                )
                context_lines_list.append(f"{prefix}{line_num:4}| {lines[i]}")
            description = (
                match_lines[0]
                if match_lines
                else f"Match found at lines {best_match_start+1}-{best_match_start+len(actual_content_lines)}"
            )
            return f"{description}\n" + "\n".join(context_lines_list)

        def find_most_similar_content(
            original_content: str, search_string: str, max_results: int = 3
        ) -> list[tuple[float, str]]:
            """Find the most similar content chunks to the search string.""" 
            import difflib

            lines = original_content.split("\n") 
            chunks = []
            for i, line in enumerate(lines):
                if line.strip():  # Skip empty lines
                    chunks.append((f"Line {i+1}: {line.strip()}", line.strip()))
            search_lines = search_string.split("\n")
            target_chunk_size = max(3, len(search_lines))
            for i in range(len(lines) - target_chunk_size + 1):
                chunk_lines = lines[i : i + target_chunk_size]
                chunk_content = "\n".join(chunk_lines).strip()
                if chunk_content:
                    chunks.append(
                        (f"Lines {i+1}-{i+target_chunk_size}: ...", chunk_content)
                    )
            similarities = []
            for chunk_desc, chunk_content in chunks:
                ratio = difflib.SequenceMatcher(
                    None, search_string.strip(), chunk_content
                ).ratio()
                if ratio > 0.3:
                    similarities.append((ratio, chunk_desc, chunk_content))
            similarities.sort(key=lambda x: x[0], reverse=True)
            return [
                (ratio, f"{desc}\n{content}")
                for ratio, desc, content in similarities[:max_results]
            ]

        if search == replace:
            return "ERROR: search and replace are the same. Please provide a different search and replace."
        if not os.path.exists(file_path):
            return f"Error: file '{file_path}' does not exist."
        original = self.file_ops.get_file_content(file_path, limit=-1)
        match original.count(search):
            case 0:
                similar_matches = find_most_similar_content(original, search, 1)
                error_msg = f"Error: search string not found in file {file_path}."
                if similar_matches:
                    error_msg += f"\n\nMost similar snippet found (you may need to adjust your search string):"
                    for i, (ratio, content) in enumerate(similar_matches, 1):
                        similarity_pct = int(ratio * 100)
                        content_with_context = add_context_to_similar_match( 
                            original, content, context_lines=2 
                        )
                        error_msg += f"\n\n{i}. Similarity: {similarity_pct}%\n{content_with_context}"
                else:
                    error_msg += " No similar content found. Please check the file content and provide the exact code you want to replace."
                return error_msg
            case 1:
                new_content = original.replace(search, replace)
                try:
                    self.file_ops.save(file_path, new_content)

                    replace_pos = new_content.find(replace)
                    if replace_pos != -1:
                        lines = new_content.split("\n")
                        chars_so_far = 0
                        replace_line_start = 0
                        for i, line in enumerate(lines):
                            if chars_so_far + len(line) >= replace_pos:
                                replace_line_start = i
                                break
                            chars_so_far += len(line) + 1  # +1 for newline
                        replace_lines_count = replace.count("\n") + 1
                        replace_line_end = replace_line_start + replace_lines_count - 1
                        start_line = max(0, replace_line_start - 10)
                        end_line = min(len(lines), replace_line_start + 10)
                        context_lines = []
                        for i in range(start_line, end_line):
                            line_num = i + 1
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
                try:
                    subprocess.run(
                        ['git', 'update-ref', ref_name, git_stash_hash],
                        check=True,
                        timeout=30
                    )
                except Exception:
                    pass  # If update-ref fails, continue without ref
            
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
            subprocess.run(['git', 'reset', '--hard', 'HEAD'], check=False, timeout=30)
            subprocess.run(['git', 'clean', '-fd'], check=False, timeout=30)
            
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
            logger.error(error_msg)
            return False, error_msg, [], {}


class EnhancedToolManager:
    TOOL_LIST = {}

    def __init__(self, **kwargs):
        pass

    def get_tool_docs(self) -> str: 
        return "\n\n".join(
            [ 
                json.dumps(tool_metadata, ensure_ascii=False)
                for _, tool_metadata in self.TOOL_LIST.items()
            ]
        )

    @classmethod
    def tool_parsing(cls, fn):
        tool_schemas = None
        name = fn.__name__
        doc_fn = fn.__doc__ or ""
        doc = doc_fn.split("Arguments:")[0]
        output_description = doc_fn.split("Output:")
        if len(output_description) > 1:
            output_description = "Output: " + output_description[1].strip()
            doc = doc + "\n\n" + output_description
        sig = inspect.signature(fn)
        properties = {}
        required = []
        for param in sig.parameters.values():
            if param.name == "self":
                continue
            if param.default is param.empty and param.kind in (
                param.POSITIONAL_OR_KEYWORD,
                param.KEYWORD_ONLY,
            ):
                required.append(param.name)
            type_hint = (
                str(param.annotation) if param.annotation != param.empty else "string"
            )
            param_description = re.search(f"{param.name}:([^\n]+)", doc_fn)
            if param_description:
                param_description = param_description.group(1)
            else:
                raise ValueError(
                    f"Parameter description not found for {param.name} in {doc_fn}: tool name: {name}"
                )
            if ("list" in type_hint.lower()) and ("str" in type_hint):
                properties[param.name] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": param_description,
                }
                continue
            elif "str" in type_hint:
                json_type = "string"
            elif "int" in type_hint:
                json_type = "integer"
            elif "float" in type_hint:
                json_type = "number"
            elif "bool" in type_hint: 
                json_type = "boolean"
            else: 
                json_type = "string"
            properties[param.name] = {
                "type": json_type,
                "description": param_description,
            }
        parameters = {"type": "object", "properties": properties, "required": required}
        tool_schemas = {
            "name": name,
            "description": doc.strip(),
            "input_schema": parameters,
        }
        return tool_schemas

    def get_tool(self, tool_name: str):
        if tool_name not in self.TOOL_LIST:
            return f"Error: tool '{tool_name}' not found"
        tool_method = getattr(self, tool_name, None)
        if tool_method is None or not callable(tool_method):
            return f"Error: tool '{tool_name}' does not exist. Please use one of the following tools: {', '.join(self.TOOL_LIST.keys())}"
        return tool_method

    def tool(fn):
        def wrapper(self, *args, **kwargs):
            self.tool_invocations[fn.__name__] = (
                self.tool_invocations.get(fn.__name__, 0) + 1
            )
            try:
                return fn(self, *args, **kwargs)
            except EnhancedToolManager.Error as e:
                if fn.__name__ not in self.tool_failure:
                    self.tool_failure[fn.__name__] = {
                        j: 0 for j in self.Error.ErrorType.__members__
                    }
                self.tool_failure[fn.__name__][e.error_type] += 1
                return e.message

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        wrapper.__signature__ = inspect.signature(fn)
        wrapper.__annotations__ = fn.__annotations__.copy()
        wrapper.is_tool = True
        return wrapper

    @classmethod
    def get_tool_args_for_tool(
        self, tool_name: str, required_only: bool = False
    ) -> list[str]:
        if tool_name not in self.TOOL_LIST:
            return f"Error: tool '{tool_name}' not found"
        if not required_only:
            return list(self.TOOL_LIST[tool_name]["input_schema"]["properties"].keys())
        else:
            return self.TOOL_LIST[tool_name]["input_schema"]["required"]

    def get_final_git_patch(self) -> str:
        try:
            command = f"""
            cp .gitignore .gitignore.backup 2>/dev/null || true
            echo 'src/agent.py' >> .gitignore
            echo 'src/agent_runner.py' >> .gitignore
            git add .
            git diff --cached > .patch.txt
            cat .patch.txt
            mv .gitignore.backup .gitignore 2>/dev/null || true
            """

            output = subprocess.run(
                ["bash", "-c", command], timeout=30, capture_output=True, text=True
            )
            return output.stdout
        except Exception as e:

            return f"Error generating git patch: {e}"

    class Error(Exception):

        class ErrorType(Enum):
            SYNTAX_ERROR = 1
            RUNTIME_ERROR = 2
            TIMEOUT = 3
            FILE_NOT_FOUND = 4
            SEARCH_TERM_NOT_FOUND = 5
            UNKNOWN = 6
            THIRD_PARTY_DEPENDENCIES = 7
            MULTIPLE_SEARCH_RESULTS_FOUND = 8
            BUG_REPORT_REQUIRED = 9
            INVALID_RESPONSE_FORMAT = 10
            INVALID_TOOL_NAME = 11
            INVALID_FILE_PATH = 12
            INVALID_TOOL_CALL = 13
            IMPORT_ERROR = 14

        def __init__(self, error_type: ErrorType, message: str):
            self.error_type = error_type
            self.message = message

class EnhancedNetwork:
    @classmethod
    def _extract_tool_call_from_block(cls, block: str) -> dict | None:
        tool_name_match = re.search(r"tool_name\s*:\s*([^\s]+)", block, re.IGNORECASE)
        if not tool_name_match:
            return None
        tool_name = tool_name_match.group(1).strip('"\'')
        args_match = re.search(r"tool_args\s*:\s*\{", block, re.IGNORECASE)
        if not args_match:
            return None
        args_start = args_match.end() - 1
        json_str = cls._extract_balanced_braces(block, args_start)
        if json_str:
            try:
                tool_args = json.loads(json_str)
                return {"tool_name": tool_name, "tool_args": tool_args} 
            except json.JSONDecodeError: 
                try:
                    tool_args = json.loads(json_str.replace("'", '"'))
                    return {"tool_name": tool_name, "tool_args": tool_args}
                except Exception:
                    pass
        return None

    @classmethod
    def _extract_balanced_braces(cls, text: str, start_pos: int) -> str | None:
        if start_pos >= len(text):
            return None
        brace_count, in_string, escape_next, start = 0, False, False, -1
        for i in range(start_pos, len(text)):
            c = text[i]
            if escape_next:
                escape_next = False 
                continue 
            if c == "\\":
                escape_next = True
                continue
            if c == '"':
                in_string = not in_string
                continue
            if not in_string:
                if c == "{":
                    if start == -1: 
                        start = i 
                    brace_count += 1
                elif c == "}":
                    brace_count -= 1
                    if brace_count == 0 and start != -1:
                        return text[start : i + 1]
        return None

    @classmethod
    def get_cost_usage(cls) -> dict:
        global run_id
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/usage?evaluation_run_id={run_id if run_id else str(uuid4())}"
        try:
            response = requests.get(url)
            response.raise_for_status()
            usage_info = response.json() 
            if isinstance(usage_info, dict): 
                return usage_info
            return {"used_cost_usd": 0, "max_cost_usd": float("inf")}
        except Exception:
            return {"used_cost_usd": 0, "max_cost_usd": float("inf")}

    @classmethod
    def inference(
        cls,
        messages: list[dict],
        model: str,
        run_id: str = str(uuid4()),
        temperature: float = 0.0, 
    ) -> dict:
        models = [model] if isinstance(model, str) else model 
        cleaned_msgs = [
            {"role": m["role"], "content": m.get("content", "")}
            for m in messages
            if m.get("role") in {"system", "user", "assistant", "tool"}
            and (m.get("role") != "assistant" or m.get("content", "").strip())
        ]
        if not cleaned_msgs:
            raise RuntimeError("No valid messages to send to proxy.")

        result = cls._request_next_action_with_retry(
            cleaned_msgs, models=models, temperature=temperature
        )
        return result

    @classmethod
    def is_http_response(cls, raw_text: str):
        if "API request failed with status 429" in raw_text:
            return False, cls.ErrorType.RATE_LIMIT_EXCEEDED.name
        if "Read timed out" in raw_text:
            return False, cls.ErrorType.TIMEOUT.name
        if "HTTP ERROR: Request failed for model" in raw_text:
            return False, cls.ErrorType.NETWORK_ERROR.name
        return True, None

    @classmethod
    def make_request(
        cls,
        messages: list, 
        model: str, 
        attempt: int = 0,
        temperature: float = 0.0,
        timeout: int = 150,
        tool_mode: str = "none",
        tool_docs: list = [],
    ) -> tuple[str, list]:
        global run_id, agent_start_time
        elapsed_time = time.time() - agent_start_time
        if elapsed_time > 1300:
            raise RuntimeError(f"Agent execution timeout after {elapsed_time} seconds")
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/inference"
        attempts = max(1, attempt or 1)
        request_data = {
            "evaluation_run_id": run_id if run_id else str(uuid4()),
            "messages": messages,
            "temperature": temperature,
            "model": model,
            "tool_mode": tool_mode,
            "tools": tool_docs,
        }
        headers = {"Content-Type": "application/json"}
        for i in range(attempts):
            try:
                resp = requests.post(
                    url, json=request_data, timeout=(30, timeout), headers=headers
                )
                resp.raise_for_status()
                try:
                    resp_json = resp.json()
                except JSONDecodeError as e:
                    if i >= attempts - 1:
                        raise ValueError(f"HTTP ERROR: Invalid JSON response for model {model} after {attempts} attempts: {e}")
                    continue
                try:
                    raw_text = resp_json["content"]
                    tool_calls = resp_json["tool_calls"] 
                except Exception:
                    raise RuntimeError( 
                        f"HTTP ERROR: Response Parse Error timeout for model {model} after {attempts} attempts"
                    )
                if (tool_mode == "none" and not raw_text) or (
                    tool_mode != "none" and not tool_calls
                ):
                    raise RuntimeError(
                        f"HTTP ERROR: NO RESPONSE FOUND Tool model {model} after {attempts} attempts"
                    )
                return raw_text, tool_calls
            except requests.exceptions.Timeout:
                if i >= attempts - 1:
                    raise RuntimeError(
                        f"HTTP ERROR: Request timeout for model {model} after {attempts} attempts"
                    )
                time.sleep(1)
            except requests.exceptions.ConnectionError as e:
                if i >= attempts - 1:
                    raise RuntimeError(
                        f"HTTP ERROR: Connection error for model {model} after {attempts} attempts: {e}"
                    )
                time.sleep(1)
            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else "unknown"
                if status_code == 504:
                    if i >= attempts - 1: 
                        raise RuntimeError( 
                            f"HTTP ERROR 504: Gateway Timeout for model {model} after {attempts} attempts: {e}"
                        )
                    time.sleep(1)
                    continue
                error_msg = f"HTTP ERROR: HTTP ERROR {status_code} for model {model}"
                if i >= attempts - 1:
                    raise RuntimeError(f"{error_msg} after {attempts} attempts: {e}")
                time.sleep(1)
            except requests.exceptions.RequestException as e:
                if i >= attempts - 1:
                    raise RuntimeError(
                        f"HTTP ERROR: Request failed for model {model} after {attempts} attempts: {e}"
                    )
                time.sleep(1)
        raise RuntimeError(
            f"HTTP ERROR: Failed to get response for model {model} after {attempts} attempts"
        )

    @classmethod
    def parse_malformed_json(cls, arguments: list[str], json_string: str) -> dict | str:
        pattern = r",\s*".join(rf'"{k}": (.*)' for k in arguments)
        match = re.search(pattern, json_string) 
        if not match:
            return f"Error: {json_string} can not match pattern {pattern}"
        return {
            k: match.group(i + 1).strip().strip('"').replace("\\n", "\n") 
            for i, k in enumerate(arguments)
        }

    @classmethod
    def _request_next_action_with_retry(
        cls,
        messages: dict,
        models: list[str],
        max_retries: int = 3, 
        temperature: float = 0.0, 
    ) -> str:
        raw_text = None
        error_counter = cls.get_error_counter()
        next_thought = next_tool_name = next_tool_args = None
        total_attempts = 0
        current_model_idx = 0
        used_model = models[0] if models else None
        for attempt in range(max_retries):
            try:
                total_attempts += 1
                current_model = models[min(current_model_idx, len(models) - 1)]
                used_model = current_model
                raw_text, _ = cls.make_request(
                    messages, model=current_model, temperature=temperature
                )
                is_valid, error_msg = cls.is_valid_response(raw_text)
                if not is_valid:
                    raise Exception(error_msg)
                next_thought, next_tool_name, next_tool_args, error_msg = (
                    cls.parse_response(raw_text)
                )
                if error_msg:
                    raise Exception(error_msg)
                break
            except Exception as e:
                error_body = str(e)
                is_504_error = "504" in error_body or "HTTP ERROR 504" in error_body or "Gateway Timeout" in error_body
                if "Agent execution timeout" in error_body:
                    raise RuntimeError(error_body)
                if is_504_error and current_model_idx < len(models) - 1: 
                    current_model_idx += 1
                    time.sleep(3) 
                    continue
                if attempt < max_retries - 1:
                    matched = False
                    for key in [
                        "RATE_LIMIT_EXCEEDED", "RESERVED_TOKEN_PRESENT", "EMPTY_RESPONSE",
                        "TIMEOUT", "Invalid JSON", "Invalid response"
                    ]:
                        if key in error_body:
                            attr_name = key if key in cls.ErrorType.__members__ else "INVALID_RESPONSE_FORMAT"
                            error_counter[attr_name] += 1
                            matched = True
                            break
                    if not matched:
                        error_counter[cls.ErrorType.UNKNOWN.name] += 1
                    skip_http = any(
                        x in error_body for x in [
                            "HTTP ERROR", "RATE_LIMIT_EXCEEDED", "RESERVED_TOKEN_PRESENT", 
                            "EMPTY_RESPONSE", "TIMEOUT", "NETWORK_ERROR", "HTTP ERROR 429", "INCOMPLETE_RESPONSE"
                        ]
                    )
                    if not skip_http:
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append(
                            {"role": "user", "content": "observation: " + error_body}
                        )
                    time.sleep(3)
                    continue
                else: 
                    error_counter[cls.ErrorType.TIMEOUT.name] += 1 
                    raise RuntimeError(error_body)
        return (
            next_thought,
            next_tool_name,
            next_tool_args,
            raw_text,
            total_attempts,
            error_counter,
            messages,
            used_model,
        )

    @classmethod
    def parse_next_tool_args(cls, tool_name: str, next_tool_args: str) -> dict | str:
        next_tool_args = next_tool_args.replace("```json", "").strip("```")
        try:
            return Utils.load_json(next_tool_args.strip())
        except JSONDecodeError:
            try:
                return cls.parse_malformed_json(
                    EnhancedToolManager.get_tool_args_for_tool(
                        tool_name, required=True
                    ),
                    next_tool_args,
                )
            except (EnhancedToolManager.Error, Exception):
                raise Exception(f"Invalid JSON: {next_tool_args}")

    @classmethod
    def sanitise_text_resp(cls, text_resp: str) -> str:
        text_resp = re.sub(r"['\"]*next_thought['\"]*:", "next_thought:", text_resp)
        text_resp = re.sub(r"['\"]*next_tool_name['\"]*:", "next_tool_name:", text_resp)
        text_resp = re.sub(r"['\"]*next_tool_args['\"]*:", "next_tool_args:", text_resp)
        text_resp = re.sub(r"['\"]*observation['\"]*:", "observation:", text_resp)
        text_resp = re.sub(r"['\"]*tool_call_['\"]*", "tool_call_", text_resp)
        if (
            "next_thought" not in text_resp
            and "next_tool_name:" in text_resp
            and "next_tool_args:" in text_resp
            and text_resp.find("next_tool_name:") < text_resp.find("next_tool_args:")
            and text_resp.find("next_tool_name:") > 10
        ):
            text_resp = "next_thought: " + text_resp
        if (
            "next_tool_name:" in text_resp
            and "next_tool_args:" in text_resp
            and text_resp.find("next_tool_name:") < text_resp.find("next_tool_args:")
        ):
            next_tool_name = (
                text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0]
                .strip().strip("\n").strip("'").strip('"').strip()
            )
            # Overwrite with normalized line
            text_resp = re.sub(
                f"next_tool_name:['\" ]*{re.escape(next_tool_name)}['\" ]*",
                "next_tool_name: " + next_tool_name,
                text_resp,
            )
        return text_resp

    @classmethod
    def is_valid_response(cls, raw_text: str) -> bool:
        if isinstance(raw_text, dict) and raw_text.get("error"):
            return False, cls.ErrorType.EMPTY_RESPONSE.name
        stripped = raw_text.strip()
        lower = raw_text.lower()
        has_next_thought = "next_thought" in lower or "<next_thought>" in lower
        has_next_tool_name = "next_tool_name" in lower or "<next_tool_name>" in lower
        has_next_tool_args = "next_tool_args" in lower or "<next_tool_args>" in lower
        valid_ending = (
            stripped.endswith("}") 
            or stripped.endswith("}]")
            or stripped.endswith("</next_tool_args>")
            or stripped.endswith(">") 
        )
        if has_next_thought and has_next_tool_name and has_next_tool_args and not valid_ending:
            return False, cls.ErrorType.INCOMPLETE_RESPONSE.name
        if not raw_text:
            return False, cls.ErrorType.EMPTY_RESPONSE.name
        if "<|reserved_token_" in raw_text:
            return False, cls.ErrorType.RESERVED_TOKEN_PRESENT.name
        return cls.is_http_response(raw_text)

    @classmethod
    def get_error_counter(cls) -> dict[str, int]:
        return {k: 0 for k in cls.ErrorType.__members__}

    @classmethod
    def parse_response(cls, text_resp: str) -> tuple[str | None, any, any, str | None]:
        error_msg = None
        text_resp = text_resp.strip()
        if "observation:" in text_resp.lower():
            text_resp = re.split(r"observation\s*:", text_resp, flags=re.IGNORECASE)[0].strip()
        text_resp = cls.sanitise_text_resp(text_resp)
        if "Infrastructure is at maximum capacity" in text_resp:
            return None, None, None, "HTTP ERROR Maximum Capacity"
        if "No instances available" in text_resp:
            return None, None, None, "HTTP ERROR NO INSTANCES AVAILABLE"
        next_thought = None
        for pat in [
            r"next_thought\s*:\s*(.*?)(?=\n(?:tool_call_|next_tool_name:|$))",
            r"next_thought\s*:\s*(.*?)(?=\ntool_call_)",
            r"next_thought\s*:\s*(.*?)(?=\nnext_tool_name:)", 
            r"next_thought\s*:\s*(.*)"
        ]:
            match = re.search(pat, text_resp, re.DOTALL | re.IGNORECASE) 
            if match:
                candidate = match.group(1).strip()
                if candidate and len(candidate) > 2:
                    next_thought = candidate
                    break
        if not next_thought:
            next_thought = "Processing request"
        tool_call_matches = list(re.finditer(r"tool_call_(\d+)\s*:", text_resp, re.IGNORECASE))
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
                return next_thought, None, None, "Multi-tool format detected but no valid tool calls extracted"
            tool_names = [c["tool_name"] for c in tool_calls]
            tool_args_list = [c["tool_args"] for c in tool_calls]
            if len(tool_names) == 1:
                return next_thought, tool_names[0], tool_args_list[0], error_msg 
            return next_thought, tool_names, tool_args_list, error_msg 

        if "next_tool_name:" in text_resp and "next_tool_args:" in text_resp:
            name_idx = text_resp.find("next_tool_name:")
            args_idx = text_resp.find("next_tool_args:")
            if text_resp.find("next_thought:") < name_idx < args_idx:
                next_tool_name_raw = text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0].strip()
                next_tool_args_raw = (
                    text_resp.split("next_tool_args:")[1].strip()
                    .split("next_thought:")[0].strip()
                )
                try:
                    if next_tool_name_raw.startswith("["):
                        next_tool_names = Utils.load_json(next_tool_name_raw)
                    else:
                        next_tool_names = [next_tool_name_raw]
                    parsed_args = cls.parse_next_tool_args(next_tool_names, next_tool_args_raw)
                    next_tool_args_list = parsed_args if isinstance(parsed_args, list) else [parsed_args for _ in next_tool_names]
                    if len(next_tool_names) == 1:
                        return next_thought, next_tool_names[0], next_tool_args_list[0], error_msg
                    return next_thought, next_tool_names, next_tool_args_list, error_msg
                except (JSONDecodeError, Exception) as e: 
                    error_msg = f"Invalid JSON in tool args: {str(e)}" 
                    return next_thought, None, None, error_msg

        if "next_thought:" not in text_resp:
            error_msg = "Invalid response. next_thought not found"
        elif "next_tool_name:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. No tool calls found (expected next_tool_name: or tool_call_N:)"
        elif "next_tool_args:" not in text_resp and "tool_call_" not in text_resp:
            error_msg = "Invalid response. next_tool_args not found"
        else:
            error_msg = "Invalid response format. Could not parse tool calls."
        return next_thought, None, None, error_msg

    @classmethod
    def fix_json_string_with_llm(cls, json_string: str, attempt: int = 0) -> dict:
        messages = [
            {
                "role": "system",
                "content": "Fix the json string sent by the user.  Reply only with the json string and nothing else.",
            },
            {"role": "user", "content": json_string},
        ]
        selected_model = QWEN_MODEL_NAME
        retry = 0 
        while retry < 5: 
            try:
                response, _ = cls.make_request(messages, model=selected_model)
                break
            except Exception:
                retry += 1
                remaining = [model for model in AGENT_MODELS if model != selected_model]
                if remaining:
                    selected_model = random.choice(remaining)
                time.sleep(1)
        try:
            response = response.replace("```json", "").strip("```")
            return json.loads(response)
        except Exception:
            return None

    class ErrorType(Enum):
        EMPTY_RESPONSE = 1
        RESERVED_TOKEN_PRESENT = 2
        RATE_LIMIT_EXCEEDED = 3
        INVALID_RESPONSE_FORMAT = 4
        TIMEOUT = 5 
        UNKNOWN = 6
        NETWORK_ERROR = 7 
        AUTHENTICATION_ERROR = 8
        RESOURCE_EXHAUSTED = 9
        INCOMPLETE_RESPONSE = 10

class FixTaskEnhancedToolManager(EnhancedToolManager):

    def __init__(
        self,
        available_tools: Optional[list[str]] = [],
        runner_hint: str | None = None,
        runner_mode_hint: str | None = None,
        initial_checkpoint=None,
        problem_statement: str = None,
        should_review: bool = True,
    ):
        self.new_files_created = []
        self.available_tools = available_tools
        self.runner_hint = runner_hint 
        self.runner_mode_hint = runner_mode_hint
        self.generated_test_files = []
        self.initial_checkpoint = initial_checkpoint
        self.observation_dir = ".observation" 
        self.problem_statement = problem_statement
        self.repo_dir = "."
        self.last_progress_checkpoint = 0
        self.last_reflection_step = 0
        self.cot = None  # Will be set by execute_agent_workflow

        self.saved_observation_counter = 0 
        if should_review:
            self.is_reviewed = False
            self.file_by_file_reviewed = False
        else:
            self.is_reviewed = True
            self.file_by_file_reviewed = True
        os.makedirs(self.observation_dir, exist_ok=True)
        self.file_ops = FileOperationsUtil(new_files_created=self.new_files_created)
        self.search_manager = SearchManager()
        self.file_system_manager = FileSystemManager()
        self.test_manager = TestManager(
            runner_hint=runner_hint,
            runner_mode_hint=runner_mode_hint,
            file_ops=self.file_ops,
        )
        self.code_edit_manager = CodeEditManager(file_ops=self.file_ops)
        self.code_parser = CodeParseUtil()
        self.file_ops.set_managers(self.file_system_manager, self.search_manager)
        self.checkpoint_manager = CheckpointManager()
        self.last_test_status = None  # Track test status for automatic checkpoints
        self.last_checkpoint_step = 0  # Track last automatic checkpoint step
        self.TOOL_LIST = {}
        for cls in self.__class__.__mro__:
            for name, attr in cls.__dict__.items():
                if getattr(attr, "is_tool", False) and name not in self.TOOL_LIST:
                    if (
                        available_tools is not None and name not in available_tools
                    ):
                        continue
                    self.TOOL_LIST[name] = self.__class__.tool_parsing(attr)
        self.tool_failure = {
            k: {j: 0 for j in self.Error.ErrorType.__members__}
            for k in self.TOOL_LIST.keys()
        }
        self.tool_invocations = {k: 0 for k in self.TOOL_LIST.keys()} 
        self.finish_called_count = 0
        self.todo_list = []
        self.todo_counter = 0

    
    @EnhancedToolManager.tool
    def think(self, thought: str) -> str:
        """ Use the tool to think about something. It will not obtain new information or make any changes to the repository, but just log the thought. Use it when complex reasoning or brainstorming is needed. For example, if you explore the repo and discover the source of a bug, call this tool to brainstorm several unique ways of fixing the bug, and assess which change(s) are likely to be simplest and most effective. Alternatively, if you receive some test results, call this tool to brainstorm ways to fix the failing tests.
        Arguments:
            thought: Your thoughts.
        Output:
            Confirmation that the thought has been logged.
        """
        return "ok"

    @EnhancedToolManager.tool
    def apply_code_edit(self, file_path: str, search: str, replace: str) -> str:
        """ 
        Performs targeted text replacement within source files. If there are any syntax errors in the code, it rejects the edit with an error message.
        Arguments:
            file_path: target file for modification
            search: exact text pattern to locate and replace
            replace: new text content to substitute
        Output:
            operation status - success confirmation or detailed error with guidance
        """
        return self.code_edit_manager.apply_code_edit(
            file_path=file_path, search=search, replace=replace
        )

    
    def check_progress_and_reflect(self, step: int, interval: int = 15) -> Optional[str]:
        """
        Provides meta-cognitive checkpoints every N steps to help detect when stuck and prompt reflection.
        
        Returns:
            Reflection prompt string if it's time for a checkpoint, None otherwise
        """
        if step <= 0 or step - self.last_reflection_step < interval:
            return None
        
        # Safety check: ensure cot is available
        if not hasattr(self, 'cot') or self.cot is None:
            return None
        
        # Analyze recent steps
        recent_steps = self.cot.thoughts[self.last_reflection_step:] if self.last_reflection_step > 0 else self.cot.thoughts
        
        if not recent_steps or len(recent_steps) < 3:
            return None
        
        # Count tool types used
        tool_usage = {}
        error_count = 0
        test_status = "UNKNOWN"
        
        for thought in recent_steps:
            if isinstance(thought.next_tool_name, list):
                for tool in thought.next_tool_name:
                    tool_usage[tool] = tool_usage.get(tool, 0) + 1
            else:
                tool_name = thought.next_tool_name if thought.next_tool_name else "none"
                tool_usage[tool_name] = tool_usage.get(tool_name, 0) + 1
            
            if thought.is_error:
                error_count += 1
            
            # Check for test results in observations
            if thought.observation and isinstance(thought.observation, str):
                obs_lower = thought.observation.lower()
                if "passed" in obs_lower or "test passed" in obs_lower:
                    test_status = "PASSED"
                elif "failed" in obs_lower or "test failed" in obs_lower or "error" in obs_lower:
                    if test_status != "PASSED":
                        test_status = "FAILED"
        
        # Check if we're stuck in a pattern
        pattern_warning = ""
        if len(tool_usage) == 1 and list(tool_usage.values())[0] > interval * 0.7:
            pattern_warning = "\n⚠️  WARNING: You've only used '{}' tool in the last {} steps. This may indicate stuck behavior.".format(
                list(tool_usage.keys())[0], interval
            )
        elif len(tool_usage) == 2 and sum(tool_usage.values()) > interval * 0.8:
            tools_list = list(tool_usage.keys())
            pattern_warning = "\n⚠️  WARNING: You've mostly alternated between '{}' and '{}'. This may indicate circular behavior.".format(
                tools_list[0], tools_list[1]
            )
        
        # Check test progress
        test_progress_note = ""
        if test_status == "FAILED":
            test_progress_note = "\n⚠️  IMPORTANT: Tests are still failing. You have not made measurable progress on test success."
        elif test_status == "PASSED":
            test_progress_note = "\n✓  PROGRESS: Tests passed recently. Good work!"
        
        # Build reflection prompt
        tool_summary = ", ".join(["{} ({})".format(k, v) for k, v in sorted(tool_usage.items(), key=lambda x: x[1], reverse=True)])
        
        reflection_prompt = textwrap.dedent("""
        ╔════════════════════════════════════════════════════════════════════════════╗
        ║                    🧠 META-COGNITIVE CHECKPOINT (Step {})                    ║
        ╚════════════════════════════════════════════════════════════════════════════╝

        You have now completed {} steps since the last reflection (steps {} to {}).

        📊 ACTIVITY SUMMARY:
        • Tools used: {}
        • Errors encountered: {}/{} steps{}{}

        🔍 MANDATORY REFLECTION - Answer these questions in your next_thought:

        1. PROGRESS CHECK:
           → Am I measurably closer to solving this problem than {} steps ago?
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
        or revisiting your understanding of the problem.

        Your next next_thought should briefly address these reflection points before taking action.
        """).format(
            step,
            interval,
            self.last_reflection_step,
            step,
            tool_summary,
            error_count,
            len(recent_steps),
            pattern_warning,
            test_progress_note,
            interval
        )
        
        self.last_reflection_step = step
        return reflection_prompt.strip()

    @EnhancedToolManager.tool
    def modify_test_case(self, file_path: str, search: str, replace: str) -> str:
        """
        Modifies test files or test cases when they are incorrect or need correction.
        Use this tool when you identify that a test file or specific test case is wrong and needs to be fixed.
        This tool uses the same underlying mechanism as apply_code_edit but is specifically intended for correcting test files.
        Arguments:
            file_path: path to the test file that needs modification
            search: exact text pattern in the test file to locate and replace (e.g., the incorrect test case code)
            replace: corrected test case code to substitute
        Output:
            Operation status - success confirmation or detailed error with guidance
        """
        return self.code_edit_manager.apply_code_edit(
            file_path=file_path, search=search, replace=replace
        )
    
    @EnhancedToolManager.tool
    def get_function_body(self, file_path: str, function_name: str) -> str:
        """
        Retrieves the complete body of a function from a file, including decorators.
        Arguments:
            file_path: filesystem path to target file.
            function_name: name of the function to retrieve (supports both qualified names like "ClassName.method_name" and simple names like "method_name").
        Returns:
            The complete function body including decorators, or empty string if function not found.
        """
        return self.code_parser.get_function_body(file_path, function_name, add_line_numbers=True)

    @EnhancedToolManager.tool
    def create_fix_plan(self, localized_code_summary: str, affected_files: List[str]) -> str:
        """
        Creates a detailed to-do list plan for fixing the issue based on localized code and problem statement.
        This should be called after the issue has been localized (identified the problematic code).
        Arguments:
            localized_code_summary: Summary of the localized problematic code, including file paths, line numbers, and issue description
            affected_files: List of file paths that need to be fixed
        Output:
            Success message with the created plan
        """
        if not self.problem_statement:
            return "Error: Problem statement not available for planning"

        # Generate plan using LLM
        PLAN_GENERATION_PROMPT = textwrap.dedent(
            """
        You are an expert software engineer creating a detailed fix plan.
        
        Based on the following information:
        1. Problem Statement: {problem_statement}
        2. Localized Code Summary: {localized_code_summary}
        3. Affected Files: {affected_files}
        
        Create a detailed, step-by-step to-do list for fixing this issue. Each task should be:
        - Specific and actionable
        - Small enough to test independently
        - Ordered logically (dependencies first)
        - Include which file(s) and approximate line ranges if known
        
        Return a JSON array of tasks, each with:
        - "description": Clear task description
        - "file_path": File to modify (or "multiple" if multiple files)
        - "line_range": Approximate line range or "unknown"
        - "priority": "high", "medium", or "low"
        - "dependencies": Array of task indices this depends on (empty if none)
        
        Example format:
        [
            {{
                "description": "Read and understand the problematic function in file.py",
                "file_path": "file.py",
                "line_range": "50-80",
                "priority": "high",
                "dependencies": []
            }},
            {{
                "description": "Fix the null pointer issue in process_data function",
                "file_path": "file.py",
                "line_range": "65-70",
                "priority": "high",
                "dependencies": [0]
            }}
        ]
        
        Return ONLY the JSON array, no additional text.
        """
        )

        retry = 0
        selected_model = GLM_MODEL_NAME
        while retry < 5:
            try:
                messages = [
                    {
                        "role": "user",
                        "content": PLAN_GENERATION_PROMPT.format(
                            problem_statement=self.problem_statement,
                            localized_code_summary=localized_code_summary,
                            affected_files=", ".join(affected_files),
                        ),
                    }
                ]
                response, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)

                # Extract JSON from response
                json_match = re.search(r"\[.*\]", response, re.DOTALL)
                if json_match:
                    tasks = json.loads(json_match.group(0))
                else:
                    # Try to parse entire response as JSON
                    tasks = json.loads(response.strip())

                # Validate and store tasks
                if isinstance(tasks, list) and len(tasks) > 0:
                    self.todo_list = []
                    self.todo_counter = 0
                    for idx, task in enumerate(tasks):
                        self.todo_counter += 1
                        # Convert 0-based dependency indices to 1-based IDs
                        deps = task.get("dependencies", [])
                        if deps:
                            # If dependencies are 0-based indices, convert to 1-based IDs
                            deps = [dep + 1 if isinstance(dep, int) and dep < len(tasks) else dep for dep in deps]

                        self.todo_list.append(
                            {
                                "id": self.todo_counter,
                                "description": task.get("description", ""),
                                "file_path": task.get("file_path", "unknown"),
                                "line_range": task.get("line_range", "unknown"),
                                "priority": task.get("priority", "medium"),
                                "dependencies": deps,
                                "status": "pending",  # pending, in_progress, completed, cancelled
                            }
                        )

                    # Save plan to file
                    plan_file = os.path.join(self.observation_dir, f"fix_plan_{int(time.time())}.json")
                    with open(plan_file, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "created_at": time.time(),
                                "problem_statement": self.problem_statement,
                                "localized_code_summary": localized_code_summary,
                                "affected_files": affected_files,
                                "tasks": self.todo_list,
                            },
                            f,
                            indent=2,
                            ensure_ascii=False,
                        )

                    plan_summary = f"Created fix plan with {len(self.todo_list)} tasks:\n"
                    for i, task in enumerate(self.todo_list, 1):
                        plan_summary += f"{i}. [{task['priority']}] {task['description']} ({task['file_path']})\n"
                    plan_summary += f"\nPlan saved to: {plan_file}"

                    return plan_summary
                else:
                    return f"Error: Invalid plan format. Expected list of tasks, got: {type(tasks)}"
            except json.JSONDecodeError as e:
                retry += 1
                if retry >= 5:
                    return f"Error: Failed to parse plan JSON after 5 attempts: {e}"
                time.sleep(1)
            except Exception as e:
                retry += 1
                if retry >= 5:
                    return f"Error: Failed to create plan after 5 attempts: {e}"
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                if other_models:
                    selected_model = random.choice(other_models)
                time.sleep(1)

        return "Error: Failed to create fix plan"

    @EnhancedToolManager.tool
    def get_todo_list(self, status_filter: str = None) -> str:
        """
        Retrieves the current to-do list with optional status filtering
        Arguments:
            status_filter: Optional filter by status ("pending", "in_progress", "completed", "cancelled")
        Output:
            Formatted to-do list with task details
        """
        if not self.todo_list:
            return "No to-do list created yet. Use create_fix_plan first."

        filtered_todos = self.todo_list
        if status_filter:
            filtered_todos = [t for t in self.todo_list if t["status"] == status_filter]

        if not filtered_todos:
            return f"No tasks found with status: {status_filter}"

        result = f"To-Do List ({len(filtered_todos)}/{len(self.todo_list)} tasks):\n\n"
        for task in filtered_todos:
            status_icon = {"pending": "⏳", "in_progress": "🔄", "completed": "✅", "cancelled": "❌"}.get(task["status"], "❓")

            result += f"{status_icon} [{task['id']}] [{task['priority']}] {task['description']}\n"
            result += f"   File: {task['file_path']}, Lines: {task['line_range']}\n"
            if task["dependencies"]:
                result += f"   Depends on: {', '.join(map(str, task['dependencies']))}\n"
            result += "\n"

        # Summary
        status_counts = {}
        for task in self.todo_list:
            status_counts[task["status"]] = status_counts.get(task["status"], 0) + 1

        result += f"\nSummary: {status_counts.get('completed', 0)} completed, "
        result += f"{status_counts.get('in_progress', 0)} in progress, "
        result += f"{status_counts.get('pending', 0)} pending"

        return result

    @EnhancedToolManager.tool
    def update_todo_status(self, todo_id: int, status: str, notes: str = "") -> str:
        """
        Updates the status of a specific to-do item
        Arguments:
            todo_id: The ID of the task to update
            status: New status ("pending", "in_progress", "completed", "cancelled")
            notes: Optional notes about the update
        Output:
            Confirmation message
        """
        if status not in ["pending", "in_progress", "completed", "cancelled"]:
            return f"Error: Invalid status '{status}'. Must be one of: pending, in_progress, completed, cancelled"

        task = next((t for t in self.todo_list if t["id"] == todo_id), None)
        if not task:
            return f"Error: Task with ID {todo_id} not found"

        old_status = task["status"]
        task["status"] = status
        if notes:
            task["notes"] = notes

        # Check dependencies if marking as completed
        if status == "completed":
            deps = task.get("dependencies", [])
            incomplete_deps = [dep_id for dep_id in deps if any(t["id"] == dep_id and t["status"] != "completed" for t in self.todo_list)]
            if incomplete_deps:
                return f"Warning: Task {todo_id} has incomplete dependencies: {incomplete_deps}. Consider completing them first."

        return f"Task {todo_id} updated: {old_status} → {status}" + (f" (Notes: {notes})" if notes else "")

    @EnhancedToolManager.tool
    def get_next_todo(self) -> str:
        """
        Gets the next pending task that has all dependencies completed
        Arguments:
            None
        Output:
            Next task to work on, or message if none available
        """
        if not self.todo_list:
            return "No to-do list created yet. Use create_fix_plan first."

        # Find pending tasks with all dependencies completed
        available_tasks = []
        for task in self.todo_list:
            if task["status"] == "pending":
                deps = task.get("dependencies", [])
                deps_completed = all(any(t["id"] == dep_id and t["status"] == "completed" for t in self.todo_list) for dep_id in deps)
                if not deps or deps_completed:
                    available_tasks.append(task)

        if not available_tasks:
            # Check if all tasks are done
            all_completed = all(t["status"] in ["completed", "cancelled"] for t in self.todo_list)
            if all_completed:
                return "All tasks completed! ✅"
            else:
                return "No available tasks. Some tasks may have incomplete dependencies or all are in progress."

        # Prioritize: high > medium > low, then by ID
        available_tasks.sort(key=lambda t: ({"high": 0, "medium": 1, "low": 2}.get(t["priority"], 3), t["id"]))

        next_task = available_tasks[0]
        result = f"📋 Next Task (ID: {next_task['id']}):\n\n"
        result += f"Priority: {next_task['priority']}\n"
        result += f"Description: {next_task['description']}\n"
        result += f"File: {next_task['file_path']}\n"
        result += f"Lines: {next_task['line_range']}\n"
        if next_task.get("dependencies"):
            result += f"Dependencies (all completed): {', '.join(map(str, next_task['dependencies']))}\n"

        result += f"\nUse update_todo_status({next_task['id']}, 'in_progress') to mark it as started."

        return result

    @EnhancedToolManager.tool
    def list_directory_structure(self, directory_path: str = ".", max_depth: int = 1) -> str:
        """
        Lists the directory structure of the repository
        Arguments:
            directory_path: the directory path to list (default: ".")
            max_depth: maximum depth to traverse (default: 1)
        """
        return self.file_system_manager.list_directory_structure(
            directory_path=directory_path, max_depth=max_depth
        )

    @EnhancedToolManager.tool
    def run_code(self, content: str, file_path: str, run_command: List[str]) -> str:
        """
        Runs any code. You can use this tool directly to run any test code or bug reproduction code.
        Saves the code at the given file_path and then runs it. Do not use this tool to create test or files to reproduce the error unless user has specifically asked you to create test files as part of problem statement.
        Arguments:
            content: text code to write in file
            file_path: path of the file to save the code in. This file should always be in the current working directory.
            run_command: command to run the file (i.e., ["python", "file.py"] or ["node", "file.js"] etc)
        """
        return self.test_manager.run_code(
            content=content,
            file_path=file_path,
            generated_test_files=self.generated_test_files,
            run_command=run_command,
        )

    @EnhancedToolManager.tool
    def run_bash(self, bash_command: List[str]) -> str:
        """
        Executes a bash command such as ls, cat, python --version, npm --version, pip list, etc.
        Arguments:
            bash_command: list of command line arguments, e.g., ["ls", "-l"]
        Output:
            Standard output or error output of the command.
        """
        try:
            result = subprocess.run(bash_command, capture_output=True, text=True, check=False, timeout=30)
            if result.returncode != 0:
                return f"Error running bash command: {result.stderr}\n{result.stdout}"
            return f"{result.stdout}\n{result.stderr}"
        except Exception as e:
            return f"Error: {e}"

    @EnhancedToolManager.tool
    def get_file_content(
        self,
        file_path: str,
        search_start_line: int = None,
        search_end_line: int = None,
        search_term: str = None,
    ) -> str:
        """
        Retrieves file contents with optional filtering based on search term and line numbers
        Arguments:
            file_path: filesystem path to target file.
            search_start_line: optional start line number to begin extraction (1-indexed)
            search_end_line: optional end line number to end extraction (1-indexed)
            search_term: optional text pattern to filter matching lines
        """
        return self.file_ops.get_file_content(
            file_path,
            search_start_line,
            search_end_line,
            search_term, 
            add_line_numbers=True,
            limit=1000,
        )
 
    def get_final_git_patch(self) -> str:
        try:
            exclude = {"src/agent.py", "src/agent_runner.py"}
            try:
                for _p in getattr(self, "generated_test_files", []):
                    if os.path.exists(_p) and os.path.isfile(_p):
                        exclude.add(os.path.relpath(_p))
            except Exception:
                pass

            # Get only modified files (not newly created/untracked files)
            ls = subprocess.run(
                ["git", "ls-files", "-m", "--exclude-standard"],
                capture_output=True, text=True, timeout=30, check=True
            ).stdout.splitlines()

            to_add = [f for f in ls if f not in exclude]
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
            return f"Error generating git patch: {e}"

    def _save_large_observation(self, observation: str, tool_name: str) -> str:
        self.saved_observation_counter += 1
        filename = f"observation_{self.saved_observation_counter}_{tool_name}_{int(time.time())}.txt"
        file_path = os.path.join(self.observation_dir, filename)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(observation)
            return file_path
        except Exception as e:
            return f"Error: Failed to save observation: {e}"

    @EnhancedToolManager.tool
    def search_in_all_files_content(self, grep_search_command: str) -> str:
        """
        Performs grep search across all files in the codebase
        Arguments:
            grep_search_command: grep search command to locate (e.g., "grep <your grep command>").
        Output:
            locations where pattern was found with file paths and line numbers
        """
        return self.search_manager.search_in_all_files(grep_search_command)

    @EnhancedToolManager.tool
    def finish_find_files_to_fix(self, files: List[str]):
        """
        Signals completion of the file finding workflow execution
        Arguments:
            files: The list of files to fix.
        """
        self.files_to_fix = files
        return files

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
    def analyze_solution_tradeoffs(self, proposed_solution: str, complexity_estimate: str, risk_factors: List[str], simpler_alternatives: List[str]) -> str:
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
        try:
            first_num = int(complexity_estimate.split()[0]) if complexity_estimate.split()[0].isdigit() else 0
            if first_num > 30:
                response += "   - Could you break this into smaller incremental changes?\n"
        except:
            pass

        response += f"""
### Decision Matrix:

| Factor | Proposed | Simplest Alternative | Winner |
|--------|----------|---------------------|---------|
| Lines of code | {complexity_estimate} | <10 lines | ? |
| Files changed | ? | 1 | ? |
| Risk level | {len(risk_factors)} risks | Lower | ? |
| Time to implement | ? | 5 min | ? |

### Recommendation:

"""

        # Generate recommendation
        if complexity_score > 5:
            response += "🛑 **STOP**: This solution is complex. Strongly consider simpler alternatives first.\n\n"
            response += "**Required Actions Before Proceeding:**\n"
            response += "1. Try the simplest alternative first\n"
            response += "2. If it fails, document why it's insufficient\n"
            response += "3. Only then consider this more complex solution\n"
        elif complexity_score > 2:
            response += "⚠️ **CAUTION**: This solution has moderate complexity. Ensure simpler alternatives won't work first.\n\n"
            response += "**Recommended Actions:**\n"
            response += "1. Verify simpler alternatives have been tried\n"
            response += "2. Create a checkpoint before implementing\n"
            response += "3. Implement incrementally with tests after each step\n"
        else:
            response += "✓ **PROCEED**: This solution appears reasonable. Still consider creating a checkpoint before major changes.\n\n"

        response += f"""
### Analysis Tracking:
You have analyzed {len(self._solution_analyses)} solution(s) so far.
"""
        return response

    @EnhancedToolManager.tool
    def finish(self):
        '''
        Signals completion of the current workflow execution
        Arguments:
            None
        '''
        if self.finish_called_count >= 1:
            return "finish"
        self.finish_called_count += 1
        return REVIEW_PROMPT

def fix_task_solve_workflow(
    problem_statement: str,
    *,
    timeout: int,
    run_id_1: str,
    enhancement: str,
    n_max_steps=MAX_FIX_TASK_STEPS,
    initial_checkpoint=None,
    should_review: bool = True,
) -> tuple[str, List[str], List[str]]:
    global run_id, _current_tool_manager
    run_id = run_id_1
    cot = EnhancedCOT(
        latest_observations_to_keep=LATEST_OBSERVATIONS_TO_KEEP,
        summarize_batch_size=SUMMARIZE_BATCH_SIZE,
    )
    tool_manager = FixTaskEnhancedToolManager(
        available_tools=[
            "think",
            "list_directory_structure",
            "get_file_content", 
            "get_function_body",
            "search_in_all_files_content",
            "apply_code_edit",
            "run_code", 
            "run_bash",
            "create_fix_plan",
            "get_todo_list",
            "update_todo_status",
            "get_next_todo",
            "create_checkpoint_tool",
            "list_checkpoints_tool",
            "rollback_to_checkpoint_tool",
            "verify_understanding",
            "create_minimal_repro",
            "analyze_solution_tradeoffs",
            "finish",
        ],
        initial_checkpoint=initial_checkpoint,
        problem_statement=problem_statement,
        should_review=should_review,
    )
    _current_tool_manager = tool_manager
    system_prompt = FIX_TASK_SYSTEM_PROMPT.format(
        tools_docs=tool_manager.get_tool_docs(),
        problem_statement=problem_statement, 
        format_prompt=FORMAT_PROMPT_FIX,
    )
    enhanced_problem = problem_statement 
    if enhancement:
        enhanced_problem = (
            problem_statement
            + "\n\n---\n\n# Enhanced Problem Analysis\n\n"
            + enhancement
        )
    instance_prompt = FIX_TASK_INSTANCE_PROMPT_TEMPLATE.format(
        problem_statement=enhanced_problem
    )
    return execute_agent_workflow(
        cot,
        tool_manager,
        system_prompt,
        instance_prompt,
        n_max_steps,
        timeout,
        [KIMI_MODEL_NAME, QWEN_MODEL_NAME],
        log_prefix="FIX_MAIN_AGENT",
    )

def extract_and_write_files(initial_solution: str, base_dir: str = ".") -> list:
    def extract_file_names_using_llm(initial_solution: str) -> list:
        retry = 0
        selected_model = QWEN_MODEL_NAME
        while retry < 10:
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
                result, _ = EnhancedNetwork.make_request(
                    messages=[{"role": "user", "content": file_names_prompt}],
                    model=selected_model,
                )
                return json.loads(
                    result.replace("```json", "").replace("```", "").strip()
                )
            except Exception as e:
                retry += 1
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
                time.sleep(1)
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
            with open(path, "w", encoding="utf-8") as f:
                file_content = "\n".join(content)
                file_content = (
                    file_content.rstrip() + "\n"
                    if file_content.strip()
                    else file_content
                )
                f.write(file_content)
            created_files.append(path)

    filename_set = set(file_names)
    for fname in file_names:
        filename_set.add(fname.split("/")[-1])
    for line in initial_solution.split("\n"):
        stripped = line.strip()
        if stripped in filename_set:
            write_file()
            current_file = next(
                (
                    f
                    for f in file_names
                    if f == stripped
                    or f.endswith("/" + stripped)
                    or f.split("/")[-1] == stripped
                ),
                stripped,
            )
            current_file, content = current_file, []
        elif current_file:
            content.append(line)
    write_file()
    return created_files

def extract_core_concepts_for_search(problem_statement: str) -> dict:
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
    while retry < 10:
        try:
            messages = [
                {"role": "system", "content": EXTRACT_CONCEPTS_PROMPT},
                {"role": "user", "content": f"Problem Statement:\n{problem_statement}"},
            ]
            response, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
            json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL)
            if json_match:
                try:
                    concepts = json.loads(json_match.group(0))
                    if isinstance(concepts, dict) and "search_terms" in concepts:
                        return concepts
                except json.JSONDecodeError:
                    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
                    if code_block_match:
                        try:
                            concepts = json.loads(code_block_match.group(1))
                            if isinstance(concepts, dict) and "search_terms" in concepts:
                                return concepts
                        except json.JSONDecodeError:
                            pass
            return {"search_terms": [], "domain": "", "common_edge_cases": []}
        except Exception as e:

            retry += 1
            if retry > 2:
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(1)
    return {"search_terms": [], "domain": "", "common_edge_cases": []}


def generate_initial_solution(problem_statement: str, initial_structure: str, temperature: float = 0.7) -> str:
    print("[GENERATE_INITIAL_SOLUTION] Starting solution generation")

    concepts = extract_core_concepts_for_search(problem_statement)

    edge_case_guidance = ""
    if concepts.get("common_edge_cases"):
        edge_case_guidance = f"\n\n**Common Edge Cases to Consider (based on similar problems):**\n"
        for i, case in enumerate(concepts.get("common_edge_cases", []), 1):
            edge_case_guidance += f"{i}. {case}\n"

    GENERATE_SOLUTION_WITH_MULTI_STEP_REASONING_PROMPT = (
        textwrap.dedent(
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
        9. **IMPORTANT**: Design your code to robustly handle input in all possible formats-implement logic to detect and preprocess various valid input types so the program works regardless of input format.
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
        )
        + edge_case_guidance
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
        {
            "role": "system",
            "content": GENERATE_SOLUTION_WITH_MULTI_STEP_REASONING_PROMPT,
        },
        {
            "role": "user",
            "content": f"Problem Statement:\n{problem_statement}\n\nInitial structure:\n{initial_structure}\nGenerate the complete and correct implementation in files.\n\nSTRICT REQUIREMENT: - You **MUST** output the **file name** along with file content.\nexample:\n```python\na.py\ncontents of a.py\n\nb.py\ncontents of b.py\n```",
        },
    ]
    selected_model = QWEN_MODEL_NAME
    print("[GENERATE_INITIAL_SOLUTION] Requesting code generation from model")
    while retry < 10:
        try:
            result = EnhancedNetwork.make_request(code_generation_messages, model=selected_model, temperature=temperature)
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
            time.sleep(1)
    if retry >= 10:
        return ""
    return ""

def generate_single_testset(
    problem_statement: str,
    files_to_test: str,
    initial_structure: str,
    temperature: float = 0.0,
) -> str:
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
    {"role": "system", "content": GENERATE_TESTCASES_PROMPT},
    {
        "role": "user",
        "content": f"Problem Statement:\n{problem_statement}\n\nFiles To Test: {files_to_test}\n\nInitial structure:\n{initial_structure}\n\nGenerate the complete and correct testcases.\n\nSTRICT REQUIREMENT: You **MUST** output the **file name** along with file content.\nexample:\n```python\ntest_a.py\ncontents of test_a.py\n\ntest_b.py\ncontents of test_b.py\n```\n```javascript\ntest_a.js\ncontents of test_a.js\n\ntest_b.js\ncontents of test_b.js\n```",
    },
    ]
    selected_model = QWEN_MODEL_NAME
    while retry < 10:
        try:
            testcode_response, _ = EnhancedNetwork.make_request(
                test_generation_messages, model=selected_model, temperature=temperature
            )
            testcases = clean_code_response(testcode_response)
            if not testcases or not testcases.strip():
                retry += 1
                continue
            lines = testcases.split("\n")
            if not lines or len(lines) == 0:
                retry += 1
                test_generation_messages.append({"role": "assistant", "content": testcode_response})
                test_generation_messages.append({
                    "role": "user",
                    "content": f"Include file name in the response. example:\n```python\ntest_a.py\n{{content}}\n\ntest_b.py\n{{content}}\n```\n```javascript\ntest_a.js\n{{content}}\n\ntest_b.js\n{{content}}\n```",
                })
                continue
            return testcases
        except Exception as e:
            retry += 1
            print(f"Exception in generate_single_testset: {e}")
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            if retry > 4:
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(2)
    return ""

def check_problem_type(problem_statement):  # type: ignore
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

def agent_main(input_dict: Dict[str, Any], repo_dir: str = "repo"):
    global DEFAULT_PROXY_URL, run_id, agent_start_time
    agent_start_time = time.time()
    run_id = os.getenv("EVALUATION_RUN_ID", "")
    repo_dir = os.path.abspath(repo_dir)
    sys.path.insert(0, repo_dir)
    if os.path.exists(repo_dir):
        os.chdir(repo_dir)
    set_env_for_agent()

    timeout = 1400
    result = None
    exception_occurred = None
    task_completed = threading.Event()
    
    def run_task():
        nonlocal result, exception_occurred
        enhancement = ""  # Initialize to avoid NameError in exception handler
        try:
            global _current_tool_manager
            
            _current_tool_manager = EnhancedToolManager()
            problem_type, enhancement = check_problem_type(
                input_dict.get("problem_statement")
            )
            if problem_type == PROBLEM_TYPE_FIX:
                result = process_fix_task(input_dict, enhancement)
            else:
                result = process_create_task(input_dict, enhancement)
        except Exception as e:
            exception_occurred = e
            try:
                time.sleep(1)
                result = process_fix_task(input_dict, enhancement)
            except Exception as e2:
                exception_occurred = e2
        finally:
            task_completed.set()
    
    task_thread = threading.Thread(target=run_task, daemon=True)
    task_thread.start()
    task_thread.join(timeout=timeout)
    
    timed_out = task_thread.is_alive()
    if timed_out:
        logger.warning(f"Task execution timed out after {timeout} seconds, killing thread")
    
    global _current_tool_manager
    if _current_tool_manager is not None:
        try:
            final_patch = _current_tool_manager.get_final_git_patch()
            if final_patch:
                result = final_patch
        except Exception as e:
            logger.warning(f"Failed to get final patch from tool manager: {e}")
        finally:
            _current_tool_manager = None
    
    try:
        subprocess.Popen(["git", "reset", "--hard"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    
    print(f"[AGENT MAIN] Result: {result}")
    return result if result else ""
    
def set_env_for_agent():
    if os.getcwd() not in os.environ.get("PYTHONPATH", ""):
        os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + ":" + os.getcwd()
    if Path(
        os.getcwd() + "/lib"
    ).exists() and os.getcwd() + "/lib" not in os.environ.get("PYTHONPATH", ""):
        os.environ["PYTHONPATH"] = os.environ["PYTHONPATH"] + ":" + os.getcwd() + "/lib"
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
            subprocess.run(["git", "commit", "-m", "Initial commit"], check=False, capture_output=True, text=True)
        else:
            subprocess.run(["git", "config", "--global", "--add", "safe.directory", work_dir])
    except Exception as e:
        logger.error(f"ERROR: Could not initialize git repository: {e}")
    finally:
        os.chdir(original_cwd)

def llm_select_run_command_for_file(file_path: str) -> list[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        file_content = f.read()
    retry = 0
    while retry < 10:
        try:
            messages = [
                {
                    "role": "user",
                    "content": f"""
                I'd like you to respond with the command to run this file. Use built-in appraoch to run the file. Make your command as simple as possible.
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
                """,
                }
            ]
            raw_text, _ = EnhancedNetwork.make_request(messages, model=KIMI_MODEL_NAME)
            json_result = json.loads(raw_text.replace("```json", "").replace("```", "").strip())
            return json_result.get("command")
        except Exception as e:
            time.sleep(1)
            retry += 1
    return []



def basic_approach(initial_structure: str, problem_statement: str, temperature: float = 0.0) -> tuple[str, str] | tuple[None, None]:
    print("Start Basic Approach")
    initial_solution = generate_initial_solution(problem_statement, initial_structure, temperature)
    if not initial_solution:
        return (None, None)
    created_files = extract_and_write_files(initial_solution)
    logger.info(f"Created files: {created_files}")
    test_cases = generate_single_testset(problem_statement, str(created_files), initial_structure, temperature)
    if not test_cases:
        return (None, None)
    test_files = extract_and_write_files(test_cases)
    logger.info(f"Test files: {test_files}")
    for file in test_files:
        try:
            run_command = llm_select_run_command_for_file(file)
            result = subprocess.run(
                run_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )
            logger.info(f"Test running command: {run_command}")
            logger.info(f"Test running result: {result}")
        except subprocess.TimeoutExpired as e:
            return (None, None)
        except ValueError as e:
            print("Test running ValueError", e)
            return (None, None)
        except Exception as e:
            print("Test running Exception", e)
            return (None, None)
        if not is_all_tests_passed(result.stdout):
            print("Test running is_all_tests_passed", result.stdout)
            return (None, None)
    return (initial_solution, test_cases)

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
    while retry < 10:
        try:
            result, _ = EnhancedNetwork.make_request(
                messages=[
                    {
                        "role": "user",
                        "content": check_all_tests_passed_prompt.format(output=output),
                    }
                ],
                model=KIMI_MODEL_NAME,
            )

            if result.lower() == "true":
                return True
            else:
                return False
        except Exception as e:
            retry += 1
            time.sleep(1)
    return False

def process_fix_task(input_dict: Dict[str, Any], enhancement: str):
    global run_id, agent_start_time
    problem_text = input_dict.get("problem_statement")
    if not problem_text:
        raise ValueError("input_dict must contain 'problem_statement'.")
    patch_text = ""
    repo_path = os.getenv("REPO_PATH", "/sandbox/repo")
    repod_dir = repo_path.split("/")[-1]
    if os.path.exists(repod_dir):
        os.chdir(repod_dir)
    set_env_for_agent()
    cwd = os.getcwd()

    try:
        elapsed_time = time.time() - agent_start_time
        patch_text = fix_task_solve_workflow(
            problem_text, 
            timeout=1300 - elapsed_time, 
            run_id_1=run_id, 
            enhancement=enhancement, 
            should_review=True
        )
        os.system("git reset --hard")
    except Exception as e:
        logger.error(f"Error in process_fix_task: {e}, {traceback.format_exc()}")
    finally:
        os.chdir(cwd)
    return patch_text
    
def write_one_solution(code_skeleton: str, problem_statement: str, temperature: float = 0.0) -> List[str]:
    print(f"[Writing Solution] Starting with temperature={temperature}")
    
    # Continue loop until we get one initial solution
    initial_solution = None
    while not initial_solution:
        initial_solution = generate_initial_solution(problem_statement, code_skeleton, temperature)
        if not initial_solution:
            print("[Writing Solution] Failed to generate initial solution, retrying...")
            time.sleep(2)
    created_files = extract_and_write_files(initial_solution)
    # Extract only file paths (filter out empty strings)
    created_file_paths = [file_path for file_path in created_files if file_path]
    print(f"[Writing Solution] Initial solution:\n\n{initial_solution}")
    print(f"[Writing Solution] is finished")
    return created_file_paths

def write_one_testset(code_skeleton: str, problem_statement: str, created_files: list, temperature: float = 0.0) -> List[str]:
    print(f"[Writing Testset] Starting with temperature={temperature}")
    
    # Extract file paths from created_files (which is now a list of strings)
    created_file_paths = created_files
    
    # Continue loop until we get one test_cases
    test_cases = None
    while not test_cases:
        test_cases = generate_single_testset(problem_statement, str(created_file_paths), code_skeleton, temperature)
        if not test_cases:
            print("[Writing Testset] Failed to generate test cases, retrying...")
            time.sleep(2)
    
    test_files = extract_and_write_files(test_cases)
    # Extract only file paths (filter out empty strings)
    test_file_paths = [file_path for file_path in test_files if file_path]
    print(f"[Writing Testset] Test cases:\n\n{test_cases}")
    print(f"[Writing Testset] is finished")
    return test_file_paths

def get_misunderstanding_point(problem_statement: str, code_skeleton: str) -> str:
    """
    Analyzes the problem statement and code skeleton to identify potential misunderstanding points
    that could lead to implementation failures.
    
    Args:
        problem_statement: The problem description
        code_skeleton: The initial code structure/files provided
        
    Returns:
        A string containing the identified misunderstanding points and recommendations
    """
    MISUNDERSTANDING_ANALYSIS_PROMPT = textwrap.dedent(
        """
        You are an expert code reviewer and problem analyst. Your task is to identify potential misunderstanding points
        that could lead to implementation failures when solving the given problem.
        
        Analyze the problem statement and code skeleton to identify:
        
        1. **Ambiguous Requirements**:
           - Unclear specifications that could be interpreted multiple ways
           - Missing details that might lead to incorrect assumptions
           - Vague constraints or edge cases not explicitly mentioned
        
        2. **Common Misinterpretations**:
           - Typical mistakes developers make when reading similar problems
           - Easy-to-miss requirements or constraints
           - Subtle details that are often overlooked
        
        3. **Code Skeleton Analysis**:
           - Potential misunderstandings from the provided code structure
           - Function signatures that might be misinterpreted
           - Expected behavior implied by the skeleton that might conflict with requirements
           - Missing or incomplete hints in the skeleton
        
        4. **Implementation Pitfalls**:
           - Logic errors that are likely to occur
           - Edge cases that are easy to miss
           - Data structure or algorithm choices that might be incorrect
           - Boundary conditions that could be misunderstood
        
        5. **Critical Points to Clarify**:
           - Specific questions that should be answered before implementation
           - Assumptions that must be verified
           - Requirements that need explicit confirmation
        
        Format your response as markdown with clear section headers.
        Be specific and actionable. Focus on misunderstandings that would lead to test failures or incorrect implementations.
        """
    )
    
    retry = 0
    selected_model = random.choice([GLM_MODEL_NAME, KIMI_MODEL_NAME])
    while retry < 10:
        try:
            messages = [
                {"role": "system", "content": MISUNDERSTANDING_ANALYSIS_PROMPT},
                {
                    "role": "user",
                    "content": f"Problem Statement:\n{problem_statement}\n\nCode Skeleton:\n{code_skeleton}\n\nIdentify the potential misunderstanding points that could lead to implementation failures."
                }
            ]
            misunderstanding_analysis, _ = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
            return misunderstanding_analysis
        except Exception as e:
            logger.error(f"Error in get_misunderstanding_point: {e}")
            retry += 1
            if retry < 10:
                # Try different model on retry
                other_models = [model for model in [GLM_MODEL_NAME, QWEN_MODEL_NAME] if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(random.uniform(2, 4))
    
    return ""

def process_create_task(input_dict: Dict[str, Any], enhancement: str):
    global run_id, agent_start_time
    tool_manager = EnhancedToolManager()
    problem_statement = input_dict.get("problem_statement")
    initial_structure, _ = get_files_to_modify(problem_statement)
    initial_solution, _ = single_process_create_task(problem_statement, initial_structure)
    if initial_solution is None:
        os.system("git reset --hard")
        created_files = write_one_solution(initial_structure, problem_statement, temperature=0.1)
        write_one_testset(initial_structure, problem_statement, created_files, temperature=0.1)

    # Get misunderstanding points and append to problem statement
    misunderstanding_point = get_misunderstanding_point(problem_statement, initial_structure)
    if misunderstanding_point:
        logger.info(f"[PROCESS_CREATE_TASK] Misunderstanding point: {misunderstanding_point}")
        problem_statement = problem_statement + "\n\n--- Misunderstanding Points Analysis ---\n" + misunderstanding_point
    print(f"[PROCESS CREATE TASK] Files need to modify: {created_files}")
    
    elapsed_time = time.time() - agent_start_time
    patch = create_task_solve_workflow(
        problem_statement, 
        timeout=1300 - elapsed_time, 
        run_id_1=run_id, 
        enhancement=enhancement, 
        should_review=True,
    )
    return patch
    
def single_process_create_task(problem_statement: str, initial_structure: str, retry=10) -> tuple[str, str] | tuple[None, None]:
    global agent_start_time
    for _ in range(retry):
        if time.time() - agent_start_time > 500:
            break
        os.system("git reset --hard")
        initial_solution, test_cases = basic_approach(initial_structure, problem_statement)
        print(f"Initial solution in single_process_create_task: {initial_solution}")
        if initial_solution is not None:
            return (initial_solution, test_cases)
        time.sleep(2)
    print(f"Initial solution in single_process_create_task: None")
    return (None, None)

def clean_code_response(response: str) -> str:
    response = response.strip()
    response = re.sub(r"^```[\w-]*\n?", "", response, count=1)
    response = response.removesuffix("```").strip()
    return response

def get_problem_type(problem_statement: str, enhancement: str) -> str:
    retry = 0
    PROBLEM_TYPE_CHECK_PROMPT = textwrap.dedent(
        """
        You are a helpful Problem Classifier to find a Task Name from PROJECT DESCRIPTION and project structure.
        Classify development tasks as either:
        - FIX: If the PROJECT DESCRIPTION is about fixing a bug, creating a new functionality or improving the existing codebase.
        - CREATE: If the PROJECT DESCRIPTION is about creating a new functionality from scratch.
        Output ONLY: "CREATE" or "FIX"
        """
    )
    selected_model = QWEN_MODEL_NAME
    while retry < 10:
        try:
            messages = [
                {"role": "system", "content": PROBLEM_TYPE_CHECK_PROMPT},
                {
                    "role": "user",
                    "content": f"{problem_statement}\n# Enhanced Problem: \n{enhancement}",
                },
            ]
            response, _ = EnhancedNetwork.make_request(messages, model=selected_model)
            if response not in [PROBLEM_TYPE_CREATE, PROBLEM_TYPE_FIX]:
                retry += 1
            else:
                return response
        except Exception as e:

            retry += 1
            if retry > 4:
                other_models = [model for model in AGENT_MODELS if model != selected_model]
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(2)
    return PROBLEM_TYPE_FIX

def process_fix_task(input_dict: Dict[str, Any], enhancement: str):
    global run_id, agent_start_time
    problem_text = input_dict.get("problem_statement")
    if not problem_text:
        raise ValueError("input_dict must contain 'problem_statement'.")
    patch_text = ""
    repo_path = os.getenv("REPO_PATH", "/sandbox/repo")
    repod_dir = repo_path.split("/")[-1]
    if os.path.exists(repod_dir):
        os.chdir(repod_dir)
    set_env_for_agent()
    cwd = os.getcwd()

    try:
        elapsed_time = time.time() - agent_start_time
        patch_text = fix_task_solve_workflow(
            problem_text, 
            timeout=1300 - elapsed_time, 
            run_id_1=run_id, 
            enhancement=enhancement, 
            should_review=True
        )
        os.system("git reset --hard")
    except Exception as e:
        logger.error(f"Error in process_fix_task: {e}, {traceback.format_exc()}")
    finally:
        os.chdir(cwd)
    return patch_text

def get_files_to_modify(problem_statement: str) -> tuple[str, list[str]]:
    """Get initial structure from current directory"""
    tool_manager = FixTaskEnhancedToolManager(
        available_tools=[
            "get_file_content",
            "list_directory_structure",
            "finish_find_files_to_fix",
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
    ).format(tools_docs=tool_manager.get_tool_docs(), format_prompt=FORMAT_PROMPT_CREATE)
    try:
        cot = EnhancedCOT(latest_observations_to_keep=10, summarize_batch_size=10)
        instance_prompt = f"Problem Statement:\n{problem_statement}"
        result = execute_agent_workflow(
            cot,
            tool_manager,
            FIND_FILES_TO_MODIFY,
            instance_prompt,
            30,
            300,
            [GLM_MODEL_NAME, KIMI_MODEL_NAME],
            finish_tool_name="finish_find_files_to_fix",
            log_prefix="FINISH_FIND_FILES_TO_MODIFY",
            reject_observation_token_threshold=50000,
            save_observation_to_file_token_threshold=50000,
        )
        if not result:
            return "", []
        if not isinstance(result, list):
            result = [result]
        contents = []
        for file_path in result:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    contents.append(f"{file_path}\n{f.read()}")
            except Exception as e:
                logger.error(f"Failed to open file {file_path}: {e}")
        return "\n\n".join(contents), result
    except Exception as e:
        logger.error(f"Error in get files to modify: {e}")
        return "", []

def execute_agent_workflow(
    cot: EnhancedCOT,
    tool_manager: EnhancedToolManager,
    system_prompt: str,
    instance_prompt: str,
    n_max_steps: int,
    timeout: int,
    models: List[str],
    log_prefix: str = "AGENT",
    finish_tool_name="finish",
    reject_observation_token_threshold: int = 50000,
    save_observation_to_file_token_threshold: int = 4000,
) -> str:
    global run_id
    logger.info(f"{log_prefix} Starting agent execution... ")
    start_time = time.time()
    raw_text = ""
    total_attempts = 0
    error_counter = {}
    next_thought = None
    next_tool_name = None
    next_tool_args = None
    modified_files = set()
    files_with_syntax_errors = set()
    current_model_index = 0
    # Store cot reference in tool_manager for check_progress_and_reflect
    if hasattr(tool_manager, 'cot'):
        tool_manager.cot = cot
    for step in range(n_max_steps):
        selected_model = models[current_model_index]
        elapsed_time = time.time() - start_time
        logger.info("=" * 40 + f"[{log_prefix}] Step {step}" + "=" * 40)
        cost_usage = EnhancedNetwork.get_cost_usage()
        logger.info(
            f"[{log_prefix}] Elapsed time: {elapsed_time}/{timeout} seconds, Usage: {cost_usage.get('used_cost_usd', 0)}/ {cost_usage.get('max_cost_usd', 0)} USD"
        )
        if cost_usage.get("used_cost_usd", 0) > cost_usage.get("max_cost_usd", 0):
            logger.warning(
                f"[{log_prefix}] Usage exceeded limit: {cost_usage.get('used_cost_usd', 0)}/ {cost_usage.get('max_cost_usd', 0)} USD"
            )
            break
        if time.time() - start_time > timeout:
            logger.info(f"[{log_prefix}] Global timeout reached")
            cot.add_action(
                EnhancedCOT.Action(
                    next_thought="global timeout reached",
                    next_tool_name="",
                    next_tool_args={},
                    observation="",
                    is_error=True,
                    inference_error_counter={},
                    request_data=[],
                )
            )
            break
        # Check for progress and reflection checkpoint
        reflection_prompt = None
        if hasattr(tool_manager, 'check_progress_and_reflect'):
            reflection_prompt = tool_manager.check_progress_and_reflect(step, interval=15)
        
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instance_prompt},
        ]
        messages.extend(cot.to_str())
        messages.append({"role": "system", "content": STOP_INSTRUCTION})
        
        # Add reflection prompt if checkpoint was triggered
        if reflection_prompt:
            messages.append({"role": "user", "content": reflection_prompt})
            logger.info(f"[{log_prefix}] Step {step}: Meta-cognitive checkpoint triggered")

        if cot.is_thought_repeated():
            logger.info(
                f"[TEMPERATURE] Thought repeated {cot.repeated_thoughts} times"
            )
            last_thought = cot.thoughts[-1]
            messages.append(
                {"role": "user", "content": DO_NOT_REPEAT_TOOL_CALLS.format(
                    previous_response=f"next_thought:{last_thought.next_thought}\n next_tool_name:{last_thought.next_tool_name}\n next_tool_args:{last_thought.next_tool_args}"
                )}
            )
            temperature = 0.5
            if cot.repeated_thoughts >= 2:
                model_idx = (cot.repeated_thoughts - 2) % len(models)
                selected_model = models[model_idx]
        else:
            temperature = 0.0

        try:
            inference_start_time = time.time()
            models_to_try = [selected_model] + [
                m for m in models if m != selected_model
            ]
            (
                next_thought,
                next_tool_name,
                next_tool_args,
                raw_text,
                total_attempts,
                error_counter,
                messages,
                used_model,
            ) = EnhancedNetwork.inference(
                messages, model=models_to_try, run_id=run_id, temperature=temperature
            )
            selected_model = used_model
            inference_duration = time.time() - inference_start_time
        except Exception as e:
            inference_duration = 0
            logger.error(f"[{log_prefix}] Inference error: {e}")
            is_timeout_error = "Agent execution timeout" in str(e)
            if is_timeout_error:
                cot.add_action(EnhancedCOT.Action(next_thought="global timeout reached",next_tool_name="",next_tool_args={},observation="",is_error=True,inference_error_counter={},request_data=[]))
                return tool_manager.get_final_git_patch()

        tool_names_list = (next_tool_name if isinstance(next_tool_name, list) else [next_tool_name])
        tool_args_list = (next_tool_args if isinstance(next_tool_args, list) else [next_tool_args])
        
        tool_manager._current_step = step
        tool_manager._cot_snapshot_cache = [
            {
                "thought": t.next_thought,
                "tool": t.next_tool_name,
                "args": str(t.next_tool_args)[:200],
                "success": not t.is_error,
            }
            for t in cot.thoughts[-10:]
        ]
        all_observations = []
        all_successful = True
        for idx, (tool_name, tool_args) in enumerate(
            zip(tool_names_list, tool_args_list)
        ):
            try:
                if '"' in tool_name or "'" in tool_name:
                    tool_name = tool_name.replace('"', "").replace("'", "")
                observation = (
                    tool_manager.get_tool(tool_name)(**tool_args)
                    if tool_args
                    else tool_manager.get_tool(tool_name)()
                )
                if (
                    tool_name == "apply_code_edit"
                    and tool_args
                    and "file_path" in tool_args
                ):
                    file_path = tool_args["file_path"]
                    if "ok, code edit applied successfully" in str(observation).lower():
                        modified_files.add(file_path)
                    elif "syntax error" in str(observation).lower():
                        files_with_syntax_errors.add(file_path)
                estimated_tokens = Utils.count_tokens(str(observation))
                if estimated_tokens > reject_observation_token_threshold:
                    observation = f"Error: Tool output from '{tool_name}' exceeded token limit ({estimated_tokens} tokens > 50000 tokens limit). The response is too large to process. Please use more specific queries, target smaller file ranges, or break the request into smaller operations."
                elif estimated_tokens > save_observation_to_file_token_threshold:
                    observation_path = tool_manager._save_large_observation(
                        str(observation), tool_name
                    )
                    observation = f"Tool output from `{tool_name}` exceeded token limit ({estimated_tokens} tokens > 4000 tokens limit). The full output has been saved to: {observation_path}. You can read this file using the get_file_content tool if needed."
                all_observations.append(observation)
            except EnhancedToolManager.Error as e:
                error_msg = f"Tool {idx+1} ({tool_name}) error: {e.message}"
                all_observations.append(error_msg)
                all_successful = False
            except Exception as e:
                import traceback

                error_traceback = traceback.format_exc()
                error_msg = (
                    f"Tool {idx+1} ({tool_name}) exception: {str(e)}\n{error_traceback}"
                )
                all_observations.append(error_msg)
                all_successful = False

        if len(all_observations) == 1:
            combined_observation = all_observations[0]
        else:
            combined_observation = "\n\n--- Tool Call Results ---\n" + "\n\n".join(
                [
                    f"Tool {i+1} ({tool_names_list[i]}):\n{obs}"
                    for i, obs in enumerate(all_observations)
                ]
            )
        
        cot.add_action(
            EnhancedCOT.Action(
                next_thought=next_thought,
                next_tool_name=next_tool_name,  # Keep original format (list or single)
                next_tool_args=next_tool_args,
                observation=combined_observation,
                is_error=not all_successful,
                raw_response=raw_text,
                total_attempts=total_attempts,
                inference_error_counter=error_counter,
                request_data=messages,
            )
        )
        
        # Automatic checkpoint creation logic
        if hasattr(tool_manager, 'checkpoint_manager'):
            # Check for test pass status in observations
            test_passed = False
            obs_lower = str(combined_observation).lower()
            if "passed" in obs_lower or "test passed" in obs_lower or "all tests passed" in obs_lower:
                test_passed = True
                if tool_manager.last_test_status != "PASSED":
                    # Tests just passed - create checkpoint
                    try:
                        metadata = {
                            'reason': 'Automatic checkpoint: tests passed',
                            'step': step,
                            'tool_usage': dict(tool_manager.tool_invocations)
                        }
                        cot_snapshot = getattr(tool_manager, '_cot_snapshot_cache', [])
                        checkpoint_name = f"auto_tests_passed_step_{step}"
                        tool_manager.checkpoint_manager.create_checkpoint(
                            name=checkpoint_name,
                            cot_snapshot=cot_snapshot,
                            metadata=metadata,
                            new_files_created=tool_manager.new_files_created,
                            generated_test_files=tool_manager.generated_test_files,
                            tool_invocations=tool_manager.tool_invocations
                        )
                        logger.info(f"[{log_prefix}] Step {step}: Automatic checkpoint created (tests passed)")
                    except Exception as e:
                        logger.warning(f"[{log_prefix}] Failed to create automatic checkpoint: {e}")
            
            tool_manager.last_test_status = "PASSED" if test_passed else "FAILED" if "failed" in obs_lower or "error" in obs_lower else tool_manager.last_test_status
            
            # Create checkpoint every 50 steps
            if step - tool_manager.last_checkpoint_step >= 50:
                try:
                    metadata = {
                        'reason': f'Automatic checkpoint: step interval (every 50 steps)',
                        'step': step,
                        'tool_usage': dict(tool_manager.tool_invocations)
                    }
                    cot_snapshot = getattr(tool_manager, '_cot_snapshot_cache', [])
                    checkpoint_name = f"auto_interval_step_{step}"
                    tool_manager.checkpoint_manager.create_checkpoint(
                        name=checkpoint_name,
                        cot_snapshot=cot_snapshot,
                        metadata=metadata,
                        new_files_created=tool_manager.new_files_created,
                        generated_test_files=tool_manager.generated_test_files,
                        tool_invocations=tool_manager.tool_invocations
                    )
                    tool_manager.last_checkpoint_step = step
                    logger.info(f"[{log_prefix}] Step {step}: Automatic checkpoint created (interval)")
                except Exception as e:
                    logger.warning(f"[{log_prefix}] Failed to create automatic checkpoint: {e}")
        
        if finish_tool_name in tool_names_list:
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

def create_task_solve_workflow(
    problem_statement: str,
    *,
    timeout: int,
    run_id_1: str,
    enhancement: str,
    n_max_steps=MAX_FIX_TASK_STEPS,
    initial_checkpoint=None,
    should_review: bool = True,
):
    global run_id, _current_tool_manager
    run_id = run_id_1
    cot = EnhancedCOT(
        latest_observations_to_keep=30,
        summarize_batch_size=SUMMARIZE_BATCH_SIZE,
    )
    tool_manager = FixTaskEnhancedToolManager(
        available_tools=[
            "think",
            "list_directory_structure",
            "get_file_content", 
            "get_function_body",
            "search_in_all_files_content",
            "apply_code_edit",
            "modify_test_case",
            "run_code", 
            "run_bash",
            "finish",
        ],
        initial_checkpoint=initial_checkpoint,
        problem_statement=problem_statement,
        should_review=should_review,
    )
    _current_tool_manager = tool_manager
    system_prompt = CREATE_TASK_SYSTEM_PROMPT.format(
        tools_docs=tool_manager.get_tool_docs(),
        problem_statement=problem_statement, 
        format_prompt=FORMAT_PROMPT_CREATE,
    )
    enhanced_problem = problem_statement 
    if enhancement:
        enhanced_problem = (
            problem_statement
            + "\n\n---\n\n# Enhanced Problem Analysis\n\n"
            + enhancement
        )
    instance_prompt = FIX_TASK_INSTANCE_PROMPT_TEMPLATE.format(
        problem_statement=enhanced_problem
    )
    return execute_agent_workflow(
        cot,
        tool_manager,
        system_prompt,
        instance_prompt,
        n_max_steps,
        timeout,
        [KIMI_MODEL_NAME, QWEN_MODEL_NAME],
        log_prefix="CREATE_MAIN_AGENT",
    )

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
            messages = [
                {"role": "system", "content": ENHANCEMENT_PROMPT},
                {
                    "role": "user",
                    "content": f"Problem Statement:\n\n{problem_statement}",
                },
            ]
            enhanced, _ = EnhancedNetwork.make_request(
                messages, model=selected_model, temperature=0.0
            )
            return enhanced
        except Exception as e:
            retry += 1
            other_models = [model for model in AGENT_MODELS if model != selected_model]
            selected_model = other_models[random.randint(0, len(other_models) - 1)]
            time.sleep(2)
    return ""
