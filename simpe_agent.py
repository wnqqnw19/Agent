from __future__ import annotations
import json
import os
import requests
import subprocess
import sys
import textwrap
import time
from typing import Any, Dict, List
from json import JSONDecodeError
import re
import inspect
import logging
from uuid import uuid4

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
DEFAULT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "2000"))
CREATE_TASK_MODEL = "moonshotai/Kimi-K2-Instruct"
FIX_TASK_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"
MAX_STEPS = 100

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

# ============================================================================
# PROMPTS
# ============================================================================

FORMAT_PROMPT = textwrap.dedent("""
## Response Format Requirements

CRITICAL: You must respond with EXACTLY three fields in this exact order and format. Any deviation will cause parsing errors.

### Required Format:
next_thought: [Your detailed reasoning about what to do next]
next_tool_name: [The exact tool name: bash, think, finish or str_replace_edit]
next_tool_args: [Valid JSON object with tool parameters]

### Field Descriptions:
1. next_thought: Explain your reasoning, what you plan to do, and why. This should be a clear, detailed explanation.
2. next_tool_name: Must be exactly one of: bash, think, finish or str_replace_edit  (no quotes, no extra spaces)
3. next_tool_args: Must be valid JSON. For bash, use {"command": "your command"}. For think, use {"thought": "your thought"}. For str_replace_edit, use {"file_path": "...", "old_str": "...", "new_str": "..."}. For finish, use {} or {"summary": "..."}.

### Example Response:
next_thought: I need to check if the file exists first before attempting to read it. Let me use the bash command to list files in the current directory.
next_tool_name: bash
next_tool_args: {"command": "ls -la abcd.{file extension}"}

### Important Rules:
- Use the exact field names: next_thought:, next_tool_name:, next_tool_args:
- Do NOT include quotes around field names
- Do NOT include markdown code blocks around next_tool_args JSON
- Do NOT generate "observation:" - it will be provided by the system
- The JSON in next_tool_args must be valid and properly formatted
- All three fields are REQUIRED - missing any field will cause an error
""")

PROBLEM_TYPE_CHECK_PROMPT = textwrap.dedent(
'''
You are the problem type checker that will categories problem type into:

1. CREATE: main goal is to implement new functionality that does not exist yet.
2. FIX: main goal is to correct an existing bug, failing test, wrong behavior, or error.

Only respond with the "FIX" or "CREATE".
'''
)

STOP_INSTRUCTION = textwrap.dedent("""
# 🎨 
DO NOT generate `observation:` in your response. It will be provided by user for you.
Generate only SINGLE triplet of `next_thought`, `next_tool_name`, `next_tool_args` in your response.
""")

PROMPT_REFINER_INSTRUCTION = textwrap.dedent("""
You are a senior prompt engineer. You will augment the given system prompt with brief, task-specific guidance to improve performance for the specific task description.

Rules:
- Return ONLY additional guidance to PREPEND to the system prompt. Do NOT echo the original prompt.
- Keep it detailed. Be specific to the task at hand.
- Encourage using the most relevant tools and focusing on high-impact steps first.
""")

FIX_TASK_PROMPT = textwrap.dedent("""
You are a Coding Assistant. Your task is to fix issues in the codebase.

## Workflow:
1. Understand the problem statement
2. Locate relevant files using bash commands (find, grep, ls, etc.)
3. Read files to understand the code structure
4. Make targeted edits to fix the issue
5. Test your changes
6. Call finish when done

## Guidelines:
- Use bash commands to explore and test
- Make minimal, precise edits
- Ensure backward compatibility
- Test thoroughly before finishing
- Think through edge cases

You have access to the following tools:
{tools_docs}

{format_prompt}
""")

CREATE_TASK_PROMPT = textwrap.dedent("""
You are a Coding Assistant. Your task is to implement new functionality.

## Workflow:
1. Understand the problem statement and requirements
2. Explore the codebase structure using bash commands
3. Inspect the existing function definitions and use current definitions parts
4. Plan your implementation approach
5. Implement the solution incrementally
6. Test your implementation
7. Call finish when done

## Guidelines:
- Use bash to explore directory structure
- Write clean, well-structured code
- Follow existing code patterns
- Test thoroughly before finishing
- Handle edge cases
- Extract parameters and order again by following fundamental pattern of programming.

You have access to the following tools:
{tools_docs}

{format_prompt}
""")

# ============================================================================
# NETWORK & INFERENCE
# ============================================================================

class Network:
    @classmethod
    def make_request(cls, messages: list, model: str, temperature: float = 0.0) -> str:
        url = f"{DEFAULT_PROXY_URL.rstrip('/')}/api/inference"
        
        request_data = {
            "evaluation_run_id": os.getenv("EVALUATION_RUN_ID", str(uuid4())),
            "messages": messages,
            "temperature": temperature,
            "model": model
        }

        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=request_data, timeout=120, headers=headers)
        response.raise_for_status()
        response_json = response.json()
        return response_json["content"]

    @classmethod
    def is_valid_response(cls, raw_text: str) -> tuple[bool, str]:
        if not raw_text or not raw_text.strip():
            return False, "Empty response"
        if "<|reserved_token_" in raw_text:
            return False, "Reserved token present"
        if not raw_text.strip().endswith("}"):
            return False, "Incomplete response"
        return True, None

    @classmethod
    def parse_response(cls, text_resp: str) -> tuple[str, str, dict, str]:
        """Parse LLM response into thought, tool name, and args."""
        error_msg = None
        text_resp = text_resp.strip().split("observation:")[0].strip()
        
        # Clean up the response
        text_resp = re.sub(r"['\"]*(next_thought)['\"]*([ ]*):", r"next_thought:", text_resp)
        text_resp = re.sub(r"['\"]*(next_tool_name)['\"]*([ ]*):", r"next_tool_name:", text_resp)
        text_resp = re.sub(r"['\"]*(next_tool_args)['\"]*([ ]*):", r"next_tool_args:", text_resp)
        
        # Check if all required fields are present
        if "next_thought:" not in text_resp:
            return None, None, None, "Invalid response: next_thought not found"
        if "next_tool_name:" not in text_resp:
            return None, None, None, "Invalid response: next_tool_name not found"
        if "next_tool_args:" not in text_resp:
            return None, None, None, "Invalid response: next_tool_args not found"
        
        # Extract fields
        try:
            next_thought = text_resp.split("next_thought:")[1].split("next_tool_name:")[0].strip()
            next_tool_name = text_resp.split("next_tool_name:")[1].split("next_tool_args:")[0].strip().strip('"').strip("'")
            next_tool_args_raw = text_resp.split("next_tool_args:")[1].strip()
            
            # Parse args
            next_tool_args_raw = next_tool_args_raw.replace('```json', '').strip('```').strip()
            next_tool_args = json.loads(next_tool_args_raw) if next_tool_args_raw else {}
            
        except (JSONDecodeError, IndexError) as e:
            return None, None, None, f"Error parsing response: {str(e)}"
        
        return next_thought, next_tool_name, next_tool_args, error_msg

    @classmethod
    def inference(cls, messages: List[Dict[str, Any]], model: str, temperature: float = 0.0, max_retries: int = 3) -> tuple:
        """Make inference request with retry logic."""
        for attempt in range(max_retries):
            try:
                raw_text = cls.make_request(messages, model=model, temperature=temperature)
                is_valid, error_msg = cls.is_valid_response(raw_text)
                
                if not is_valid:
                    if attempt < max_retries - 1:
                        logger.warning(f"Invalid response: {error_msg}, retrying...")
                        time.sleep(1)
                        continue
                    else:
                        raise Exception(f"Invalid response: {error_msg}")
                
                next_thought, next_tool_name, next_tool_args, parse_error = cls.parse_response(raw_text)
                
                if parse_error:
                    if attempt < max_retries - 1:
                        logger.warning(f"Parse error: {parse_error}, retrying...")
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append({"role": "user", "content": f"observation: {parse_error}"})
                        time.sleep(1)
                        continue
                    else:
                        raise Exception(parse_error)
                
                return next_thought, next_tool_name, next_tool_args, raw_text
                
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.error(f"Inference error: {e}, retrying...")
                    time.sleep(1)
                    continue
                else:
                    raise
        
        raise Exception("Max retries exceeded")

# ============================================================================
# TOOL MANAGER
# ============================================================================

class ToolManager:
    """Unified tool manager with essential tools only."""
    
    def __init__(self):
        self.TOOL_LIST = {}
        self.checkpoint = ""
        self._register_tools()
    
    def _register_tools(self):
        """Register all available tools."""
        for name, method in inspect.getmembers(self, predicate=inspect.ismethod):
            if hasattr(method, '_is_tool'):
                self.TOOL_LIST[name] = self._create_tool_schema(method)
    
    def _create_tool_schema(self, method) -> dict:
        """Create JSON schema for a tool."""
        doc = inspect.getdoc(method) or ""
        sig = inspect.signature(method)
        
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            if param_name == 'self':
                continue
            
            # Extract parameter description from docstring
            pattern = f"{param_name}:([^\\n]+)"
            match = re.search(pattern, doc)
            param_desc = match.group(1).strip() if match else f"Parameter {param_name}"
            
            # Determine if required
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
            
            # Get type
            annotation = param.annotation
            if annotation != inspect.Parameter.empty:
                type_str = str(annotation)
                if 'str' in type_str:
                    param_type = "string"
                elif 'int' in type_str:
                    param_type = "integer"
                elif 'bool' in type_str:
                    param_type = "boolean"
                else:
                    param_type = "string"
            else:
                param_type = "string"
            
            properties[param_name] = {
                "type": param_type,
                "description": param_desc
            }
        
        # Extract main description (before Arguments:)
        description = doc.split("Arguments:")[0].strip()
        
        return {
            "name": method.__name__,
            "description": description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
    
    def get_tool_docs(self) -> str:
        """Get documentation for all tools."""
        return '\n\n'.join([json.dumps(tool, ensure_ascii=False) for tool in self.TOOL_LIST.values()])
    
    def get_tool(self, tool_name: str):
        """Get a tool by name."""
        if tool_name not in self.TOOL_LIST:
            raise Exception(f"Tool '{tool_name}' not found. Available tools: {', '.join(self.TOOL_LIST.keys())}")
        return getattr(self, tool_name)
    
    # ========================================================================
    # TOOL DEFINITIONS
    # ========================================================================
    
    def bash(self, command: str) -> str:
        """
        Execute bash commands in the terminal. Use this to explore the codebase, run tests, or execute any shell commands.
        """
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=os.getcwd()
            )
            output = ""
            if result.stdout:
                output += f"STDOUT:\n{result.stdout}\n"
            if result.stderr:
                output += f"STDERR:\n{result.stderr}\n"
            if result.returncode != 0:
                output += f"\nCommand exited with code {result.returncode}"
            return output if output else "Command executed successfully with no output."
        except subprocess.TimeoutExpired:
            return "Error: Command timed out after 60 seconds"
        except Exception as e:
            return f"Error executing command: {e}"
    
    bash._is_tool = True
    
    def think(self, thought: str) -> str:
        """
        Use this tool to organize your thoughts, plan your approach, or reason about the problem.
        Arguments:
            thought: your detailed thought process, analysis, or plan
        """
        logger.info(f"[THINK] {thought}")
        return "Thought recorded. Continue with your implementation."
    
    think._is_tool = True
    
    def str_replace_edit(self, file_path: str, old_str: str, new_str: str) -> str:
        """
        Replace text in a file. The old_str must match exactly and appear only once in the file.
        Arguments:
            file_path: path to the file to edit
            old_str: exact text to find and replace (must be unique in the file)
            new_str: text to replace with
        """
        if not os.path.exists(file_path):
            return f"Error: file '{file_path}' does not exist."
        
        if old_str == new_str:
            return "Error: old_str and new_str are identical. No change needed."
        
        try:
            with open(file_path, "r") as f:
                content = f.read()
            
            count = content.count(old_str)
            
            if count == 0:
                return f"Error: old_str not found in '{file_path}'. Please check the file content and provide the exact text to replace."
            elif count > 1:
                return f"Error: old_str found {count} times in '{file_path}'. Please provide a more specific string that appears only once."
            else:
                new_content = content.replace(old_str, new_str, 1)
                
                with open(file_path, "w") as f:
                    f.write(new_content)
                
                return f"Successfully replaced text in '{file_path}'"
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    str_replace_edit._is_tool = True
    
    def finish(self, summary: str = "") -> str:
        """
        Signal that you have completed the task. Call this only when you're confident the work is done and tested.
        Arguments:
            summary: optional summary of what was accomplished
        """
        self.checkpoint = self.get_final_git_patch()
        return "finish"
    
    finish._is_tool = True
    
    # ========================================================================
    # HELPER METHODS
    # ========================================================================
    
    def get_final_git_patch(self) -> str:
        """Generate git patch of all changes."""
        try:
            # Stage modified/untracked files
            subprocess.run(
                ["git", "ls-files", "-m", "-o", "--exclude-standard"],
                capture_output=True, text=True, timeout=30, check=True
            )
            
            # Add all modified and new files
            subprocess.run(
                ["git", "add", "-A"],
                capture_output=False, text=True, timeout=30, check=False
            )
            
            # Generate diff
            diff = subprocess.run(
                ["git", "diff", "--cached", "--no-color"],
                capture_output=True, text=True, timeout=30, check=True
            )
            
            return diff.stdout or ""
        except Exception as e:
            logger.exception("Error generating git patch")
            return f"Error generating git patch: {e}"

# ============================================================================
# CHAIN OF THOUGHT
# ============================================================================

class ChainOfThought:
    """Manages the conversation history and observations."""
    
    class Action:
        def __init__(self, thought: str, tool_name: str, tool_args: dict, observation: str, is_error: bool = False):
            self.thought = thought
            self.tool_name = tool_name
            self.tool_args = tool_args
            self.observation = observation
            self.is_error = is_error
    
    def __init__(self, max_recent_observations: int = 5):
        self.actions: List[ChainOfThought.Action] = []
        self.max_recent_observations = max_recent_observations
    
    def add_action(self, action: Action):
        """Add an action to the history."""
        self.actions.append(action)
    
    def to_messages(self) -> List[Dict[str, Any]]:
        """Convert to message format for LLM."""
        messages = []
        
        for i, action in enumerate(self.actions):
            # Determine if we should include full observation or summary
            if i < len(self.actions) - self.max_recent_observations:
                # Old actions: summarize
                assistant_msg = f"next_thought: {action.thought}\nnext_tool_name: {action.tool_name}\nnext_tool_args: {json.dumps(action.tool_args)}"
                user_msg = f"observation: [output omitted for brevity]"
            else:
                # Recent actions: include full details
                assistant_msg = f"next_thought: {action.thought}\nnext_tool_name: {action.tool_name}\nnext_tool_args: {json.dumps(action.tool_args)}"
                user_msg = f"observation: {action.observation}"
            
            messages.append({"role": "assistant", "content": assistant_msg})
            messages.append({"role": "user", "content": user_msg})
        
        return messages

# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def execute_workflow(
    problem_statement: str,
    problem_type: str = PROBLEM_TYPE_FIX,
    timeout: int = DEFAULT_TIMEOUT,
    max_steps: int = MAX_STEPS
) -> str:
    """
    Execute the agent workflow.
    
    Args:
        problem_statement: The task description
        problem_type: Either "FIX" or "CREATE"
        model: Model to use for inference
        timeout: Maximum time in seconds
        max_steps: Maximum number of steps
    
    Returns:
        Git patch with the changes
    """
    model = CREATE_TASK_MODEL if problem_type == PROBLEM_TYPE_CREATE else FIX_TASK_MODEL
    # Initialize components
    tool_manager = ToolManager()
    cot = ChainOfThought()
    
    # Select appropriate prompt
    if problem_type == PROBLEM_TYPE_CREATE:
        system_prompt = CREATE_TASK_PROMPT.format(
            tools_docs=tool_manager.get_tool_docs(),
            format_prompt=FORMAT_PROMPT
        )
    else:
        system_prompt = FIX_TASK_PROMPT.format(tools_docs=tool_manager.get_tool_docs(), format_prompt=FORMAT_PROMPT)
    
    # Task-specific prompt refinement (prepend guidance)
    try:
        refine_messages = [
            {"role": "system", "content": PROMPT_REFINER_INSTRUCTION},
            {"role": "user", "content": textwrap.dedent(f"""
                # Current System Prompt
                {system_prompt}

                # Task Description
                {problem_statement}

                Write only the additional task-specific guidance to prepend to the system prompt.
            """).strip()}
        ]
        additional_guidance = Network.make_request(refine_messages, model=model,)
        if isinstance(additional_guidance, str):
            additional_guidance = additional_guidance.strip()
        if additional_guidance:
            system_prompt = f"{additional_guidance}\n\n{system_prompt}"
            logger.info("Applied task-specific prompt refinement")
    except Exception as e:
        logger.warning(f"Prompt refinement skipped due to error: {e}")
    
    logger.info(f"Starting {problem_type.lower()} workflow with max_steps={max_steps}, timeout={timeout}s")
    logger.info(f"System prompt: \n{system_prompt}")
    start_time = time.time()
    
    for step in range(max_steps):
        elapsed = time.time() - start_time
        logger.info(f"Step {step + 1}/{max_steps}, Elapsed: {elapsed:.1f}s")
        
        # Check timeout
        if elapsed > timeout:
            logger.warning("Timeout reached")
            break
        
        # Build messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"# Problem Statement\n\n{problem_statement}"}
        ]
        messages.extend(cot.to_messages())
        messages.append({"role": "system", "content": STOP_INSTRUCTION})
        
        # Add urgency warning if running low on time
        if elapsed > timeout * 0.8:
            messages.append({"role": "user", "content": f"⚠️ WARNING: Running low on time! Only {timeout - elapsed:.0f}s remaining. Finish soon!"})
        
        # Get next action from LLM
        try:
            next_thought, next_tool_name, next_tool_args, raw_text = Network.inference(
                messages, model=model, temperature=0.7 if problem_type == PROBLEM_TYPE_CREATE else 0.0
            )
            
            logger.info(f"Tool: {next_tool_name}, Args: {next_tool_args}")
            
        except Exception as e:
            logger.error(f"Inference error: {e}")
            error_msg = f"Error: {str(e)}"
            cot.add_action(ChainOfThought.Action(
                thought="Inference failed",
                tool_name="",
                tool_args={},
                observation=error_msg,
                is_error=True
            ))
            continue
        
        # Execute tool
        try:
            tool = tool_manager.get_tool(next_tool_name)
            observation = tool(**next_tool_args) if next_tool_args else tool()
            
            logger.info(f"Observation: {observation[:200]}...")
            
            cot.add_action(ChainOfThought.Action(
                thought=next_thought,
                tool_name=next_tool_name,
                tool_args=next_tool_args,
                observation=observation,
                is_error=False
            ))
            
            # Check if finished
            if next_tool_name == "finish":
                logger.info("Workflow finished successfully")
                return tool_manager.checkpoint
        
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            error_msg = f"Error: {str(e)}"
            cot.add_action(ChainOfThought.Action(
                thought=next_thought,
                tool_name=next_tool_name,
                tool_args=next_tool_args,
                observation=error_msg,
                is_error=True
            ))
            continue
    
    logger.warning("Workflow ended without explicit finish")
    return tool_manager.checkpoint

# ============================================================================
# ENTRY POINT
# ============================================================================

def ensure_git_initialized():
    """Initialize git repository if needed."""
    try:
        if not os.path.exists(".git"):
            logger.info("Initializing git repository...")
            subprocess.run(["git", "init"], check=True)
            subprocess.run(["git", "config", "user.email", "agent@sandbox.local"], check=True)
            subprocess.run(["git", "config", "user.name", "sandbox_agent"], check=True)
            subprocess.run(["git", "add", "."], check=True)
            subprocess.run(["git", "commit", "-m", "Initial commit"], check=False)
            logger.info("Git initialization completed")
        else:
            subprocess.run(["git", "config", "--global", "--add", "safe.directory", os.getcwd()])
    except Exception as e:
        logger.error(f"Error initializing git: {e}")

def get_directory_tree(start_path: str = '.', max_depth: int = 2) -> str:
    result = []
    
    start_path_abs = os.path.normpath(os.path.abspath(start_path))
    start_path_parts = [p for p in start_path_abs.split(os.sep) if p]
    start_depth = len(start_path_parts)

    for root, dirs, files in os.walk(start_path):
        root_abs = os.path.normpath(os.path.abspath(root))
        root_path_parts = [p for p in root_abs.split(os.sep) if p]
        current_depth = len(root_path_parts) - start_depth
        
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        
        if max_depth is not None and current_depth >= max_depth:
            dirs.clear()
        
        if max_depth is not None and current_depth > max_depth:
            continue

        if root != start_path and not any(part.startswith('.') for part in root.split(os.sep)):
            result.append(root)
        
        for f in files:
            if not f.startswith('.'):
                file_path = os.path.join(root, f)
                file_path = os.path.normpath(file_path)
                result.append(file_path)

    return "\n".join(result)


def check_problem_type(problem_statement: str) -> str:
    retry = 0
    while retry < 5:
        try:
            messages = [
                {"role": "system", "content": PROBLEM_TYPE_CHECK_PROMPT},
                {"role": "user", "content": f"{problem_statement}\n# Project Tree Structure: \n{get_directory_tree()}"}
            ]
            
            response = Network.make_request(messages, model=CREATE_TASK_MODEL)
            logger.info(f"Problem type check response: {response}")
            if response not in [PROBLEM_TYPE_CREATE, PROBLEM_TYPE_FIX]:
                retry += 1
            else:
                break
        except Exception as e:
            logger.error(f"Error: {e}")
            retry += 1
        
        time.sleep(2)

    return response

def agent_main(input_dict: Dict[str, Any], repo_dir: str = "repo") -> str:
    """
    Main entry point for the agent.
    
    Args:
        input_dict: Dictionary with 'problem_statement' and optional 'task_type'
        repo_dir: Directory to work in
    
    Returns:
        Git patch with changes
    """
    problem_statement = input_dict.get("problem_statement", "")
    # Change to repo directory
    repo_dir = os.path.abspath(repo_dir)
    if os.path.exists(repo_dir):
        os.chdir(repo_dir)
        sys.path.insert(0, repo_dir)
    
    # Initialize git
    ensure_git_initialized()
    
    # Execute workflow
    try:
        problem_type = check_problem_type(problem_statement)
        patch = execute_workflow(
            problem_statement=problem_statement,
            problem_type=problem_type,
            timeout=DEFAULT_TIMEOUT
        )
    except Exception as e:
        logger.exception("Workflow failed")
        patch = f"Error: {str(e)}"
    finally:
        # Reset repository
        subprocess.run(["git", "reset", "--hard"], check=False)
    logger.info(f"Patch: {patch}")
    return patch