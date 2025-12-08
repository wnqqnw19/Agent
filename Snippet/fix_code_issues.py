import textwrap
import time
import random
from agent_v1 import AGENT_MODELS, QWEN_MODEL_NAME, EnhancedNetwork, clean_code_response

def fix_code_issues_fast_path(code: str, review_result: str, problem_statement: str) -> str:
    """Attempt to fix critical and high priority issues found in code review."""
    FIX_CODE_PROMPT = textwrap.dedent("""
        You are an expert code fixer. Based on the code review, fix ALL CRITICAL and HIGH priority issues.

        Requirements:
        1. Fix ALL CRITICAL and HIGH priority issues mentioned in the review
        2. Keep the code structure and file names the same
        3. Return the complete fixed code with file names
        4. Do not include explanations, only the fixed code

        Format:
        ```python
        filename1.py
        [fixed code content]
        
        filename2.py
        [fixed code content]
        ```
    """)

    messages = [
        {"role": "system", "content": FIX_CODE_PROMPT},
        {
            "role": "user",
            "content": f"Problem Statement:\n{problem_statement}\n\nCode Review:\n{review_result}\n\nOriginal Code:\n```\n{code}\n```\n\nFix ALL CRITICAL and HIGH issues and return the complete fixed code."
        }
    ]

    retry = 0
    selected_model = QWEN_MODEL_NAME
    while retry < 3:
        try:
            response, _ = EnhancedNetwork.make_request(
                messages, model=selected_model, temperature=0.0
            )
            fixed_code = clean_code_response(response)
            return fixed_code
        except Exception as e:
            retry += 1
            if retry < 3:
                other_models = [m for m in AGENT_MODELS if m != selected_model]
                if other_models:
                    selected_model = random.choice(other_models)
                time.sleep(1)

    return code  # Return original if fix fails