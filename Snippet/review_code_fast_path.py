import textwrap
import time
import random
from agent_v1 import AGENT_MODELS, QWEN_MODEL_NAME, EnhancedNetwork

def review_code_fast_path(code: str, problem_statement: str, requirements: str = "") -> tuple[str, bool]:
    """Review generated code and return review result and whether critical issues exist.
    
    Returns:
        tuple: (review_result, has_critical_issues)
    """
    REVIEW_CODE_PROMPT = textwrap.dedent("""
        You are an expert code reviewer. Review the generated code for issues BEFORE testing.

        Check for:
        1. **SYNTAX ERRORS**: Missing colons, parentheses, indentation issues
        2. **LOGIC ERRORS**:
           - Off-by-one errors in loops (range should be range(len()) not range(len()-1)?)
           - Wrong comparison operators (<= vs <)
           - Incorrect boolean logic
           - Wrong return values
        3. **EDGE CASE HANDLING**:
           - Empty inputs (empty string, empty list, None)
           - Boundary values (0, negative numbers, max values)
           - Single element cases
           - Special characters or invalid inputs
        4. **TYPE ISSUES**:
           - Type mismatches (string vs int)
           - Missing type conversions
           - Accessing wrong data types
        5. **INFINITE LOOPS**:
           - Loops without proper exit conditions
           - Recursive functions without base cases
        6. **REQUIREMENTS VIOLATIONS**:
           - Missing required functionality
           - Wrong input/output format

        Return your review in this format:

        ## ISSUES FOUND

        ### CRITICAL (must fix - will cause crashes/failures)
        - [Issue description] at [location]
          Fix: [suggested fix]

        ### HIGH (likely to cause test failures)
        - [Issue description] at [location]
          Fix: [suggested fix]

        ### MEDIUM (potential issues)
        - [Issue description] at [location]
          Fix: [suggested fix]

        ### LOW (improvements)
        - [Issue description] at [location]
          Fix: [suggested fix]

        ## CODE QUALITY SCORE: X/10

        If no issues found, return "✅ NO CRITICAL ISSUES FOUND - Code looks good for testing"
    """)

    review_content = f"Problem Statement:\n{problem_statement}\n\n"
    if requirements:
        review_content += f"Requirements:\n{requirements}\n\n"
    review_content += f"Generated Code:\n```\n{code}\n```"

    messages = [
        {"role": "system", "content": REVIEW_CODE_PROMPT},
        {"role": "user", "content": review_content}
    ]

    retry = 0
    selected_model = QWEN_MODEL_NAME
    while retry < 3:
        try:
            response, _ = EnhancedNetwork.make_request(
                messages, model=selected_model, temperature=0.0
            )
            review_text = response.strip()
            # Check if there are CRITICAL or HIGH issues
            has_critical = "### CRITICAL" in review_text or "### HIGH" in review_text
            if "✅ NO CRITICAL ISSUES FOUND" in review_text:
                has_critical = False
            return review_text, has_critical
        except Exception as e:
            retry += 1
            if retry < 3:
                other_models = [m for m in AGENT_MODELS if m != selected_model]
                if other_models:
                    selected_model = random.choice(other_models)
                time.sleep(1)

    return "Error: Failed to review code after 3 attempts.", True