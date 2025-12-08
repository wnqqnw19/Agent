import textwrap
import time
from agent_v1 import QWEN_MODEL_NAME, EnhancedNetwork, extract_core_concepts_for_search, clean_code_response

def generate_initial_solution(problem_statement: str, initial_structure: str, temperature: float = 0.7) -> str:
    print("[GENERATE_INITIAL_SOLUTION] Starting solution generation")

    concepts = extract_core_concepts_for_search(problem_statement)

    edge_case_guidance = ""
    if concepts.get("common_edge_cases"):
        edge_case_guidance = (
            f"\n\n**Common Edge Cases to Consider (based on similar problems):**\n"
        )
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
        9. **IMPORTANT**: Add a comment at the end of each function/class that lists all edge cases handled, using the format: `# Handled Edge Cases: [list of edge cases]`
        
        Code Quality Requirements:
        10. **Extract Magic Values as Constants**: Identify any fixed values embedded directly in code that represent domain concepts or configuration. Extract these as named constants at the appropriate scope to improve readability, maintainability, and make the code's intent clearer.
        11. **Handle Stateful Operations Appropriately**: When using components that maintain internal state, ensure that operations requiring different outcomes are structured to allow proper state management. Structure operations to support external state control when such control may be applied.
        12. **Organize Code Logically**: Separate concerns into distinct methods/functions. Break down complex operations into smaller, focused functions that each handle a single responsibility. This improves readability, testability, and maintainability.
        13. **Follow Language Best Practices**: Use appropriate language-specific patterns, idioms, and constructs that fit the problem requirements and improve code quality.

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
    INFINITE_LOOP_CHECK_PROMPT = textwrap.dedent("""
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
    """)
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
            code_response, _ = result if isinstance(result, tuple) else (result, None)
            loop_check_messages = [
                {"role": "system", "content": INFINITE_LOOP_CHECK_PROMPT},
                {
                    "role": "user",
                    "content": f"Generated Code:\n{code_response}\n\nAnalyze this code for potential infinite loops and provide a corrected version if any issues are found. Return ONLY the final code.",
                },
            ]
            result2 = EnhancedNetwork.make_request(loop_check_messages, model=selected_model)
            loop_check_response, _ = result2 if isinstance(result2, tuple) else (result2, None)
            solution_after_loop_check = clean_code_response(loop_check_response)
            
            # Code quality review step
            CODE_QUALITY_REVIEW_PROMPT = textwrap.dedent("""
                You are an expert code reviewer specializing in code quality and best practices. Your task is to review the generated code and improve it by:
                1. **Extracting Magic Values**: Identify any fixed values embedded directly in code that represent domain concepts or configuration. Extract these as named constants at the appropriate scope to improve code quality.
                2. **Stateful Component Usage**: If the code uses components that maintain internal state, ensure that operations requiring different outcomes are structured to allow proper state management. Structure operations to support external state control when such control may be applied.
                3. **Code Organization**: Ensure code is well-organized with logical separation of concerns. Break down complex operations into smaller, focused functions.
                4. **Best Practices**: Apply language-specific best practices, patterns, and idioms that improve code quality and maintainability.
                
                If improvements are needed:
                - Provide the improved code with constants extracted and stateful components used appropriately
                - Maintain all functionality and edge case handling
                - Keep the same structure and file organization
                
                If the code is already of high quality:
                - Return the original code unchanged
                
                STRICT REQUIREMENT: Return the final code along with file names. Do not include any explanations, comments, or additional text beyond the code itself.
                example:
                ```python
                a.py
                {{content}}
                b.py
                {{content}}
                ```
            """)
            quality_review_messages = [
                {"role": "system", "content": CODE_QUALITY_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": f"Generated Code:\n{solution_after_loop_check}\n\nReview this code for quality improvements, focusing on constant extraction, appropriate stateful component usage, and code organization. Return ONLY the final code.",
                },
            ]
            try:
                result3 = EnhancedNetwork.make_request(quality_review_messages, model=selected_model)
                quality_review_response, _ = result3 if isinstance(result3, tuple) else (result3, None)
                solution = clean_code_response(quality_review_response)
            except Exception as e:
                print(f"[GENERATE_INITIAL_SOLUTION] Code quality review failed, using loop-checked solution: {e}")
                solution = solution_after_loop_check
            
            return solution
        except Exception as e:
            retry += 1
            time.sleep(1)
    if retry >= 10:
        return ""
    return ""