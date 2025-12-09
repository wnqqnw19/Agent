import textwrap
import time
import subprocess
import os
from agent_v1 import GLM_MODEL_NAME, QWEN_MODEL_NAME, EnhancedNetwork, clean_code_response, logger, extract_and_write_files, is_all_tests_passed, llm_select_run_command_for_file

def review_and_fix_solution(
    initial_solution: str,
    test_files: list,
    problem_statement: str,
    enhancement: str,
    max_fix_attempts: int = 3,
) -> str | None:
    """
    Review the generated solution using LLM and fix any issues found.
    Returns the final solution string if fixes are applied, or None if no fixes needed or can't fix.
    """
    logger.info("[REVIEW_AND_FIX] Starting solution review...")
    
    # Get current solution files content - use same logic as extract_and_write_files
    solution_files_content = []
    try:
        # Extract file names using LLM (same as extract_and_write_files)
        retry = 0
        selected_model = QWEN_MODEL_NAME
        file_names = []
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
                result, _ = EnhancedNetwork.make_request(
                    messages=[{"role": "user", "content": file_names_prompt}],
                    model=selected_model,
                )
                import json
                file_names = json.loads(
                    result.replace("```json", "").replace("```", "").strip()
                )
                break
            except Exception as e:
                retry += 1
                if retry < 5:
                    other_models = [model for model in [QWEN_MODEL_NAME, GLM_MODEL_NAME] if model != selected_model]
                    if other_models:
                        selected_model = other_models[0]
                    time.sleep(1)
        
        # Parse solution using extracted file names (same logic as extract_and_write_files)
        if file_names:
            filename_set = set(file_names)
            for fname in file_names:
                filename_set.add(fname.split("/")[-1])
            
            current_file = None
            current_content = []
            for line in initial_solution.split("\n"):
                stripped = line.strip()
                if stripped in filename_set:
                    if current_file and current_content:
                        solution_files_content.append((current_file, "\n".join(current_content)))
                    current_file = next(
                        (f for f in file_names if f == stripped or f.endswith("/" + stripped) or f.split("/")[-1] == stripped),
                        stripped
                    )
                    current_content = []
                elif current_file:
                    current_content.append(line)
            
            if current_file and current_content:
                solution_files_content.append((current_file, "\n".join(current_content)))
        
        # If parsing failed, try to read files from disk
        if not solution_files_content:
            import glob
            test_file_set = set(test_files) if test_files else set()
            for pattern in ["*.py", "*.js", "*.ts", "*.java", "*.cpp", "*.c"]:
                for file_path in glob.glob(pattern):
                    if file_path not in test_file_set:
                        try:
                            with open(file_path, "r", encoding="utf-8") as f:
                                content = f.read()
                                solution_files_content.append((file_path, content))
                        except Exception:
                            pass
    except Exception as e:
        logger.warning(f"[REVIEW_AND_FIX] Error extracting solution files: {e}")
        return None
    
    if not solution_files_content:
        logger.warning("[REVIEW_AND_FIX] No solution files found to review")
        return None
    
    # Build solution content string for review
    solution_content = "\n\n".join([
        f"{file_name}\n{{\n{content}\n}}" 
        for file_name, content in solution_files_content
    ])
    
    # Review prompt - be very conservative since tests already passed
    REVIEW_SOLUTION_PROMPT = textwrap.dedent("""
        You are an expert code reviewer. Your task is to review the generated solution against the problem statement.
        
        **IMPORTANT**: This solution has already passed all tests. Be VERY conservative - only flag critical bugs or obvious errors.
        Do NOT suggest design changes, refactoring, or improvements unless there are clear bugs that would cause failures.
        
        Only flag issues if:
        1. There are obvious syntax errors or runtime errors
        2. The code clearly violates the problem requirements (not just style preferences)
        3. There are critical logical bugs that would cause incorrect outputs
        4. Missing required functionality explicitly stated in the problem
        
        Do NOT flag:
        - Style or design preferences
        - Different but valid implementations
        - Edge case handling that works but could be "better"
        - Method names or signatures that match the problem requirements
        
        Analyze the solution and check:
        1. Does the solution correctly implement the core requirements?
        2. Are there any obvious bugs that would cause runtime errors?
        3. Does the code match what the problem statement asks for?
        
        Respond in JSON format:
        {{
            "has_issues": true/false,
            "issues": ["list of CRITICAL issues only, empty if no issues"],
            "reasoning": "detailed explanation of your review",
            "needs_fix": true/false
        }}
        
        **CRITICAL**: Only return needs_fix as true if there are OBVIOUS CRITICAL BUGS. 
        If the solution works and passes tests, return needs_fix as false even if you think it could be improved.
    """)
    
    retry = 0
    selected_model = GLM_MODEL_NAME  # Use GLM for analysis/review tasks
    while retry < 5:
        try:
            messages = [
                {"role": "system", "content": REVIEW_SOLUTION_PROMPT},
                {
                    "role": "user",
                    "content": f"Problem Statement:\n{problem_statement}\n\nEnhanced Analysis:\n{enhancement}\n\nGenerated Solution:\n{solution_content}\n\nReview this solution and identify any issues.",
                },
            ]
            response, _ = EnhancedNetwork.make_request(
                messages, model=selected_model, temperature=0.0
            )
            
            # Parse JSON response
            import json
            import re
            json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL)
            if json_match:
                review_result = json.loads(json_match.group(0))
            else:
                # Try extracting from code blocks
                code_block_match = re.search(
                    r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL
                )
                if code_block_match:
                    review_result = json.loads(code_block_match.group(1))
                else:
                    retry += 1
                    continue
            
            if not isinstance(review_result, dict) or "has_issues" not in review_result:
                retry += 1
                continue
            
            has_issues = review_result.get("has_issues", False)
            needs_fix = review_result.get("needs_fix", False)
            issues = review_result.get("issues", [])
            
            logger.info(f"[REVIEW_AND_FIX] Review result: has_issues={has_issues}, needs_fix={needs_fix}, issues_count={len(issues)}")
            
            if not has_issues or not needs_fix:
                logger.info("[REVIEW_AND_FIX] No issues found, solution looks good")
                return None  # No fixes needed
            
            logger.info(f"[REVIEW_AND_FIX] Issues found: {issues}")
            
            # Generate fixes
            FIX_SOLUTION_PROMPT = textwrap.dedent("""
                You are an expert software engineer. Fix the issues found in the solution.
                
                The issues identified are:
                {issues_list}
                
                You must:
                1. Fix all identified issues
                2. Maintain the existing code structure and style
                3. Ensure the solution still meets all original requirements
                4. Return the complete fixed solution with file names
                
                STRICT REQUIREMENT: You **MUST** output the **file name** along with file content.
                Return the complete fixed code in the same format as the original solution.
                Example:
                ```python
                a.py
                {{content}}
                b.py
                {{content}}
                ```
            """).format(issues_list="\n".join(f"- {issue}" for issue in issues))
            
            fix_messages = [
                {"role": "system", "content": FIX_SOLUTION_PROMPT},
                {
                    "role": "user",
                    "content": f"Problem Statement:\n{problem_statement}\n\nEnhanced Analysis:\n{enhancement}\n\nOriginal Solution:\n{solution_content}\n\nReview Issues:\n{review_result.get('reasoning', '')}\n\nFix the issues and return the complete corrected solution.",
                },
            ]
            
            fix_response, _ = EnhancedNetwork.make_request(
                fix_messages, model=QWEN_MODEL_NAME, temperature=0.0  # Use QWEN for code generation
            )
            
            fixed_solution = clean_code_response(fix_response)
            
            if not fixed_solution or not fixed_solution.strip():
                logger.warning("[REVIEW_AND_FIX] Failed to generate fixes")
                return None
            
            # Apply fixes and test
            for fix_attempt in range(max_fix_attempts):
                logger.info(f"[REVIEW_AND_FIX] Applying fixes (attempt {fix_attempt + 1}/{max_fix_attempts})...")
                os.system("git reset --hard")
                extract_and_write_files(fixed_solution)
                
                # Re-run tests
                all_tests_passed = True
                if not test_files:
                    logger.warning("[REVIEW_AND_FIX] No test files available, skipping test validation")
                    return fixed_solution
                
                for test_file in test_files:
                    if not test_file or not os.path.exists(test_file):
                        continue
                    try:
                        run_command = llm_select_run_command_for_file(test_file)
                        result = subprocess.run(
                            run_command,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            timeout=30,
                        )
                        if not is_all_tests_passed(result.stdout):
                            all_tests_passed = False
                            logger.warning(f"[REVIEW_AND_FIX] Tests failed after fix attempt {fix_attempt + 1}")
                            break
                    except Exception as e:
                        logger.warning(f"[REVIEW_AND_FIX] Error running tests: {e}")
                        all_tests_passed = False
                        break
                
                if all_tests_passed:
                    logger.info("[REVIEW_AND_FIX] All tests passed after fixes!")
                    return fixed_solution
                
                # If tests still fail, try to fix again
                if fix_attempt < max_fix_attempts - 1:
                    logger.info(f"[REVIEW_AND_FIX] Tests failed, attempting another fix...")
                    # Re-analyze the test failures and generate new fixes
                    # For now, break and return None to keep original solution
                    break
            
            # If all fix attempts failed tests, return None to keep original solution
            logger.warning("[REVIEW_AND_FIX] Fixes broke tests, keeping original solution")
            return None
            
        except json.JSONDecodeError as e:
            logger.warning(f"[REVIEW_AND_FIX] JSON decode error: {e}")
            retry += 1
            if retry < 5:
                time.sleep(1)
        except Exception as e:
            logger.error(f"[REVIEW_AND_FIX] Error during review: {e}")
            retry += 1
            if retry < 5:
                other_models = [model for model in [GLM_MODEL_NAME, QWEN_MODEL_NAME] if model != selected_model]
                if other_models:
                    selected_model = other_models[0]
                time.sleep(1)
    
    logger.warning("[REVIEW_AND_FIX] Failed to complete review after retries")
    return None
