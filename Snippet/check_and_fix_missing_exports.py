import os
import textwrap
import re
import json
import time
from agent_v1 import EnhancedNetwork, QWEN_MODEL, logger

def check_and_fix_missing_exports(self, solution_file_path: str) -> str:
    """
    Checks for missing exports/imports in solution files and fixes them using LLM analysis.
    This function discovers files that might import from the solution, extracts their requirements,
    and fixes missing exports - all without hardcoding any patterns.
    
    Arguments:
        solution_file_path: Path to the solution file that needs to be checked and fixed.
    
    Returns:
        Status message describing what was checked and fixed.
    """
    if not os.path.exists(solution_file_path):
        return f"Error: Solution file '{solution_file_path}' does not exist."
    
    try:
        # Step 1: Use LLM to discover files that might import from solution
        discovery_prompt = textwrap.dedent(
            """
            You are analyzing a codebase to find files that might import from a solution file.
            
            Given a solution file path: {solution_file_path}
            
            Your task:
            1. List all files in the current directory (use the directory structure)
            2. Identify which files might import from the solution file
            3. Return a JSON array of file paths that likely import from the solution
            
            Consider:
            - Files that might be test files (any naming convention)
            - Files that might be other source files
            - Files that might be configuration or setup files
            - Any file that could reference the solution module
            
            Return ONLY a JSON array of file paths, nothing else.
            Example: ["file1.py", "file2.js", "file3.ts"]
            """
        ).format(solution_file_path=solution_file_path)
        
        # Get directory structure first
        dir_structure = self.file_system_manager.list_directory_structure(".", max_depth=3)
        
        discovery_messages = [
            {"role": "user", "content": f"{discovery_prompt}\n\nDirectory structure:\n{dir_structure}"}
        ]
        
        retry = 0
        candidate_files = []
        while retry < 3:
            try:
                response, _ = EnhancedNetwork.make_request(discovery_messages, model=QWEN_MODEL, temperature=0.0)
                # Extract JSON array from response (handle nested structures)
                # Try to find JSON array, including multi-line
                json_match = re.search(r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]', response, re.DOTALL)
                if json_match:
                    candidate_files = json.loads(json_match.group(0))
                    break
                # Fallback: try to extract from code blocks
                code_block_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL)
                if code_block_match:
                    candidate_files = json.loads(code_block_match.group(1))
                    break
            except Exception as e:
                logger.warning(f"Error in discovery (attempt {retry+1}/3): {e}")
                retry += 1
                time.sleep(1)
        
        if not candidate_files:
            return f"No files found that might import from {solution_file_path}. Discovery completed with no issues detected."
        
        # Step 2: Read candidate files and use LLM to extract import requirements
        file_contents = {}
        for file_path in candidate_files:
            if os.path.exists(file_path) and os.path.isfile(file_path):
                try:
                    content = self.file_ops.get_file_content(file_path, limit=2000)
                    file_contents[file_path] = content
                except Exception as e:
                    logger.warning(f"Could not read {file_path}: {e}")
        
        if not file_contents:
            return f"Found candidate files but could not read them. No import requirements extracted."
        
        # Step 3: Use LLM to extract import requirements from candidate files
        extraction_prompt = textwrap.dedent(
            """
            You are analyzing files to extract what they import from a solution module.
            
            Solution file: {solution_file_path}
            
            For each file provided, extract:
            1. What symbols (classes, functions, constants, variables) it imports from the solution
            2. The import statement format used
            3. Any module name aliases used
            
            Return a JSON object with this structure:
            {{
                "file_path": {{
                    "imports_from_solution": ["symbol1", "symbol2", ...],
                    "import_statement": "from module import symbol1, symbol2",
                    "module_name": "module_name_used_in_import"
                }}
            }}
            
            If a file doesn't import from the solution, omit it from the result.
            """
        ).format(solution_file_path=solution_file_path)
        
        files_context = "\n\n".join([f"=== {path} ===\n{content[:1500]}" for path, content in file_contents.items()])
        
        extraction_messages = [
            {"role": "user", "content": f"{extraction_prompt}\n\nFiles to analyze:\n{files_context}"}
        ]
        
        retry = 0
        import_requirements = {}
        while retry < 3:
            try:
                response, _ = EnhancedNetwork.make_request(extraction_messages, model=QWEN_MODEL, temperature=0.0)
                # Extract JSON object (handle nested structures)
                # Try to find balanced braces
                json_str = EnhancedNetwork._extract_balanced_braces(response, 0)
                if json_str:
                    import_requirements = json.loads(json_str)
                    break
                # Fallback: try code blocks
                code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                if code_block_match:
                    import_requirements = json.loads(code_block_match.group(1))
                    break
            except Exception as e:
                logger.warning(f"Error extracting imports (attempt {retry+1}/3): {e}")
                retry += 1
                time.sleep(1)
        
        if not import_requirements:
            return f"Could not extract import requirements from candidate files. Analysis completed."
        
        # Step 4: Read solution file and use LLM to check what it currently exports
        try:
            solution_content = self.file_ops.get_file_content(solution_file_path, limit=-1)
        except Exception as e:
            return f"Error reading solution file: {e}"
        
        # Collect all required exports
        all_required_exports = set()
        for file_data in import_requirements.values():
            if isinstance(file_data, dict) and "imports_from_solution" in file_data:
                all_required_exports.update(file_data["imports_from_solution"])
        
        if not all_required_exports:
            return f"No import requirements found. Solution file appears to export everything needed."
        
        # Step 5: Use LLM to check what's missing and generate fixes
        validation_prompt = textwrap.dedent(
            """
            You are validating a solution file to check if it exports all required symbols.
            
            Solution file content:
            ```python
            {solution_content}
            ```
            
            Required exports (symbols that other files need to import):
            {required_exports}
            
            Your task:
            1. Analyze the solution file to identify what it currently exports (classes, functions, constants, variables at module level)
            2. Compare with required exports to find what's missing
            3. If there are missing exports, determine appropriate values for them based on:
                - The problem context
                - The solution code
                - Common patterns in the codebase
                - The naming and purpose of the missing symbols
            4. Generate the code to add these missing exports at the module level (after imports, before class/function definitions)
            
            Return a JSON object:
            {{
                "current_exports": ["export1", "export2", ...],
                "missing_exports": ["missing1", "missing2", ...],
                "fix_code": "code to add for missing exports",
                "explanation": "brief explanation of what was missing and why"
            }}
            
            If nothing is missing, set "missing_exports" to empty array and "fix_code" to empty string.
            """
        ).format(
            solution_content=solution_content[:3000],
            required_exports=list(all_required_exports)
        )
        
        validation_messages = [
            {"role": "user", "content": validation_prompt}
        ]
        
        retry = 0
        validation_result = None
        while retry < 3:
            try:
                response, _ = EnhancedNetwork.make_request(validation_messages, model=QWEN_MODEL, temperature=0.0)
                # Extract JSON object (handle nested structures)
                json_str = EnhancedNetwork._extract_balanced_braces(response, 0)
                if json_str:
                    validation_result = json.loads(json_str)
                    break
                # Fallback: try code blocks
                code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                if code_block_match:
                    validation_result = json.loads(code_block_match.group(1))
                    break
            except Exception as e:
                logger.warning(f"Error validating exports (attempt {retry+1}/3): {e}")
                retry += 1
                time.sleep(1)
        
        if not validation_result:
            return f"Could not validate exports. Analysis completed but fixes not applied."
        
        missing_exports = validation_result.get("missing_exports", [])
        if not missing_exports:
            return f"Validation complete: Solution file exports all required symbols: {list(all_required_exports)}"
        
        fix_code = validation_result.get("fix_code", "").strip()
        if not fix_code:
            return f"Missing exports detected: {missing_exports}, but no fix code generated."
        
        # Step 6: Apply the fix
        # Find insertion point (after imports, before first class/def)
        lines = solution_content.split('\n')
        insert_line = 0
        
        # Find where imports end
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Skip comments and blank lines at start
            if stripped and not stripped.startswith('#'):
                # Check if it's an import
                if stripped.startswith(('import ', 'from ')):
                    insert_line = i + 1
                else:
                    # First non-import, non-comment line - insert before this
                    if insert_line == 0:
                        insert_line = i
                    break
        
        # Insert fix code
        new_lines = lines[:insert_line]
        if new_lines and new_lines[-1].strip():
            new_lines.append("")  # Add blank line if needed
        new_lines.extend(fix_code.split('\n'))
        if lines[insert_line:]:
            new_lines.append("")  # Add blank line before existing code
        new_lines.extend(lines[insert_line:])
        
        new_content = '\n'.join(new_lines)
        
        # Save the fixed file
        try:
            self.file_ops.save(solution_file_path, new_content)
            explanation = validation_result.get("explanation", "Missing exports added")
            return f"Fixed missing exports in {solution_file_path}:\n- Missing: {missing_exports}\n- Added: {fix_code}\n- Explanation: {explanation}"
        except Exception as e:
            return f"Error saving fixed file: {e}"
            
    except Exception as e:
        logger.error(f"Error in check_and_fix_missing_exports: {e}")
        return f"Error during export checking and fixing: {str(e)}"