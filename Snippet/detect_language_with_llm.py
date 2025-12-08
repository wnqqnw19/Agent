# Code Snapshot for dectect project language using LLM

import logging
import textwrap
import time
import sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler = logging.StreamHandler(sys.stdout)

QWEN_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"

# ....

def detect_language(code_skeleton: str) -> str:
    """Detect programming language from code skeleton using LLM analysis."""
    LANGUAGE_DETECTION_PROMPT = textwrap.dedent(
        '''
        You are a programming language detection expert. Analyze the provided code skeleton and determine the programming language.
        
        The code skeleton may contain:
        - Code snippets or full files
        - File names with extensions
        - Comments or documentation
        
        Determine the primary programming language based on:
        1. Syntax patterns (keywords, operators, structure)
        2. File extensions mentioned
        3. Language-specific constructs (imports, exports, etc.)
        4. Overall code structure and style
        
        You must respond with ONLY one of these two options:
        - "python" (for Python code)
        - "javascript" (for JavaScript/TypeScript code)
        
        Do not include any explanations, just the language name.
        '''
    )
    
    MAX_CODE_SKELETON_TOKENS = 2000
    estimated_tokens = len(code_skeleton) // 4
    code_skeleton_to_analyze = code_skeleton
    
    if estimated_tokens > MAX_CODE_SKELETON_TOKENS:
        max_chars = MAX_CODE_SKELETON_TOKENS * 4 - 100
        code_skeleton_to_analyze = code_skeleton[:max_chars] + "\n... [code skeleton truncated]"
        logger.info(f"Code skeleton truncated from ~{estimated_tokens} tokens to ~{MAX_CODE_SKELETON_TOKENS} tokens")
    
    retry = 0
    max_retries = 5
    selected_model = QWEN_MODEL_NAME
    
    while retry < max_retries:
        try:
            messages = [
                {"role": "system", "content": LANGUAGE_DETECTION_PROMPT},
                {"role": "user", "content": f"Code skeleton to analyze:\n\n{code_skeleton_to_analyze}"}
            ]
            response = EnhancedNetwork.make_request(messages, model=selected_model, temperature=0.0)
            response = response.strip().lower()
            if response == "python" or response == "javascript":
                logger.info(f"Successfully detected language using LLM: {response} (after {retry + 1} attempt(s))")
                return response
            elif "python" in response:
                logger.info(f"Detected language from LLM response (contained 'python'): python (after {retry + 1} attempt(s))")
                return "python"
            elif "javascript" in response or "js" in response:
                logger.info(f"Detected language from LLM response (contained 'javascript'): javascript (after {retry + 1} attempt(s))")
                return "javascript"
            else:
                retry += 1
                logger.warning(f"Invalid language detection response (attempt {retry}): {response[:100] if response else 'empty'}. Retrying...")
                
        except Exception as e:
            retry += 1
            logger.error(f"Error detecting language with LLM (attempt {retry}): {e}. Retrying...")
            other_models = [model for model in [GLM_MODEL_NAME, KIMI_MODEL_NAME, DEEPSEEK_MODEL_NAME] if model != selected_model]
            if other_models:
                selected_model = other_models[random.randint(0, len(other_models) - 1)]
        
        if retry < max_retries:
            sleep_time = min(1 * (1.2 ** retry), 5)  # Cap at 5 seconds
            time.sleep(sleep_time)
    
    logger.warning("LLM-based language detection failed after all retries, falling back to keyword-based detection")


# ...