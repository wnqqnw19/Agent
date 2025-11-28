import os

def get_code_skeleton() -> str:
    code = ""
    for r, _, files in os.walk("."):
        if ".git" in r:
            continue
        for f in files:
            if f == "sitecustomize.py":
                continue

            path = os.path.join(r, f)
            print(f"Reading file for code skeleton: {path}")

            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as file:
                    file_content = file.read()
                    code += f"\n\n # File: {path}\n"
                    code += file_content
            except Exception as e:
                print(f"Error reading file {path}: {e}")
    return code

