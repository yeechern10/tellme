from pathlib import Path

from ...core.config import _version_key

PROMPT_ROOT_DIR = Path(__file__).parent

def get_prompt(prompt_name: str, version: str = "latest") -> str:
    """
    Get the prompt text from a file.

    Args:
        prompt_name (str): The name of the prompt file (without extension).
        version (str): The version of the prompt. Defaults to "latest".

    Returns:
        str: The content of the prompt file.

    Raises:
        FileNotFoundError: If the specified prompt file does not exist.
    """

    prompt_dir = PROMPT_ROOT_DIR / prompt_name
    
    if not prompt_dir.is_dir():
        raise FileNotFoundError(f"Prompt directory '{prompt_dir}' does not exist.")
    
    if version == "latest":
        prompt_files = sorted(
            prompt_dir.glob("*.txt"),
            key=lambda f: _version_key(f.stem),
            reverse=True,
        )
        if not prompt_files:
            raise FileNotFoundError(f"No prompt files found in '{prompt_dir}'.")
        prompt_file = prompt_files[0]
    else:
        prompt_file = prompt_dir / f"{version}.txt"
        if not prompt_file.is_file():
            raise FileNotFoundError(
                f"Prompt version '{version}' not found at '{prompt_file}'."
            )

    return prompt_file.read_text(encoding="utf-8").strip()