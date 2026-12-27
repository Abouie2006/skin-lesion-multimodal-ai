"""Deploy the bilingual Streamlit Docker Space directly to Hugging Face Spaces."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPACE_YAML_HEADER = """---
title: Multimodal Skin Lesion Triage & XAI
emoji: 🩺
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

"""


def build_space_readme() -> str:
    """Return README.md content with Hugging Face Docker Space YAML frontmatter."""
    readme_path = PROJECT_ROOT / "README.md"
    body = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    if body.startswith("---\n"):
        parts = body.split("---", 2)
        if len(parts) == 3:
            body = parts[2].lstrip()
    return SPACE_YAML_HEADER + body


def deploy(repo_id: str, token: str, private: bool = False) -> str:
    """Create (or update) a Hugging Face Docker Space and upload runtime files."""
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=str(PROJECT_ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=[
            "data/**",
            "data",
            "archive_v1/**",
            "archive_v1",
            ".venv/**",
            ".venv",
            ".git/**",
            ".git",
            "**/__pycache__/**",
            "*.pyc",
            "tests/**",
            "scripts/**",
            "README.md",
        ],
        commit_message="Deploy bilingual EN/FA multimodal skin lesion triage app",
    )

    api.upload_file(
        path_or_fileobj=build_space_readme().encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="space",
        commit_message="Add Hugging Face Docker Space metadata header",
    )

    space_url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"Deployment uploaded successfully! Live build URL:\n  {space_url}")
    return space_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy app to Hugging Face Spaces.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Space ID in the form '<hf-username>/<space-name>'.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write token (or set HF_TOKEN env var).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private.",
    )
    args = parser.parse_args()

    if not args.token:
        raise SystemExit(
            "Missing Hugging Face Write token. Pass --token <HF_TOKEN> or set HF_TOKEN."
        )

    deploy(repo_id=args.repo_id, token=args.token, private=args.private)


if __name__ == "__main__":
    main()
