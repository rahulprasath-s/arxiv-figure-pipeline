"""Upload one prepared batch without changing repository visibility."""
import argparse
import json
from pathlib import Path


def batch_config(stage, repo=None):
    stage = Path(stage).resolve()
    summary = json.loads((stage / "batch_summary.json").read_text())
    if repo is not None and repo != summary["repo_id"]:
        raise ValueError("Requested repository differs from staged batch")
    prefix = summary["path_in_repo"]
    if prefix != f'batches/{summary["batch_id"]}':
        raise ValueError("Unexpected remote batch path")
    return stage, summary["repo_id"], prefix


def upload(stage, repo=None, api=None):
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    stage, repo, prefix = batch_config(stage, repo)
    if not api.dataset_info(repo).private:
        raise ValueError("Upload requires a private dataset repository")
    # Current huggingface_hub uses upload_folder + hf_xet for resumable multi-commit uploads.
    return api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(stage),
                             path_in_repo=prefix, commit_message=f"Upload {prefix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--repo")
    args = parser.parse_args()
    print(upload(args.stage, args.repo))
