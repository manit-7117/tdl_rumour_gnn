import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DATASET_REPO_URL = "https://github.com/OwenLeng/rumor-detection-include-twitter15-twitter16data-.git"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT_DIR = PROJECT_ROOT / "data"
DATA_DIR = DATA_ROOT_DIR / "twitter15_16"

REQUIRED_DATA_FILES = [
    "twitter15.train",
    "twitter15.dev",
    "twitter15.test",
    "twitter16.train",
    "twitter16.dev",
    "twitter16.test",
    "twitter15_graph.txt",
    "twitter16_graph.txt",
]


def _find_file_case_insensitive(root_dir, target_name):
    target_lower = target_name.lower()
    for path in root_dir.rglob("*"):
        if path.is_file() and path.name.lower() == target_lower:
            return path
    return None


def _copy_required_files_from_repo(repo_root, data_dir):
    missing_after_copy = []

    for filename in REQUIRED_DATA_FILES:
        target_path = data_dir / filename
        if target_path.exists():
            continue

        source_path = _find_file_case_insensitive(repo_root, filename)
        if source_path is None:
            missing_after_copy.append(filename)
            continue

        shutil.copy2(source_path, target_path)

    return missing_after_copy


def download_dataset(data_dir):
    """Download dataset repository and ensure required files exist under data/twitter15_16/."""
    data_dir.mkdir(parents=True, exist_ok=True)

    already_present = [
        filename for filename in REQUIRED_DATA_FILES if (data_dir / filename).exists()
    ]
    if len(already_present) == len(REQUIRED_DATA_FILES):
        print("All required dataset files already exist under data/twitter15_16/.")
        return

    missing_before = [
        filename for filename in REQUIRED_DATA_FILES if not (data_dir / filename).exists()
    ]
    print("Missing files before download:")
    for filename in missing_before:
        print(f"  - {filename}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_repo = Path(tmp_dir) / "dataset_repo"
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            DATASET_REPO_URL,
            str(tmp_repo),
        ]

        try:
            result = subprocess.run(
                clone_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "git is not available on PATH. Install git and retry."
            ) from exc

        if result.returncode != 0:
            stderr = result.stderr.strip() or "Unknown clone error"
            raise RuntimeError(f"Failed to clone dataset repository: {stderr}")

        missing_after_copy = _copy_required_files_from_repo(tmp_repo, data_dir)

    if missing_after_copy:
        missing_text = ", ".join(missing_after_copy)
        raise RuntimeError(
            "Could not locate required files in cloned repository: "
            f"{missing_text}. Please place them manually under data/twitter15_16/."
        )

    print("Dataset files are now available under data/twitter15_16/.")


def main():
    download_dataset(DATA_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
