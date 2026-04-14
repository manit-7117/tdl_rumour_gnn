import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "processed" / "fakenewsnet"


def vocab_path_for_dataset(dataset: str) -> Path:
    return PROCESSED_DIR / dataset / f"{dataset}_user_vocab.json"


def load_user_vocab(dataset: str) -> tuple[dict[str, int], Path]:
    path = vocab_path_for_dataset(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"User vocab not found: {path}. Run preprocessing first to generate synced ids."
        )

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    mapping = payload.get("mapping", {})
    if not mapping:
        raise ValueError(f"Invalid or empty vocab mapping in {path}")

    return mapping, path


def validate_split_user_ids(data_list: list, num_users: int, dataset: str, split: str) -> None:
    for data_idx, data in enumerate(data_list):
        if int(data.user_ids.numel()) == 0:
            continue

        uid_min = int(data.user_ids.min().item())
        uid_max = int(data.user_ids.max().item())

        if uid_min < 1:
            raise ValueError(
                f"{dataset}/{split} sample {data_idx}: user_ids contain value < 1 ({uid_min})."
            )
        if uid_max > num_users:
            raise ValueError(
                f"{dataset}/{split} sample {data_idx}: user_id {uid_max} exceeds vocab size {num_users}."
            )
