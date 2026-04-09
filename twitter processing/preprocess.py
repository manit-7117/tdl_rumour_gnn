import json
import sys
from pathlib import Path

LABEL_MAP = {
    "true": 0,
    "false": 1,
    "unverified": 2,
    "non-rumor": 3,
}

DATASET_REPO_URL = "https://github.com/OwenLeng/rumor-detection-include-twitter15-twitter16data-.git"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_ROOT_DIR = PROJECT_ROOT / "data"
DATA_DIR = DATA_ROOT_DIR / "twitter15_16"
PROCESSED_ROOT_DIR = PROJECT_ROOT / "processed"
PROCESSED_DIR = PROCESSED_ROOT_DIR / "twitter15_16"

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


def _validate_required_files(data_dir):
    missing_files = [
        filename for filename in REQUIRED_DATA_FILES if not (data_dir / filename).exists()
    ]
    if missing_files:
        missing_text = ", ".join(missing_files)
        raise FileNotFoundError(
            "Missing dataset files under data/twitter15_16/: "
            f"{missing_text}. Run download_dataset.py first."
        )


def _read_split_file(split_path):
    """Read split file into {tweet_id: {text, label}}."""
    tweets = {}
    with split_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\n")
            if not line:
                continue

            parts = line.split("\t", 2)
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid split format in {split_path} line {line_num}: {raw_line!r}"
                )

            tweet_id, tweet_text, label_str = parts
            label_key = label_str.strip().lower()
            if label_key not in LABEL_MAP:
                raise ValueError(
                    f"Unknown label '{label_str}' in {split_path} line {line_num}"
                )

            tweets[tweet_id] = {
                "text": tweet_text,
                "label": LABEL_MAP[label_key],
            }
    return tweets


def _read_graph_file(graph_path):
    """Read graph file into {tweet_id: {user_id: float_weight}}."""
    graphs = {}
    with graph_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue

            # graph rows may mix tabs and spaces; split on any whitespace
            parts = line.split()

            tweet_id = parts[0]
            neighbors = {}
            for pair in parts[1:]:
                if ":" not in pair:
                    continue
                user_id, weight_str = pair.split(":", 1)
                if not user_id:
                    continue
                try:
                    neighbors[user_id] = float(weight_str)
                except ValueError:
                    raise ValueError(
                        f"Invalid weight '{weight_str}' in {graph_path} line {line_num}"
                    )
            graphs[tweet_id] = neighbors
    return graphs


def load_and_join(split_path, graph_path):
    """
    Load one split file and one graph file, then join by tweet_id.

    Returns:
        List of dictionaries with keys: id, text, label, neighbors
    """
    split_path = Path(split_path)
    graph_path = Path(graph_path)

    tweets = _read_split_file(split_path)
    graphs = _read_graph_file(graph_path)

    samples = []
    for tweet_id, tweet_meta in tweets.items():
        samples.append(
            {
                "tweet_id": tweet_id,
                "text": tweet_meta["text"],
                "label": tweet_meta["label"],
                "neighbors": graphs.get(tweet_id, {}),
            }
        )
    return samples


def build_user_vocab(graph_files):
    """
    Build global user vocabulary across all graph files.

    Index 0 is reserved for unknown/padding.

    Returns:
        vocab dictionary: {user_id_string: integer_index}
    """
    vocab = {}
    next_index = 1

    for graph_file in graph_files:
        graph_path = Path(graph_file)
        with graph_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue

                # graph rows may mix tabs and spaces; split on any whitespace
                parts = line.split()

                for pair in parts[1:]:
                    if ":" not in pair:
                        continue
                    user_id = pair.split(":", 1)[0]
                    if user_id and user_id not in vocab:
                        vocab[user_id] = next_index
                        next_index += 1

    output_path = PROCESSED_DIR / "user_vocab.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(vocab, handle, indent=2, sort_keys=True)

    return vocab


def _get_example_sample(joined_samples_by_split):
    for split_name in ("train", "dev", "test"):
        if joined_samples_by_split.get(split_name):
            return split_name, joined_samples_by_split[split_name][0]
    return None, None


def _save_joined_samples(samples, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, indent=2, sort_keys=True)


def main():
    data_dir = DATA_DIR
    _validate_required_files(data_dir)

    twitter15_graph = data_dir / "twitter15_graph.txt"
    twitter16_graph = data_dir / "twitter16_graph.txt"

    vocab = build_user_vocab([twitter15_graph, twitter16_graph])
    print(f"Unique users: {len(vocab)} (expected roughly 50,000-70,000)")

    joined = {
        "twitter15": {},
        "twitter16": {},
    }

    for dataset_name, graph_path in (
        ("twitter15", twitter15_graph),
        ("twitter16", twitter16_graph),
    ):
        for split_name in ("train", "dev", "test"):
            split_path = data_dir / f"{dataset_name}.{split_name}"
            samples = load_and_join(split_path, graph_path)
            joined[dataset_name][split_name] = samples
            print(f"{dataset_name}.{split_name}: {len(samples)} joined samples")

            output_file = PROCESSED_DIR / f"{dataset_name}_{split_name}_joined.json"
            _save_joined_samples(samples, output_file)
            print(f"Saved joined objects: {output_file}")

    for dataset_name in ("twitter15", "twitter16"):
        split_name, sample = _get_example_sample(joined[dataset_name])
        if sample is None:
            print(f"No samples found for {dataset_name}.")
            continue

        print(f"Example joined sample ({dataset_name}, {split_name}):")
        print(json.dumps(sample, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
