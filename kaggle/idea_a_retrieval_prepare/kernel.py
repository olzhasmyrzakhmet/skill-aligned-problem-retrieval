"""Kaggle entrypoint, disabled by default. No network or submission code."""
import argparse
import json
from pathlib import Path

from idea_a_retrieval import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out", type=Path, default=Path("idea_a_output"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    mode = config.get("mode", "prepared")
    if mode == "prepared":
        receipt = {"status": "prepared_not_launched", "real_training_launched": False,
                   "reason": "Submission and real training are disabled; validated labels and explicit authorization required."}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    elif mode == "synthetic":
        receipt = run(config["dataset_path"], args.out, synthetic=True, steps=config.get("steps", 100), dimension=config.get("dimension", 64))
    elif mode == "real" and config.get("launch_real_authorized") is True:
        receipt = run(config["dataset_path"], args.out, launch_real=True, embeddings_path=config["embeddings_path"],
                      steps=config.get("steps", 100), dimension=config.get("dimension", 64), learning_rate=config.get("learning_rate", 0.05))
    else:
        raise ValueError("real training is disabled without explicit launch_real_authorized=true")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
