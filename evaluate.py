"""Score the released test pairs, using trained CIMDL weights or aligned predictions."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "repro" / "assets"
CONFIGS = json.loads((ROOT / "repro/datasets.json").read_text(encoding="utf-8"))
HISTORICAL_BATCH_SIZE = 128


def test_rows(config, scope):
    path = ROOT / config["directory"] / "data/test.txt"
    # Normalize CRLF/LF so a Windows checkout agrees with Linux.
    content = path.read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != config["test_sha256"]:
        raise ValueError(f"Unexpected test split: {path}")
    rows = []
    for line_id, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        x, y, sx, sy, relation = line.strip().split("\t")
        rows.append((line_id, x, y, int(sx), int(sy), int(relation)))
    if len(rows) != config["rows"]:
        raise ValueError("Test row count disagrees with dataset manifest")
    if scope == "legacy128":
        # The upstream iterator took len % n_batches rather than len % batch_size.
        n_batches = len(rows) // HISTORICAL_BATCH_SIZE
        if len(rows) % n_batches == 0:
            rows = rows[:n_batches * HISTORICAL_BATCH_SIZE]
    return rows


def score(rows, predictions, labels):
    if len(rows) != len(predictions):
        raise ValueError("Each selected test row must have one prediction")
    matrix = [[0] * len(labels) for _ in labels]
    for row, prediction in zip(rows, predictions):
        if type(prediction) is not int or prediction not in range(len(labels)):
            raise ValueError(f"Invalid class at test line {row[0]}: {prediction}")
        matrix[row[-1]][prediction] += 1
    f1 = []
    for i in range(len(labels)):
        denominator = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1.append(200 * matrix[i][i] / denominator if denominator else 0.0)
    return {"n": len(rows), "labels": labels, "confusion_true_by_pred": matrix,
            "accuracy": 100 * sum(matrix[i][i] for i in range(len(labels))) / len(rows),
            "macro_f1": sum(f1) / len(labels), "per_class_f1": f1}


def archived_predictions(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"line_id", "prediction"} <= set(reader.fieldnames or []):
            raise ValueError("CSV must have line_id,prediction columns")
        values = {}
        for item in reader:
            line_id = int(item["line_id"])
            if line_id in values:
                raise ValueError(f"Duplicate prediction for line {line_id}")
            values[line_id] = int(item["prediction"])
    ids = {row[0] for row in rows}
    if set(values) != ids:
        raise ValueError(f"Prediction IDs differ: {len(ids-values.keys())} missing, "
                         f"{len(values.keys()-ids)} extra")
    return [values[row[0]] for row in rows]


def checkpoint_predictions(args, config, rows):
    import torch
    from transformers import BertTokenizer
    from models.CIMDL import Model
    from pytorch_pretrained import BertConfig
    from utils import encode_text

    path = args.weights_dir / config["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README, Checkpoint access.")
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    if digest != config["sha256"]:
        raise ValueError(f"Unexpected checkpoint SHA-256: {digest}")
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tokenizer = BertTokenizer(vocab_file=str(ASSETS / "roberta/vocab.txt"), do_lower_case=True)
    params = SimpleNamespace(tokenizer=tokenizer, embed=768, hidden_size=config["hidden_size"],
                             num_layers=1, dropout=0.4, dropout2=0.4, num_classes=len(config["labels"]))
    model = Model(params, bert_config=BertConfig(str(ASSETS / "roberta/config.json")),
                  sbert_config=BertConfig(str(ASSETS / "sbert/config.json")))
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()
    torch.manual_seed(args.seed)  # Reset immediately before evaluation, including CUDA.
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            inputs = []
            masks = []
            for col in (1, 2):
                encoded = [encode_text(tokenizer, row[col], config["pad_size"]) for row in batch]
                inputs.append(torch.tensor([e[0] for e in encoded], device=device))
                masks.append(torch.tensor([e[2] for e in encoded], device=device))
            logits, _ = model(*inputs, *masks)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            print(f"{args.dataset}: scored {len(predictions)}/{len(rows)} pairs",
                  file=sys.stderr, flush=True)
    details = {"checkpoint_sha256": digest, "seed": args.seed, "batch_size": args.batch_size,
               "device": str(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()}
    return predictions, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CONFIGS, required=True)
    parser.add_argument("--scope", choices=["all", "legacy128"], default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions", type=Path, help="Score archived CSV rather than a checkpoint")
    mode.add_argument("--rule", choices=["comment", "reply", "agreement"], help="Zhihu sentiment rule")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True, help="New directory for predictions and metrics")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.out.exists():
        parser.error("Output directory already exists. Choose a new --out.")
    config = CONFIGS[args.dataset]
    rows = test_rows(config, args.scope)
    if args.predictions:
        predictions = archived_predictions(args.predictions, rows)
        details = {"method": "archived_predictions", "file": args.predictions.name}
    elif args.rule:
        if args.dataset != "zhihu":
            parser.error("The published sentiment rules specify the binary Zhihu task only.")
        predictions = [int(row[3] != row[4]) if args.rule == "agreement" else
                       1 - row[3 if args.rule == "comment" else 4] for row in rows]
        details = {"method": f"rule_{args.rule}"}
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
        predictions, details = checkpoint_predictions(args, config, rows)
        details["method"] = "full_CIMDL"
    metrics = score(rows, predictions, config["labels"])
    result = {"dataset": args.dataset, "scope": args.scope, "test_sha256_lf": config["test_sha256"],
              "python": platform.python_version(), **details, **metrics}
    if details["method"] == "full_CIMDL":
        ref = config["reported"]
        values = [metrics["accuracy"], metrics["macro_f1"], *metrics["per_class_f1"]]
        target = [ref["accuracy"], ref["macro_f1"], *ref["per_class_f1"]]
        result["published_reference"] = ref
        result["matches_report_at_2_decimals"] = [round(v, 2) for v in values] == target
    args.out.mkdir(parents=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["line_id", "prediction"])
        writer.writerows((row[0], pred) for row, pred in zip(rows, predictions))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    (args.out / "metrics.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
