"""Recompute report metrics from archived labels and predictions (stdlib only)."""
import csv
import json

from evaluate import CONFIGS, ROOT, archived_predictions, score, test_rows


def check(values, expected, name):
    observed = [round(v, 2) for v in values]
    if observed != list(expected):
        raise ValueError(f"{name}: observed {observed}, expected {expected}")


def display(dataset, source, model, metrics):
    fs = " / ".join(f"{x:.2f}" for x in metrics["per_class_f1"])
    print(f"| {dataset} | {source} | {model} | {metrics['n']} | "
          f"{metrics['accuracy']:.2f} | {metrics['macro_f1']:.2f} | {fs} |")


def main():
    archives = ROOT / "repro" / "llm"
    sources = json.loads((archives / "sources.json").read_text(encoding="utf-8"))
    print("| Dataset | Evidence | Model | N | Accuracy | Macro-F1 | Class F1 (manifest order) |")
    print("|---|---|---|---:|---:|---:|---|")
    for dataset, config in CONFIGS.items():
        labels = config["labels"]
        public = test_rows(config, "legacy128" if dataset == "zhihu" else "all")
        with (archives / f"{dataset}.csv").open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        if [int(r["record"]) for r in records] != list(range(1, len(public) + 1)):
            raise ValueError(f"{dataset}: archival record numbers differ from expected scope")
        gold = [int(r["archive_gold"]) for r in records]
        if any(y not in range(len(labels)) for y in gold):
            raise ValueError(f"{dataset}: invalid archived gold label")
        diffs = [i for i, (row, y) in enumerate(zip(public, gold), 1) if row[-1] != y]
        expected = [254, 255, 350, 539, 626] if dataset == "zhihu" else []
        if diffs != expected:
            raise ValueError(f"{dataset}: unexpected gold discrepancies: {diffs}")
        for model, source in sources[dataset].items():
            pred = [int(r[model]) for r in records]
            metrics = score([(y,) for y in gold], pred, labels)
            ref = source["reference"]
            check([metrics["accuracy"], metrics["macro_f1"], *metrics["per_class_f1"]],
                  [ref["accuracy"], ref["macro_f1"], *ref["per_class_f1"]], model)
            display(dataset, "archived LLM", model, metrics)
        for param in (["all", "legacy128", "all-cpu"] if dataset == "zhihu" else ["all"]):
            path = ROOT / "repro" / "verified" / f"{dataset}-{param}"
            ref = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            rows = test_rows(config, ref["scope"])
            metrics = score(rows, archived_predictions(path / "predictions.csv", rows), labels)
            if any(v != ref[k] for k, v in metrics.items()):
                raise ValueError(f"Saved CIMDL metrics differ: {path.name}")
            display(dataset, f"checkpoint replay ({ref['device']}, {ref['scope']})", "CIMDL", metrics)
    config = CONFIGS["zhihu"]
    rows = test_rows(config, "all")
    for name, predictions, expected in [
        ("comment", [1-r[3] for r in rows], [72.04, 62.43]),
        ("reply", [1-r[4] for r in rows], [72.26, 56.51]),
        ("agreement", [int(r[3] != r[4]) for r in rows], [32.66, 32.40]),
    ]:
        metrics = score(rows, predictions, config["labels"])
        check([metrics["accuracy"], metrics["macro_f1"]], expected, name)
        display("zhihu", "sentiment rule", name, metrics)


if __name__ == "__main__":
    main()
