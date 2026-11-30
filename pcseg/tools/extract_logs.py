"""Extract per-round and final test metrics from Pointcept train.log files into CSVs."""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

N = r"(\d+\.\d+)"  # a decimal number (avoids the trailing "." in Pointcept logs)

ROUND_VAL = re.compile(
    rf"Val result: mIoU/macroF1/mAcc/mPrecision/allAcc {N}/{N}/{N}/{N}/{N}"
)
ROUND_CLS = re.compile(rf"Class_\d+-(\w+) Metrics: IoU={N}")
TRAIN_LOSS = re.compile(rf"Train result: loss: {N}")
TEST_VAL = re.compile(rf"Val result: mIoU/mAcc/allAcc {N}/{N}/{N}")
TEST_CLS = re.compile(rf"Class_\d+ - (\w+) Result: iou/accuracy {N}/{N}")


def parse_log(log):
    """Return (round, test): one dict per eval round, and the final test dict (or None)."""
    rounds, cur = [], {}
    test: dict[str, float] | None = None
    for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
        if m := TRAIN_LOSS.search(line):
            cur = {"round": len(rounds) + 1, "loss": float(m[1])}
        elif m := ROUND_VAL.search(line):
            cur.update(mIoU=float(m[1]), mAcc=float(m[3]), allAcc=float(m[5]))
            rounds.append(cur)
        elif m := ROUND_CLS.search(line):
            cur[f"IoU_{m[1]}"] = float(m[2])
        elif m := TEST_VAL.search(line):
            test = {"mIoU": float(m[1]), "mAcc": float(m[2]), "allAcc": float(m[3])}
        elif m := TEST_CLS.search(line):
            if test is not None:
                test[f"IoU_{m[1]}"] = float(m[2])
                test[f"Acc_{m[1]}"] = float(m[3])
    return rounds, test


STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
ITER_TIME = re.compile(rf"Train: \[\d+/\d+\]\[\d+/\d+\].*?Batch {N}")
MARKS = {
    "Start Training": "train_start",
    "Start Evaluation (Segmentation)": "val_start",
    "Currently Best mIoU": "val_end",
    "Start Precise Evaluation": "test_start",
    "End Evaluation": "test_end",
}


def parse_time(lines):
    """Hours spent on training, per-round validation and final test, from the log timestamps."""
    t, val_s, iters = {}, 0.0, []
    for line in lines:
        if not (m := STAMP.match(line)):
            continue
        now = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
        for key, name in MARKS.items():
            if key in line:
                if name == "val_end":
                    if "val_start" in t:
                        val_s += (now - t.pop("val_start")).total_seconds()
                else:
                    t[name] = now
        if m := ITER_TIME.search(line):
            iters.append(float(m[1]))

    def hours(a, b):
        return (
            round((t[b] - t[a]).total_seconds() / 3600, 3)
            if a in t and b in t
            else None
        )

    total = hours("train_start", "test_start")
    return {
        "train_h": round(total - val_s / 3600, 3) if total is not None else None,
        "val_h": round(val_s / 3600, 3),
        "test_h": hours("test_start", "test_end"),
        "s_per_iter": round(sum(iters) / len(iters), 2) if iters else None,
    }


def log_hours(lines):
    """Hours from the first to the last timestamped line (a standalone test.log)."""
    stamps = [
        datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
        for line in lines
        if (m := STAMP.match(line))
    ]
    return round((stamps[-1] - stamps[0]).total_seconds() / 3600, 3) if stamps else None


def write_csv(path, rows):
    """Write a list of dicts as CSV (columns = union of keys, in first-seen order)."""
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    """Write <exp>/rounds.csv per experiment and one summary CSV of final test results."""
    ap = argparse.ArgumentParser(description="Pointcept train.log -> CSV metrics.")
    ap.add_argument(
        "--exp_root",
        required=True,
        help="folder with exp folders (e.g. Pointcept/exp/mydata)",
    )
    ap.add_argument("--out", required=True, help="summary CSV of final test results")
    args = ap.parse_args()

    summary = []
    for log in sorted(Path(args.exp_root).glob("*/train.log")):
        exp = log.parent
        rounds, test = parse_log(log)
        times = parse_time(
            log.read_text(encoding="utf-8", errors="ignore").splitlines()
        )
        te_log = exp / "train_eval" / "test.log"
        if te_log.exists():
            _, te = parse_log(te_log)
            times["train_eval_h"] = log_hours(
                te_log.read_text(encoding="utf-8", errors="ignore").splitlines()
            )
            times["train_mIoU"] = te["mIoU"] if te else None
        if rounds:
            write_csv(exp / "rounds.csv", rounds)
        if test is None:
            print(f"{exp.name}: {len(rounds)} rounds, no final test yet")
            continue
        present = [
            k for k in test if k.startswith("Acc_") and test[k] > 0
        ]  # classes with GT points
        test["mIoU_present"] = sum(test["IoU_" + k[4:]] for k in present) / max(
            len(present), 1
        )
        summary.append(
            {
                "exp": exp.name,
                "rounds": len(rounds),
                "last_loss": rounds[-1]["loss"] if rounds else None,
                **times,
                **test,
            }
        )
        print(f"{exp.name}: {len(rounds)} rounds, test mIoU {test['mIoU']:.4f} \
                (present classes {test['mIoU_present']:.4f})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, summary)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
