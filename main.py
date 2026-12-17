"""Train locally, then predict on new WAV or CSV calls."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from threadpoolctl import threadpool_limits

from ASR import build_dataset, transcribe
from get_features import normalize, signals
from model import classifier, explain

ROOT = Path(__file__).resolve().parent


def read_calls(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"filename", "text"}.issubset(frame.columns) or frame.empty:
        raise ValueError("Нужен непустой CSV с колонками filename,text")
    return frame[["filename", "text"]].copy()


def predict(model, calls, threshold):
    if not 0 < threshold < 1:
        raise ValueError("Порог должен быть между 0 и 1")
    if calls.filename.str.strip().eq("").any() or calls.filename.duplicated().any():
        raise ValueError("Имена файлов должны быть непустыми и уникальными")
    if calls.text.map(normalize).eq("").any():
        raise ValueError("Обнаружена пустая расшифровка")
    risk = model.predict_proba(calls.text)[:, 1]
    # The competition encodes fraud as 0, training folders use fraud = 1.
    return pd.DataFrame({"filename": calls.filename, "label": (risk < threshold).astype(int),
                         "fraud_score": risk})


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp, sep=";", index=False, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="CSV: filename,text")
    source.add_argument("--wav", type=Path, help="Directory with WAV calls")
    parser.add_argument("--vosk-model", type=Path, default=ROOT / "vosk-model-ru-0.42")
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--report", type=Path, help="Optional risk and feature contributions CSV")
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.report) if p]
    if len(set(outputs)) != len(outputs) or (args.csv and args.csv.resolve() in outputs):
        parser.error("Укажите разные пути для входных и выходных файлов")
    if args.csv:
        calls = read_calls(args.csv)
    else:
        calls = pd.DataFrame(list(transcribe(args.wav, args.vosk_model)), columns=["filename", "text"])
    data = build_dataset(args.data / "Fraud", args.data / "Not_Fraud")
    with threadpool_limits(limits=1):
        fitted = classifier().fit(data.text, data["class"])
        result = predict(fitted, calls, args.threshold)
        if args.report:
            result["risk_factors"] = list(explain(fitted, calls.text))
            result["markers"] = calls.text.map(
                lambda text: ", ".join(f"{key}={n}" for key, n in signals(text).items() if n)
            )
            save(result, args.report)
    save(result[["filename", "label"]], args.output)
    print(f"{args.output}: {len(result)}")


if __name__ == "__main__":
    main()
