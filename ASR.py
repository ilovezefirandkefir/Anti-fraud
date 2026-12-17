"""Read one call per CSV or transcribe a folder of PCM WAV recordings."""
import json
import wave
from pathlib import Path

import pandas as pd


def read_text(file):
    frame = pd.read_csv(file, keep_default_na=False, dtype=str)
    if "text" not in frame:
        raise ValueError(f"{file}: нет столбца text")
    text = " ".join(frame.text).strip()
    if not text:
        raise ValueError(f"{file}: пустая расшифровка")
    return text


def build_dataset(fraud_folder, not_fraud_folder):
    rows = []
    for folder, label in [(fraud_folder, 1), (not_fraud_folder, 0)]:
        files = sorted(Path(folder).glob("*.csv"))
        if not files:
            raise ValueError(f"{folder}: нет CSV")
        for file in files:
            rows.append({"text": read_text(file), "class": label})
    return pd.DataFrame(rows)


def transcribe(folder, model_path):
    from vosk import Model, KaldiRecognizer

    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"{folder}: нет WAV")
    model = Model(str(model_path))
    for file in files:
        with wave.open(str(file), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
                raise ValueError(f"{file}: требуется моно PCM 16 бит")
            recognizer = KaldiRecognizer(model, audio.getframerate())
            parts = []
            while data := audio.readframes(4000):
                if recognizer.AcceptWaveform(data):
                    parts.append(json.loads(recognizer.Result()).get("text", ""))
            parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
            text = " ".join(parts).strip()
            if not text:
                raise ValueError(f"{file}: речь не распознана")
            yield file.name, text
