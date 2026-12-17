import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from ASR import transcribe
from get_features import signals
from main import predict, read_calls


class PipelineTests(unittest.TestCase):
    def test_context(self):
        self.assertEqual(signals("Кодекс банка и банка")["secret"], 0)
        self.assertEqual(signals("Назовите КОД из СМС")["secret+request"], 2)
        self.assertEqual(signals("назовите " + "да " * 13 + "код")["secret+request"], 0)
        self.assertEqual(signals("счёт")["account"], 1)

    def test_submission_labels(self):
        calls = read_calls(Path(__file__).with_name("example.csv"))
        model = Mock()
        model.predict_proba.return_value = np.array([[0.5, 0.5], [0.8, 0.2]])
        self.assertEqual(predict(model, calls, 0.5).label.tolist(), [0, 1])
        calls.loc[0, "text"] = "..."
        with self.assertRaises(ValueError):
            predict(model, calls, 0.5)

    def test_audio_chunks_and_tail(self):
        vosk = Mock()
        recognizer = vosk.KaldiRecognizer.return_value
        recognizer.AcceptWaveform.side_effect = [True, False]
        recognizer.Result.return_value = '{"text":"первый"}'
        recognizer.FinalResult.return_value = '{"text":"второй"}'
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, vosk=vosk):
            with wave.open(str(Path(folder) / "call.wav"), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(bytes(16000))
            self.assertEqual(list(transcribe(folder, "model")), [("call.wav", "первый второй")])


if __name__ == "__main__":
    unittest.main()
