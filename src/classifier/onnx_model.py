import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from src.config import CONFIG

CLASSES = CONFIG["labels"]["classes"]


class OnnxClassifier:
    def __init__(self, model_path, tokenizer_dir, threads: int | None = None, max_len: int = 64):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.max_len = max_len

    def predict_proba(self, titles: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(titles), batch_size):
            enc = self.tok(titles[s:s + batch_size], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="np")
            logits = self.sess.run(None, {k: enc[k].astype(np.int64) for k in self.inputs})[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out)
