"""Backend ABSA đa mô hình (model1, model2, model3, model3_textcnn).

Chạy:  uvicorn app:app --host 127.0.0.1 --port 8000
Mở:    http://127.0.0.1:8000   (phục vụ luôn index.html nếu nằm cạnh app.py)

Mô hình nào chưa có file trong artifacts/ sẽ báo "chưa sẵn sàng" (HTTP 503),
không làm server dừng. Mỗi mô hình chỉ được nạp vào bộ nhớ khi có yêu cầu đầu tiên.
"""
import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from underthesea import word_tokenize

BASE = Path(__file__).parent
ART = BASE / "artifacts"
DEFAULT_MODEL = "model1"

# check = file dùng để biết mô hình đã được lưu hay chưa
MODELS = {
    "model1": {"label": "Model 1 · TF-IDF + Logistic Regression", "check": ART / "model1" / "absa.joblib"},
    "model2": {"label": "Model 2 · BiLSTM", "check": ART / "model2" / "meta.json"},
    "model3": {"label": "Model 3 · BiLSTM + attention", "check": ART / "model3" / "meta.json"},
    "model3_textcnn": {"label": "Model 3b · TextCNN", "check": ART / "model3_textcnn" / "meta.json"},
}


# ----------------------------------------------------------------- model1
def load_model1():
    import joblib

    b = joblib.load(ART / "model1" / "absa.joblib")
    vec, am, sms = b["vectorizer"], b["aspect_model"], b["sentiment_models"]
    A, S, T = b["ASPECTS"], b["SENTIMENTS"], b["THRESHOLD"]

    def predict(processed):
        X = vec.transform([processed])
        probs = am.predict_proba(X)[0]
        out = {}
        for a, p in zip(A, probs):
            m = sms.get(a)
            if p >= T and m is not None:
                out[a] = S[int(m.predict(X)[0])]
        return out

    return predict


# ------------------------------------------------------------ Keras chung
def _keras_common(name):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    d = ART / name
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    tok = tokenizer_from_json((d / "tokenizer.json").read_text(encoding="utf-8"))

    def encode(processed):
        seq = tok.texts_to_sequences([processed])
        return pad_sequences(seq, maxlen=meta["MAX_LEN"], padding="post", truncating="post")

    return tf, d, meta, encode


# model2, model3_textcnn: một mô hình cảm xúc cho mỗi aspect
def load_per_aspect(name):
    tf, d, meta, encode = _keras_common(name)

    def load(f):
        return tf.keras.models.load_model(str(d / f), compile=False)

    aspect_model = load("aspect_model.keras")
    sms = {a: load(f) for a, f in meta["sentiment_files"].items()}
    A, S, T = meta["ASPECTS"], meta["SENTIMENTS"], meta["THRESHOLD"]

    def predict(processed):
        X = encode(processed)
        probs = aspect_model(X, training=False).numpy()[0]
        out = {}
        for a, p in zip(A, probs):
            m = sms.get(a)
            if p >= T and m is not None:
                out[a] = S[int(np.argmax(m(X, training=False).numpy()[0]))]
        return out

    return predict


# model3: một mô hình cảm xúc dùng chung, nhận [tokens, aspect_id]
@lru_cache(maxsize=1)
def _custom_layers():
    import tensorflow as tf

    class MaskedMaxMeanPool(tf.keras.layers.Layer):
        """Max-pool + mean-pool chỉ trên các vị trí không phải padding."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.supports_masking = True

        def call(self, inputs, mask=None):
            h, tok = inputs
            pad = tf.cast(tf.not_equal(tok, 0), h.dtype)[..., None]
            n = tf.reduce_sum(pad, axis=1)
            mx = tf.reduce_max(h + (1.0 - pad) * -1e9, axis=1) * tf.minimum(n, 1.0)
            mean = tf.reduce_sum(h * pad, axis=1) / tf.maximum(n, 1.0)
            return tf.concat([mx, mean], axis=-1)

        def compute_mask(self, inputs, mask=None):
            return None

    class AspectQueryAttention(tf.keras.layers.Layer):
        """Attention trên chuỗi, với vector aspect làm truy vấn."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.supports_masking = True

        def call(self, inputs, mask=None):
            h, q, tok = inputs
            pad = tf.cast(tf.not_equal(tok, 0), h.dtype)
            d = tf.cast(tf.shape(h)[-1], h.dtype)
            score = tf.einsum("btd,bd->bt", h, q) / tf.sqrt(d)
            score += (1.0 - pad) * -1e9
            a = tf.nn.softmax(score, axis=-1)
            return tf.einsum("bt,btd->bd", a, h)

        def compute_mask(self, inputs, mask=None):
            return None

    return {"MaskedMaxMeanPool": MaskedMaxMeanPool, "AspectQueryAttention": AspectQueryAttention}


def load_shared(name):
    tf, d, meta, encode = _keras_common(name)
    custom = _custom_layers()

    def load(f):
        return tf.keras.models.load_model(str(d / f), custom_objects=custom, compile=False)

    aspect_model = load("aspect_model.keras")
    sent_model = load("sent_model.keras")
    A, S = meta["ASPECTS"], meta["SENTIMENTS"]
    thr = np.broadcast_to(np.array(meta["THRESHOLDS"]), len(A)) 

    def predict(processed):
        X = encode(processed)
        probs = aspect_model(X, training=False).numpy()[0]
        det = [j for j, p in enumerate(probs) if p >= thr[j]]
        if not det:
            return {}
        Xr = np.repeat(X, len(det), axis=0)
        sp = sent_model([Xr, np.array(det, dtype="int32")], training=False).numpy().argmax(1)
        return {A[j]: S[int(s)] for j, s in zip(det, sp)}

    return predict


LOADERS = {
    "model1": load_model1,
    "model2": lambda: load_per_aspect("model2"),
    "model3": lambda: load_shared("model3"),
    "model3_textcnn": lambda: load_per_aspect("model3_textcnn"),
}

_cache = {}
_lock = threading.Lock()


def get_predictor(name):
    if name not in MODELS:
        raise HTTPException(status_code=404, detail=f"Không có mô hình '{name}'.")
    info = MODELS[name]
    if not info["check"].exists():
        rel = info["check"].relative_to(BASE)
        raise HTTPException(
            status_code=503,
            detail=f"{info['label']} chưa sẵn sàng: không thấy {rel}. "
                   "Hãy chạy cell lưu mô hình trong notebook tương ứng.",
        )
    with _lock:
        if name not in _cache:
            try:
                _cache[name] = LOADERS[name]()
            except Exception as e:  # lỗi phiên bản thư viện, file hỏng...
                raise HTTPException(status_code=500, detail=f"Không nạp được {info['label']}: {e}")
    return _cache[name]


# -------------------------------------------------------------------- API
app = FastAPI(title="ABSA điện thoại")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Review(BaseModel):
    text: str
    model: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "default": DEFAULT_MODEL,
        "models": [
            {"id": k, "label": v["label"], "available": v["check"].exists()}
            for k, v in MODELS.items()
        ],
    }


@app.post("/predict")
def predict(review: Review, model: Optional[str] = None):
    name = model or review.model or DEFAULT_MODEL
    text = review.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Nhận xét đang trống.")
    if len(text) > 2000:
        raise HTTPException(status_code=400, detail="Nhận xét quá dài (tối đa 2000 ký tự).")

    fn = get_predictor(name)
    processed = word_tokenize(text.lower().strip(), format="text")
    return {"model": name, "result": fn(processed)}


@app.get("/")
def index():
    page = BASE / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Không thấy index.html cạnh app.py.")
    return FileResponse(page)
