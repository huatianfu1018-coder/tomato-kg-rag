# -*- coding: utf-8 -*-
"""
BGE-M3 稠密向量编码器（ONNX 推理后端，不依赖 torch）。

- 权重：models/bge-m3/onnx（官方 BAAI/bge-m3 导出，句子向量 1024 维，已内置 pooling）。
- 输出 L2 归一化，余弦相似度等于点积。
- 单例懒加载；加载失败时 available=False，由检索层回退到 BM25。
"""
import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(_ROOT, "models", "bge-m3", "onnx")


class BgeM3Embedder:
    def __init__(self, model_dir=None, max_length=512, providers=None):
        self.model_dir = model_dir or DEFAULT_MODEL_DIR
        self.max_length = max_length
        self.providers = providers or ["CPUExecutionProvider"]
        self._sess = None
        self._tok = None
        self.available = False
        self.error = None
        self._load()

    def _load(self):
        try:
            self._tok = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
            self._tok.enable_padding(pad_id=1, pad_type_id=0)
            self._tok.enable_truncation(max_length=self.max_length)
            self._sess = ort.InferenceSession(
                os.path.join(self.model_dir, "model.onnx"),
                providers=self.providers,
            )
            self.available = True
        except Exception as e:  # 模型缺失/后端异常：交由上层回退
            self.error = f"{type(e).__name__}: {e}"
            self.available = False

    def encode(self, texts, batch_size=16):
        """返回 [N, 1024] L2 归一化向量；不可用时返回 None。

        分批送入 ONNX：单批注意力矩阵随 batch×长度增长，一次性编码全量文档会
        使内存失控，故按 batch_size 逐批推理后拼接。
        """
        if not self.available:
            return None
        texts = list(texts)
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        vecs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = self._tok.encode_batch(chunk)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            out = self._sess.run(
                ["sentence_embedding"],
                {"input_ids": ids, "attention_mask": mask},
            )[0]
            vecs.append(np.asarray(out, dtype=np.float32))
        out = np.concatenate(vecs, axis=0)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    def encode_one(self, text):
        v = self.encode([text])
        return None if v is None else v[0]
