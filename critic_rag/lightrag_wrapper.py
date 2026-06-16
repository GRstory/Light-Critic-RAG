import asyncio
from pathlib import Path

import numpy as np
import ollama as ollama_client
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc

from .config import (
    _EMBED_DIM,
    _EMBED_MODEL,
    _LLM_MODEL,
    _OLLAMA_HOST,
    _WORKING_DIR,
)


async def _embed(texts: list[str], **_) -> np.ndarray:
    """ollama_embed의 1024-dim 데코레이터 검증을 우회하는 직접 임베딩 함수."""
    client = ollama_client.AsyncClient(host=_OLLAMA_HOST)
    results = []
    for text in texts:
        resp = await client.embeddings(model=_EMBED_MODEL, prompt=text)
        results.append(resp.embedding)
    return np.array(results, dtype=np.float32)

_embed.embedding_dim = _EMBED_DIM
_embed.max_token_size = 8192


class LightRAGWrapper:
    def __init__(self, working_dir: str | None = None):
        wd = working_dir or _WORKING_DIR
        Path(wd).mkdir(parents=True, exist_ok=True)
        self._rag = LightRAG(
            working_dir=wd,
            llm_model_func=ollama_model_complete,
            llm_model_name=_LLM_MODEL,
            llm_model_kwargs={
                "host": _OLLAMA_HOST,
                "timeout": 300,
                "options": {"num_ctx": 16384},
            },
            embedding_func=EmbeddingFunc(
                embedding_dim=_EMBED_DIM,
                max_token_size=8192,
                func=_embed,
            ),
        )
        asyncio.run(self._rag.initialize_storages())

    def insert_documents(self, paths: list[str]) -> None:
        for p in paths:
            text = Path(p).read_text(encoding="utf-8")
            self._rag.insert(text)
            print(f"[LightRAG] 인덱싱 완료: {p}")

    @staticmethod
    def _strip_refs(text: str) -> str:
        """Remove LightRAG reference sections appended to answers."""
        for marker in ("\n\n### References", "\n\n**References", "\n\nReferences"):
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx]
        return text.strip()

    def query(self, query: str, mode: str = "mix") -> tuple[str, str]:
        """(answer, context) 반환. context는 LightRAG가 실제로 검색한 내용."""
        _common = dict(
            mode=mode,
            top_k=10,
            chunk_top_k=3,
            max_total_tokens=8000,
        )
        context = self._rag.query(query, param=QueryParam(**_common, only_need_context=True))
        answer  = self._rag.query(query, param=QueryParam(
            **_common,
            response_type="Concise factual answer: one short phrase, name, or number only. No sentences.",
        ))
        return self._strip_refs(answer), context
