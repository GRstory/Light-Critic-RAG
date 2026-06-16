import os

from dotenv import load_dotenv

load_dotenv()

_LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:e4b")
_CRITIC_MODEL = os.getenv("CRITIC_MODEL", "hf.co/mradermacher/RAG-Critic-3B-GGUF:Q4_K_M")
_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
_EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
_EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
_WORKING_DIR = os.getenv("WORKING_DIR", "./storage")
_MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "3"))
