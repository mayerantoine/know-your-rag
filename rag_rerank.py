# ── Standard library ────────────────────────────────────────────────────────
import os
import re
import string
from typing import List, Dict, Optional, Tuple

# ── Third-party ─────────────────────────────────────────────────────────────
from openai import OpenAI
from pydantic import BaseModel, Field
from rerankers import Reranker
from dotenv import load_dotenv

# ── Local modules ────────────────────────────────────────────────────────────
from vectorstore import VectorStoreAbstract


class RerankConfig:
    """Configuration for NaiveRAG with reranking."""

    def __init__(
        self,
        collection_filter: str = 'pcd',
        top_k_retrieve: int = 100,
        top_rerank: int = 3,
        reranker_model: str = 'colbert',
        model_name: Optional[str] = None,
        verbose: bool = True,
    ):
        self.collection_filter = collection_filter
        self.top_k_retrieve = top_k_retrieve
        self.top_rerank = top_rerank
        self.reranker_model = reranker_model
        self.verbose = verbose

        load_dotenv(override=True)
        if model_name is None:
            provider = os.getenv("DEFAULT_LLM_PROVIDER", "openai").lower()
            if provider == "openai":
                self.model_name = os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini")
            elif provider == "anthropic":
                self.model_name = os.getenv("DEFAULT_LLM_MODEL", "claude-3-5-sonnet")
            else:
                self.model_name = os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini")
        else:
            self.model_name = model_name


class NaiveRAG:
    """
    Naive RAG system with ColBERT reranking.

    Retrieves top-k chunks via semantic search, reranks with ColBERT,
    then generates an answer with a single LLM call — no agentic loop.

    Usage:
        vs = VectorStoreAbstract(...)
        vs.initialize_store()
        rag = NaiveRAG(vector_store=vs)
        answer = rag.ask_question("What are the risk factors for diabetes?")
    """

    def __init__(
        self,
        vector_store: VectorStoreAbstract,
        config: Optional[RerankConfig] = None,
    ):
        self.vectorstore = vector_store
        self.config = config or RerankConfig()
        self._reranker = None
        self._llm_client = None

    @property
    def reranker(self) -> Reranker:
        """Lazy initialization of ColBERT reranker (expensive to load)."""
        if self._reranker is None:
            if self.config.verbose:
                print(f"Loading reranker: {self.config.reranker_model}...")
            self._reranker = Reranker(self.config.reranker_model)
        return self._reranker

    @property
    def llm_client(self) -> OpenAI:
        """Lazy initialization of OpenAI client."""
        if self._llm_client is None:
            self._llm_client = OpenAI()
        return self._llm_client

    def _rerank(self, query: str, chunks: List[Dict]) -> List[str]:
        """Rerank retrieved chunks with ColBERT, return top-rerank cleaned texts."""
        texts = [c['content'] for c in chunks]
        ranked = self.reranker.rank(query, texts)
        top = sorted(
            [(r.text, r.score) for r in ranked],
            key=lambda x: x[1],
            reverse=True,
        )[:self.config.top_rerank]
        # Strip punctuation and newlines for cleaner prompts
        return [
            re.sub(f"[{re.escape(string.punctuation)}]", "", doc[0]).replace("\n", " ")
            for doc in top
        ]

    def _generate_answer(self, question: str, context_chunks: List[str]) -> str:
        """Generate an answer from reranked context chunks via a single LLM call."""
        context = "\n\n".join(context_chunks)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a senior research assistant. Answer the question below "
                    "using only the provided context. If the context is insufficient, "
                    "reply 'I cannot answer'. Answer in an unbiased, scholarly tone."
                ),
            },
            {
                "role": "user",
                "content": f"## Context:\n{context}\n\n## Question:\n{question}",
            },
        ]
        response = self.llm_client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
        )
        return response.choices[0].message.content

    def ask_question(self, question: str) -> Tuple[str, Dict]:
        """
        Answer a research question using retrieve → rerank → generate.

        Args:
            question: The research question to answer.

        Returns:
            Tuple of (answer, status) where status contains retrieval counts.
        """
        if self.config.verbose:
            print(f"🟢 [Retrieve] Searching for: {question}")

        chunks = self.vectorstore.semantic_search(
            query=question,
            k=self.config.top_k_retrieve,
        )

        if self.config.verbose:
            print(f"🟢 [Retrieve] Retrieved {len(chunks)} chunks, reranking to top {self.config.top_rerank}...")

        top_chunks = self._rerank(question, chunks)

        if self.config.verbose:
            print(f"🟡 [Answer] Generating answer from {len(top_chunks)} chunks...")

        answer = self._generate_answer(question, top_chunks)

        status = {
            'retrieved': len(chunks),
            'reranked': len(top_chunks),
        }

        if self.config.verbose:
            print(f"🟢 [Answer] Done. Retrieved={status['retrieved']} Reranked={status['reranked']}")

        return answer, status

    def ask_questions_batch(self, questions: List[str]) -> List[Tuple[str, str, Dict]]:
        """
        Answer a list of questions. Returns List[(question, answer, status)].

        Useful for running evaluation datasets from the notebook.
        """
        try:
            from tqdm.notebook import tqdm
            iterator = tqdm(questions, desc="NaiveRAG answering", unit="question")
        except ImportError:
            iterator = questions

        results = []
        for question in iterator:
            answer, status = self.ask_question(question)
            results.append((question, answer, status))
        return results
