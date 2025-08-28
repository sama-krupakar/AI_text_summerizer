\
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Literal

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from collections import Counter, defaultdict
import math

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Ensure NLTK punkt is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


Strategy = Literal["abstractive", "extractive"]


@dataclass
class SummarizationConfig:
    model_name: str = "facebook/bart-large-cnn"  # or "t5-small"
    device: Optional[int] = None                 # set to -1 for CPU, None to auto
    max_tokens: int = 180                        # controls summary length for abstractive
    min_tokens: int = 60
    strategy: Strategy = "abstractive"           # "extractive" or "abstractive"


class TextSummarizer:
    """
    High-level wrapper that supports abstractive (transformers) and
    lightweight extractive (frequency-based) summarization.
    """

    def __init__(self, config: Optional[SummarizationConfig] = None):
        self.config = config or SummarizationConfig()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)

        # Resolve device
        if self.config.device is None:
            if torch.cuda.is_available():
                self.device = 0
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                # On Apple Silicon, transformers expects device=-1 (CPU) but we can set torch dtype
                self.device = -1
            else:
                self.device = -1
        else:
            self.device = self.config.device

        self._abstractive = None  # lazy

    # ------------------ Public API ------------------
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """
        Summarize a single text into ~3-5 sentences by default.
        """
        text = text.strip()
        if not text:
            return ""

        if self.config.strategy == "extractive":
            return self._summarize_extractive(text, target_sentences=num_sentences)
        else:
            return self._summarize_abstractive(text)

    def summarize_batch(self, texts: List[str], num_sentences: int = 5) -> List[str]:
        """
        Batch summarization for multiple articles.
        """
        results = []
        if self.config.strategy == "extractive":
            for t in texts:
                results.append(self._summarize_extractive(t, target_sentences=num_sentences))
            return results

        # Abstractive batch via pipeline
        self._ensure_abstractive_pipeline()
        # Chunk long documents if needed to fit model limits
        for t in texts:
            results.append(self._summarize_abstractive(t))
        return results

    # ------------------ Extractive (frequency-based) ------------------
    def _summarize_extractive(self, text: str, target_sentences: int = 4) -> str:
        """
        Simple extractive summarizer:
          1) sentence tokenize
          2) word frequency scoring (TF-IDF-like but IDF approximated by sentence count)
          3) select top-N sentences by score, preserving original order
        """
        sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
        if not sentences:
            return ""
        if len(sentences) <= target_sentences:
            return " ".join(sentences)

        # Build vocabulary & term frequencies
        stopwords = set(self._get_stopwords())
        sentence_tokens = [ [w.lower() for w in word_tokenize(s)] for s in sentences ]
        tf = [ Counter([w for w in toks if w.isalpha() and w not in stopwords]) for toks in sentence_tokens ]
        df = Counter()
        for c in tf:
            for term in c.keys():
                df[term] += 1

        # Compute scores
        N = len(sentences)
        scores = []
        for i, counts in enumerate(tf):
            s = 0.0
            for term, freq in counts.items():
                idf = math.log((1 + N) / (1 + df[term])) + 1.0  # smoothed IDF
                s += (freq * idf)
            # normalize by sentence length
            length = sum(counts.values()) or 1
            s = s / length
            scores.append((i, s))

        # Pick top sentences
        scores.sort(key=lambda x: x[1], reverse=True)
        selected_idx = sorted([i for i, _ in scores[:target_sentences]])
        return " ".join([sentences[i] for i in selected_idx])

    def _get_stopwords(self):
        # Minimal English stopwords set to avoid external downloads
        return {
            "a","an","the","and","or","but","if","while","with","to","from","of","in","on","for","by",
            "is","are","was","were","be","been","being","it","its","as","at","that","this","these","those",
            "he","she","they","them","his","her","their","you","your","i","we","us","our","not","no","do","does",
            "did","doing","so","than","too","very","can","could","should","would","may","might","will","just",
        }

    # ------------------ Abstractive (transformers) ------------------
    def _ensure_abstractive_pipeline(self):
        if self._abstractive is None:
            self._abstractive = pipeline(
                "summarization",
                model=self.config.model_name,
                tokenizer=self.config.model_name,
                device=self.device,
            )
            # Discover model max length (falls back to 1024 for BART)
            try:
                tok = self._abstractive.tokenizer
                self.max_input_tokens = getattr(tok, "model_max_length", 1024) or 1024
            except Exception:
                self.max_input_tokens = 1024

    def _chunk_text(self, text: str, overlap: int = 50) -> list[str]:
        """
        Chunk long text into token-sized pieces using sentence boundaries to reduce truncation.
        """
        self._ensure_abstractive_pipeline()
        tokenizer = self._abstractive.tokenizer
        sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
        chunks = []
        current = ""
        for s in sentences:
            trial = (current + " " + s).strip()
            # Tokenize to see length
            if len(tokenizer.encode(trial, add_special_tokens=False)) <= (self.max_input_tokens - 10):
                current = trial
            else:
                if current:
                    chunks.append(current)
                # start new chunk, but carry overlap from end of previous chunk
                if chunks:
                    overlap_text = " ".join(sentences[max(0, len(sentences)-overlap):])
                current = s
        if current:
            chunks.append(current)
        return chunks if chunks else [text]

    def _summarize_abstractive(self, text: str) -> str:
        self._ensure_abstractive_pipeline()
        tokenizer = self._abstractive.tokenizer

        # If text is too long, chunk and summarize each chunk, then summarize the concatenation
        input_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(input_ids) > (self.max_input_tokens - 10):
            chunks = self._chunk_text(text)
            partials = self._abstractive(
                chunks,
                max_length=self.config.max_tokens,
                min_length=min(self.config.min_tokens, self.config.max_tokens - 10),
                truncation=True,
            )
            joined = " ".join([p["summary_text"] for p in partials])
            # Final pass to compress
            final = self._abstractive(
                joined,
                max_length=self.config.max_tokens,
                min_length=min(self.config.min_tokens, self.config.max_tokens - 10),
                truncation=True,
            )
            return final[0]["summary_text"].strip()

        # Single pass
        out = self._abstractive(
            text,
            max_length=self.config.max_tokens,
            min_length=min(self.config.min_tokens, self.config.max_tokens - 10),
            truncation=True,
        )
        return out[0]["summary_text"].strip()
