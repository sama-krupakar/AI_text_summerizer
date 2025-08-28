# AI-powered Text Summarizer

A Python application that summarizes large texts using modern NLP. It supports **abstractive** summarization with a pre-trained Transformer (default: `facebook/bart-large-cnn`) and a fast **extractive** fallback. Includes a CLI and a Streamlit web app, batch processing, and optional ROUGE evaluation.

## Features
- Abstractive summarization with Transformers (`facebook/bart-large-cnn`, `t5-small`).
- Extractive summarization (frequency-based) as a lightweight option.
- Batch summarization for multiple articles.
- Web interface via Streamlit.
- Optional evaluation with ROUGE scores.
- Clean, modular code: `summarizer.py` used by both CLI and app.

## Quickstart

### 1) Setup
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> PyTorch will install CPU by default. If you have a GPU (CUDA), follow PyTorch's official instructions to install the correct build, then `pip install transformers` again if needed.

### 2) Run the CLI
Summarize a single file and print to console:
```bash
python main.py -i samples/article.txt
```

Write the summary to a file:
```bash
python main.py -i samples/article.txt -o summary.txt
```

Batch mode (multiple files) and save all summaries:
```bash
python main.py --batch data/doc1.txt data/doc2.txt --output out_summaries/
```

Switch model / strategy:
```bash
# Abstractive with T5
python main.py -i doc.txt --model t5-small --strategy abstractive

# Extractive (no transformer needed)
python main.py -i doc.txt --strategy extractive --sentences 4
```

### 3) Run the Web App (Streamlit)
```bash
streamlit run app_streamlit.py
```
Paste text (or upload a .txt), select strategy/model in the sidebar, and click **Summarize**. For batch input, separate articles with a line containing exactly `---`.

## File Overview
- `summarizer.py` – core summarization logic (abstractive + extractive).
- `main.py` – CLI entry point.
- `app_streamlit.py` – Streamlit UI.
- `evaluation.py` – ROUGE evaluation helper.
- `requirements.txt` – dependencies.
- `README.md` – this guide.

## Notes on Models & Approach

### Abstractive (Transformers)
Default model is **BART Large CNN (`facebook/bart-large-cnn`)**, a seq2seq transformer fine-tuned for summarization. It rewrites content (abstraction). We also expose **`t5-small`** for a lighter, faster option (lower quality). Texts longer than the model's maximum input length are **chunked by sentence**, summarized per chunk, and then compressed in a final pass.

### Extractive (Frequency-based)
A simple, fast baseline. It scores sentences using smoothed TF-IDF–like weights against a tiny built-in stopword list, then selects the top-N sentences and preserves their original order. This is useful when internet access to download models is restricted or for very resource-constrained environments.

### Evaluation (ROUGE)
`evaluation.py` provides a tiny helper to compute average ROUGE-1/2/L F1 across a set of reference summaries and model outputs.

## Tips
- For best quality, use abstractive with `facebook/bart-large-cnn`.
- If you hit max length errors, the code automatically chunks long inputs.
- Use `--cpu` to force CPU. GPU is auto-detected if available.
- For non-English texts, consider swapping to a multilingual summarization model (e.g., `google/mt5-small`).

## License
MIT
