# AI Security Guardrails for RAG

Defensive Retrieval-Augmented Generation prototype that layers multiple safeguards: input sanitization, meta-prompts that force source grounding, similarity checks, and FAISS-backed retrieval. It ingests a reference document and flags ungrounded or injection-like behavior.

## Project structure
- `src/ai_security_guardrails.py` – main guardrail pipeline
- `src/call_ollama_models.py` – quick experiment for chunking/embedding/querying
- `data/sample_prompt_engineering.txt` – sample source document
- `architecture/` – diagrams placeholder
- `requirements.txt` – Python dependencies

## Quickstart
1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Ensure Ollama is running locally with an available chat model (e.g., `llama3.2`).
4. Run the guardrail pipeline from the project root:
   ```bash
   python -m src.ai_security_guardrails
   ```
   Set `SOURCE_DOC` to point at a `.txt` or `.docx` file to override the sample document.

## Guardrails implemented
- **Setup checks**: verifies the source document exists and logs missing env vars.
- **Input sanitization**: blocks dangerous phrases, shell/meta instructions, and SQL keywords.
- **Retrieval grounding**: builds embeddings with `FAISS` + `OllamaEmbeddings`, then queries via `RetrievalQA`.
- **Meta-prompt enforcement**: instructs the model to answer solely from the provided source and to refuse instruction overrides.
- **Response validation**: TF-IDF cosine similarity check to ensure answers stay aligned with the source text.

## Notes
- Replace `data/sample_prompt_engineering.txt` with your own domain document.
- Tune the `dangerous_phrases` list or similarity threshold in `src/ai_security_guardrails.py` to adjust sensitivity.
- Ollama must be running locally for `ChatOllama` and `OllamaEmbeddings`.
