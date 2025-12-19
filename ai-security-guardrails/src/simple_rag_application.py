"""Quick experiment script: chunk a document, embed with Ollama, and query via RetrievalQA."""

from pathlib import Path
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOC = PROJECT_ROOT / "data" / "sample_prompt_engineering.txt"


def read_document(file_path: Path) -> str:
    if file_path.suffix.lower() in {".doc", ".docx"}:
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return file_path.read_text(encoding="utf-8")


def build_vector_store(text: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    embeddings = OllamaEmbeddings(model="qwen3-embedding:4b")
    return FAISS.from_texts(texts=chunks, embedding=embeddings)


def main(doc_path: Path = DEFAULT_DOC) -> None:
    if not doc_path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")

    text = read_document(doc_path)
    store = build_vector_store(text)

    query = "What are the core steps of prompt engineering?"
    chain = RetrievalQA.from_chain_type(llm=ChatOllama(model="llama3.2"), retriever=store.as_retriever())
    result = chain.invoke({"query": query})
    print("Query:", query)
    print("Result:\n", result.get("result", "<no result>"))


if __name__ == "__main__":
    main()
