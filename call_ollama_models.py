
import os
from docx import Document
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS

# ✔ A script that loads a document, chunks it, embeds it, and prints similar chunks
load_dotenv()   
# ✔ A script that loads a document, chunks it, embeds it, and prints similar chunks
#load document
docx_path = os.path.expanduser('~/Downloads/JD_Automation_AIML_Engineer_Lead 1.docx')
embeddings = OllamaEmbeddings(model="qwen3-embedding:4b")

def read_docx(file_path):
    doc = Document(file_path)
    return "\n".join([paragraph.text for paragraph in doc.paragraphs])

document = read_docx(docx_path)

#chunk document

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_text(document)

#embed document
vector_store = FAISS.from_texts(
    texts=chunks,
    embedding=embeddings,

)

#query document

# query = "I have a 30 min interview  with a Program Manager for this position. What questions would they ask me?"

# query = "What chunks in the document are simular? Format the return as a list of chunks in json."

def query_vector_store(query):
    retriever = vector_store.as_retriever()
    chain = RetrievalQA.from_chain_type(llm=ChatOllama(model="llama3.2"), retriever=retriever)
    response = chain.invoke(query)
    return response["result"]


print(query_vector_store(query))