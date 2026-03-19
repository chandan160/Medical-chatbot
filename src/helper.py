from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
from langchain import embeddings
from langchain_huggingface import HuggingFaceEmbeddings



#Extract text from PDF files
def load_pdf_files(data):
  loader = DirectoryLoader(
      data,
      glob="*.pdf",
      loader_cls=PyPDFLoader
  )
  documents = loader.load()
  return documents


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(Document(
            page_content=doc.page_content,
            metadata={"source": src}
        ))
    return minimal_docs  # ✅ Fixed variable name


# Split the document into smaller chunks

def text_split(minimal_docs):
  text_splitter = RecursiveCharacterTextSplitter(
      chunk_size=500,
      chunk_overlap=20,
  )
  text_chunk = text_splitter.split_documents(minimal_docs)
  return text_chunk


def download_embeddings():
  model_name = "sentence-transformers/all-MiniLM-L6-v2"
  embeddings = HuggingFaceEmbeddings(model_name=model_name)
  return embeddings

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


