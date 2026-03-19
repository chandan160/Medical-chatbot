from dotenv import load_dotenv
import os
from src.helper import load_pdf_files, filter_to_minimal_docs, text_split, download_embeddings
from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMENI_API_KEY = os.getenv("GEMINI_API_KEY")


extracted_data = load_pdf_files(data = "data/")
filter_data = filter_to_minimal_docs(extracted_data)
text_chunk = text_split(filter_data)
embeddings = download_embeddings()


pincone_api_key = PINECONE_API_KEY
pc = Pinecone(api_key=pincone_api_key)
index_name = "medical-chatbot"

if index_name not in pc.list_indexes():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec = ServerlessSpec(cloud="aws", region = "us-east-1")
    )       

index = pc.Index(index_name=index_name)

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunk,
    embedding=embeddings,
    index_name=index_name
)
