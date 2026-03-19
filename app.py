from flask import Flask, render_template, request, jsonify, session
from src.helper import download_embeddings, filter_to_minimal_docs, load_pdf_files, text_split, format_docs
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os
from src.prompt import *


app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMENI_API_KEY = os.getenv("GEMINI_API_KEY")
SECRET_KEY = os.getenv("SECRET_KEY")

os.environ["GOOGLE_API_KEY"] = GEMENI_API_KEY
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

app.secret_key = "SECRET_KEY"

extracted_data = load_pdf_files(data = "data/")
minimal_docs = filter_to_minimal_docs(extracted_data)
text_chunk = text_split(minimal_docs)
embeddings = download_embeddings()

index_name = "medical-chatbot"


docsearch = PineconeVectorStore.from_documents(
    documents=text_chunk,
    embedding=embeddings,
    index_name=index_name
)

retriever = docsearch.as_retriever(search_type = "similarity", search_kwargs={"k": 3})

chatModel = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# LCEL chain - no old chains needed
rag_chain = (
    {
        "context": retriever | format_docs,
        "input": RunnablePassthrough()
    }
    | prompt
    | chatModel
    | StrOutputParser()
)

response = rag_chain.invoke("What is Acromegaly and gigantism?")

@app.route("/", methods=["GET", "POST"])
def index():
    if "history" not in session:
        session["history"] = []
 
    answer = None
    error  = None
    question = None
 
    if request.method == "POST":
        action = request.form.get("action")
 
        if action == "clear":
            session["history"] = []
 
        else:
            question = request.form.get("question", "").strip()
            if question:
                try:
                    # ── Invoke RAG chain with the user's question ──
                    answer = rag_chain.invoke(question)
 
                    # Save to session history
                    session["history"].append({"role": "user",      "content": question})
                    session["history"].append({"role": "assistant",  "content": answer})
                    session.modified = True
 
                except Exception as e:
                    error = str(e)
            else:
                error = "Please enter a question."
 
    return render_template(
        "chat.html",
        history=session.get("history", []),
        answer=answer,
        question=question,
        error=error,
        sources=[],   # populate this if your chain also returns source docs
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port = 8080,debug=True)