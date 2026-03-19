from langchain_core.prompts import ChatPromptTemplate

system_prompt = (
"You are an Medical assistant for question-answering tasks."
"Use the follwoing pieces of context to answer the question at the end."
"If you don't know the answer, just say that you don't know, don't try to make up an answer."
"answer concise."
"\n\n"
"{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])