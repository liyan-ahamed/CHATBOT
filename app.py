import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline

from transformers import pipeline


st.title("Academic RAG Assistant")
st.write("""
You can ask questions about the academic guide, including:

• Exam dates for subjects  
• Assignment deadlines  
• Syllabus topics for each subject  
• Project submission dates  
• Instructor information  

""")

loader = TextLoader("content.txt")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
docs = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore=FAISS.from_documents(docs,embeddings)
retriever=vectorstore.as_retriever()
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=50
)
 
llm = HuggingFacePipeline(pipeline=generator)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)
user_question = st.chat_input("Ask a question about the syllabus..")
if user_question:
    st.chat_message("user").write(user_question)
    response = qa_chain.run(user_question)
    st.chat_message("assistant").write(response)