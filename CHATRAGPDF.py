
##RAG Q&A Conversation with PDF INCLUDING CHAT HISTORY

import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables.history import RunnableWithMessageHistory
import os

from dotenv import load_dotenv
load_dotenv()

os.environ["HUGGING_FACE_KEY"] = os.getenv("HUGGING_FACE_KEY")
embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

##STREAMLIT APP
st.title("Conversational RAG with PDF uploads and chaat history")
st.write("Upload Pdf's and chat with their conteent")

##Imput GROQ API KEEY
api_key = st.text_input("Enter your GROQ API key:", type= "password")

##Check if GROQ API KEY PROVIDED
if api_key:
    llm = ChatGroq(groq_api_key = api_key, model_name = "Gemma2-9b-It")

    session_id = st.text_input("Seession ID" , value = "default_session")

##Statefully  manage chat History
    if 'store' not in st.session_state:
        st.session_state.store = {}
    
    upload_files = st.file_uploader("Choose a pdf file" , typee = "pdf", accept_multiple_files=False)

    ##Process Uploaded files

    if upload_files:
        documents = []
        for upload_file in upload_files: 
            temppdf = f"./temp.pdf"    ##When we upload our file we must savee it temporarily
            with open( temppdf, "wb") as file:
                file.write(upload_file.getvalue())
                file_name = upload_file.name

            loader = PyPDFDirectoryLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)

    ##SPLIT AND CREATE EEMBEDDINGS FOR THEE DOCUMENTS
        text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 500)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(documents = splits, embedding = embeddings)
        retriever =   vectorstore.as_retriever()

    ##Context prompt
        context_system_prompt = (
        "Given a chat history and the latest user question"
        "which might reeference context in the chat history"
        "formulate a standalone question which can bee understood"
        "without the chat bistory. Do not answer the question just rfeormulate it if neeeded and otherwise reeturn it"
        )
    
        context_prompt = (
        [
            ("system",  context_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, context_prompt)
    
    ##Answer question 

        system_prompt = (
        "You are an assistant fro question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, say that you don't know"
        "Usse three sentencee max and keep the answer concise"

        "{context}")
    
        qa_prompt = ChatPromptTemplate.from_message(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human" , "{input}")
        ])

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session:str) -> BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]= ChatMessageHistory()
            return st.session_state.store[session_id] 
    
        conversation_ragcahin = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key= "input", 
            history_messages_key= "chathistory",
            output_messages_key= "answer"
        )

        user_input = st.text_input("Your question:")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversation_ragcahin.invoke(
                {
                    "input": user_input
                },
                config = {
                    "configurable" : {"session_id": session_id}
                }
            )
            st.write(st.session_state.store)
            st.success("Assistant:", response['answer'])
            st.write("Chat history:", session_history.messages)

else:
    st.warning("Please enter GROQ API Key")