# rag_chain.py
from langchain_community.vectorstores import FAISS
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import LLMChain
from model_loader import load_local_qwen
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

def create_rag_and_summary_chains():
    # Load local LLM
    local_llm = load_local_qwen()

    # Load FAISS vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("vectorstore/faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Memory for chat continuity
    '''memory = ConversationBufferWindowMemory(
    k=3,
    memory_key="recent_history",
    return_messages=True
)'''
    memory = None
    # Prompts
    #Chat History:
    #{chat_history}
    qa_prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Use the following context and previous conversation to answer.
    If not sure, say you don't know.

    Context:
    {context}

    Question:
    {input}

    Answer:
    """)

    summary_prompt = ChatPromptTemplate.from_template("""
    You are a summarization assistant. Summarize the following context based on the conversation so far.

    Input:
    {input}

    Summary:
    """)

    # Combine chains
    from langchain_classic.llms import HuggingFacePipeline
    #from langchain_huggingface import HuggingFacePipeline
    llm = HuggingFacePipeline(pipeline=local_llm)
    # For Q&A
    from langchain_core.output_parsers import StrOutputParser
    qa_chain = qa_prompt | llm | StrOutputParser()

    # For Summarization
    summary_chain = summary_prompt | llm | StrOutputParser()

    # Combine Q&A with retriever (RAG)
    retrieval_chain = create_retrieval_chain(retriever, qa_chain)
    #qa_chain = LLMChain(llm=llm, prompt=qa_prompt, memory=memory)
    #summary_chain = LLMChain(llm=llm, prompt=summary_prompt, memory=memory)
    # --- 6. Create Retrieval Chain for Q&A ---
    #retrieval_chain = create_retrieval_chain(retriever, qa_chain)
    
    return retrieval_chain, summary_chain, memory, retriever
