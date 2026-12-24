import os 
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import hashlib
model="models/gemini-embedding-001"
# directory where we save everything
CHROMA_DIR="vector_db"
# where we will save all the transcripts
COLLECTION_NAME="meeting_transcript"
# creating the vector store
# ADDED: same transcript gives the same name, different transcript a different one
def collection_for(transcript: str) -> str:
    return "meeting_" + hashlib.md5(transcript.encode()).hexdigest()[:16]

def embedding_model():
   return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def build_vector_store(transcript:str)->Chroma:
    print("Building Vector Store")
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200
    )
    chunks=splitter.split_text(transcript)
    docs=[
       Document(page_content=chunk,metadata={'chunkindex':i}) for i ,chunk in enumerate( chunks)
    ]
    embeddings=embedding_model()
    vector_store=Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_for(transcript),
        persist_directory=CHROMA_DIR,
    )
    return vector_store

def load_vector_store()->Chroma:
    embeddings=embedding_model()
    vector_store=Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    return vector_store

#top k elements as retrived
def get_retriever(vector_store:Chroma,k: int =4):
    return vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={"k":k,"fetch_k":15,"lambda_mult":0.25},
    )
