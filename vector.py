"""Vector store module for restaurant reviews.

This module creates and manages a Chroma vector store for restaurant reviews,
using Ollama embeddings for semantic search capabilities.
"""

from typing import List, Optional
import os
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

def create_documents_from_dataframe(df: pd.DataFrame) -> tuple[List[Document], List[str]]:
    """Create Document objects from a pandas DataFrame of restaurant reviews.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing restaurant review data with columns:
        'Title', 'Review', 'Rating', 'Date'
    
    Returns
    -------
    tuple[List[Document], List[str]]
        A tuple containing:
        - List of Document objects with page content and metadata
        - List of document IDs as strings
    
    Examples
    --------
    >>> df = pd.DataFrame({
    ...     'Title': ['Great Pizza'],
    ...     'Review': ['Amazing taste!'],
    ...     'Rating': [5],
    ...     'Date': ['2024-01-01']
    ... })
    >>> docs, ids = create_documents_from_dataframe(df)
    >>> len(docs)
    1
    """
    documents: List[Document] = []
    ids: List[str] = []
    
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)
    
    return documents, ids


def setup_vector_store(csv_file: str = "realistic_restaurant_reviews.csv", 
                      db_location: str = "./chrome_langchain_db",
                      model_name: str = "mxbai-embed-large") -> tuple[Chroma, VectorStoreRetriever]:
    """Set up and initialize the vector store for restaurant reviews.
    
    Parameters
    ----------
    csv_file : str, optional
        Path to the CSV file containing restaurant reviews, by default "realistic_restaurant_reviews.csv"
    db_location : str, optional
        Directory path for the Chroma database, by default "./chrome_langchain_db"
    model_name : str, optional
        Name of the Ollama embedding model to use, by default "mxbai-embed-large"
    
    Returns
    -------
    tuple[Chroma, VectorStoreRetriever]
        A tuple containing:
        - Chroma vector store instance
        - VectorStoreRetriever configured for similarity search
    
    Examples
    --------
    >>> vector_store, retriever = setup_vector_store()
    >>> results = retriever.invoke("best pizza")
    """
    df: pd.DataFrame = pd.read_csv(csv_file)
    embeddings: OllamaEmbeddings = OllamaEmbeddings(model=model_name)
    
    add_documents: bool = not os.path.exists(db_location)
    
    vector_store: Chroma = Chroma(
        collection_name="restaurant_reviews",
        persist_directory=db_location,
        embedding_function=embeddings
    )
    
    if add_documents:
        documents, ids = create_documents_from_dataframe(df)
        vector_store.add_documents(documents=documents, ids=ids)
    
    retriever: VectorStoreRetriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )
    
    return vector_store, retriever


# Initialize the vector store and retriever
df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents, ids = create_documents_from_dataframe(df)
        
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)