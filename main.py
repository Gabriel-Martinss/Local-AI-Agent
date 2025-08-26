
"""Main application for restaurant review question-answering system.

This module provides an interactive command-line interface for querying
restaurant reviews using a RAG (Retrieval-Augmented Generation) approach
with Ollama LLM and vector similarity search.
"""

from typing import Dict, Any, List
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from vector import retriever


def create_qa_chain(model_name: str = "llama3.2") -> Any:
    """Create a question-answering chain for restaurant reviews.
    
    Parameters
    ----------
    model_name : str, optional
        Name of the Ollama model to use, by default "llama3.2"
    
    Returns
    -------
    Any
        LangChain chain object for question answering
    
    Examples
    --------
    >>> chain = create_qa_chain()
    >>> result = chain.invoke({"reviews": docs, "question": "What's the best pizza?"})
    """
    model: OllamaLLM = OllamaLLM(model=model_name)
    
    template: str = """
    You are an expert in answering questions about a pizza restaurant
    
    Here are some relevant reviews: {reviews}
    
    Here is the question to answer: {question}
    """
    
    prompt: ChatPromptTemplate = ChatPromptTemplate.from_template(template)
    chain = prompt | model
    
    return chain


def get_user_question() -> str:
    """Get user input for restaurant question.
    
    Returns
    -------
    str
        User's question or 'q' to quit
    
    Examples
    --------
    >>> question = get_user_question()
    >>> print(f"User asked: {question}")
    """
    print("\n\n-------------------------------")
    question: str = input("Ask your question (q to quit): ")
    print("\n\n")
    return question


def process_question(question: str, chain: Any) -> str:
    """Process a user question and return the answer.
    
    Parameters
    ----------
    question : str
        The user's question about the restaurant
    chain : Any
        The LangChain question-answering chain
    
    Returns
    -------
    str
        The generated answer based on relevant reviews
    
    Examples
    --------
    >>> chain = create_qa_chain()
    >>> answer = process_question("What's the best pizza?", chain)
    >>> print(answer)
    """
    reviews: List[Document] = retriever.invoke(question)
    result: str = chain.invoke({"reviews": reviews, "question": question})
    return result


def main() -> None:
    """Main function to run the interactive restaurant Q&A system.
    
    This function creates the QA chain and runs an interactive loop
    where users can ask questions about restaurant reviews until
    they choose to quit by entering 'q'.
    
    Examples
    --------
    >>> main()
    # Starts interactive session
    """
    chain = create_qa_chain()
    
    while True:
        question: str = get_user_question()
        
        if question == "q":
            break
        
        result: str = process_question(question, chain)
        print(result)


if __name__ == "__main__":
    main()
