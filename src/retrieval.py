
from langchain_chroma import Chroma

from src.embeddings import JinaEmbeddings


# Initialize embedding model
embedding_model = JinaEmbeddings()


# Initialize vector database
vectorstore = Chroma(
    collection_name="rag_documents",
    embedding_function=embedding_model,
    persist_directory="vectorstore"
)


def store_documents(chunks):
    """
    Generate embeddings and store document chunks in ChromaDB.
    """

    vectorstore.add_documents(documents=chunks)

    print(f"Successfully stored {len(chunks)} chunks.")


def retrieve_documents(query, k=3):
    """
    Retrieve the most relevant document chunks for a query.
    """

    results = vectorstore.similarity_search(
        query=query,
        k=k
    )

    return results
