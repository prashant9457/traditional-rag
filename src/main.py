
from src.ingestion import load_documents
from src.chunking import split_documents
from src.retrieval import store_documents, retrieve_documents, vectorstore
from src.generation import generate_answer


DOCUMENTS_PATH = "data/documents"


def initialize_rag():
    """
    Load, chunk and store documents if the vector database is empty.
    """

    print("\nInitializing RAG application...")

    if vectorstore._collection.count() > 0:
        print("Existing vector database found.")
        print("Skipping document ingestion.")
        return

    print("Loading documents...")
    documents = load_documents(DOCUMENTS_PATH)

    if not documents:
        raise ValueError("No supported documents found!")

    print(f"Loaded {len(documents)} document pages/files.")

    print("Splitting documents...")
    chunks = split_documents(documents)

    print(f"Generated {len(chunks)} chunks.")

    print("Generating embeddings and storing in ChromaDB...")
    store_documents(chunks)

    print("RAG initialization complete!")


def chat():
    """
    Interactive CLI for asking questions.
    """

    print("\n================================")
    print("       TRADITIONAL RAG")
    print("================================")
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            print("\nRetrieving relevant documents...")

            retrieved_docs = retrieve_documents(
                query=question,
                k=3
            )

            if not retrieved_docs:
                print("No relevant documents found.")
                continue

            print("Generating answer...\n")

            answer = generate_answer(
                question,
                retrieved_docs
            )

            print(f"AI: {answer}\n")

        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":

    try:
        initialize_rag()
        chat()

    except Exception as e:
        print(f"\nApplication error: {e}")
