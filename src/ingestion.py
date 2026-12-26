from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_documents(directory: str):
    """
    Load all supported documents from a directory.

    Supported formats:
        - PDF
        - TXT

    Returns:
        List of LangChain Document objects.
    """

    documents = []
    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    for file_path in directory_path.iterdir():

        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))

        elif file_path.suffix.lower() == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

        else:
            continue

        loaded_docs = loader.load()
        documents.extend(loaded_docs)

    return documents
