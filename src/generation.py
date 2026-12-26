
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os
from dotenv import load_dotenv


load_dotenv()


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# Define RAG prompt
prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful AI assistant.

    Answer the question using ONLY the
    provided context.

    If the answer is not present in the
    context, clearly say that you don't know.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)


# Build generation chain
generation_chain = (
    prompt
    | llm
    | StrOutputParser()
)


def generate_answer(question, documents):
    """
    Generate an answer using the retrieved documents.
    """

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    answer = generation_chain.invoke({
        "context": context,
        "question": question
    })

    return answer
