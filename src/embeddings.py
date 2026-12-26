
import os
import requests

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings


load_dotenv()


class JinaEmbeddings(Embeddings):

    def __init__(self, model="jina-embeddings-v3"):
        self.api_key = os.getenv("JINA_API_KEY")
        self.model = model
        self.api_url = "https://api.jina.ai/v1/embeddings"

        if not self.api_key:
            raise ValueError("JINA_API_KEY not found in environment variables")

    def _embed(self, texts, task):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "input": texts,
            "task": task
        }

        response = requests.post(
            self.api_url,
            headers=headers,
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        result = response.json()

        return [
            item["embedding"]
            for item in result["data"]
        ]

    def embed_documents(self, texts):
        return self._embed(texts, "retrieval.passage")

    def embed_query(self, text):
        return self._embed([text], "retrieval.query")[0]
