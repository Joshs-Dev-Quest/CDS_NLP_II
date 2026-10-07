import requests
import json
from pathlib import Path

class OllamaScarfApi:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url.rstrip('/')

    def upload_document(self, file_path):
        """Upload a document to the RAG system."""
        url = f"{self.base_url}/upload"
        with open(file_path, 'rb') as f:
            files = {'file': (Path(file_path).name, f, 'application/pdf')}
            resp = requests.post(url, files=files)
        resp.raise_for_status()
        return resp.json()

    def send_message(self, message):
        url = f"{self.base_url}/query"
        payload = {"query": message}
        resp = requests.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return {
            "text_response": data["answer"],
            "full_response": {
                "sources": data.get("sources", []),
                "retrieved_chunks": data.get("chunks")
            }
        }