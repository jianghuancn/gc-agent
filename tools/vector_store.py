from typing import List, Optional
from config.settings import settings


class VectorStore:
    """Interface to Vertex AI Vector Search for storing and querying embeddings."""

    def __init__(self):
        """Initialize VectorStore with index and endpoint."""
        self.index_id = settings.vector_search_index_id
        self.endpoint_id = settings.vector_search_endpoint_id

        if self.index_id and self.endpoint_id:
            from vertexai.preview import matching_engine

            self.index = matching_engine.MatchingEngineIndex(self.index_id)
            self.endpoint = matching_engine.MatchingEngineIndexEndpoint(self.endpoint_id)
        else:
            self.index = None
            self.endpoint = None

    def insert(
        self,
        embeddings: List[List[float]],
        ids: List[str],
        texts: List[str],
    ) -> Optional[str]:
        """Insert embeddings into the vector store.

        Args:
            embeddings: List of embedding vectors
            ids: List of unique IDs for each embedding
            texts: Original text for each embedding (stored as metadata)

        Returns:
            Operation ID if successful, None if vector store not configured
        """
        if not self.index:
            print("Warning: Vector store not configured, skipping insert")
            return None

        datapoints = [
            {
                "datapoint_id": dp_id,
                "feature_vector": embedding,
                "restricts": [{"namespace": "text", "allow_list": [text]}],
            }
            for dp_id, embedding, text in zip(ids, embeddings, texts)
        ]

        self.index.upsert_datapoints(datapoints)
        return "inserted"

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[dict]:
        """Query the vector store for similar documents.

        Args:
            query_embedding: The query vector
            top_k: Number of results to return

        Returns:
            List of matching documents with scores
        """
        if not self.endpoint:
            print("Warning: Vector store not configured, returning empty results")
            return []

        response = self.endpoint.find_neighbors(
            deployed_index_id=self.index_id,
            queries=[query_embedding],
            num_neighbors=top_k,
        )

        results = []
        for neighbor in response[0]:
            results.append({
                "id": neighbor.id,
                "distance": neighbor.distance,
            })

        return results
