import logging
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import GOOGLE_API_KEY, CHROMA_PATH, EMBEDDING_MODEL, RELEVANCE_THRESHOLD

logger = logging.getLogger(__name__)

class DatabaseManager:
    """Manages connection, ingestion, and querying of Chroma DB"""
    
    def __init__(self):
        # Initialize local HuggingFace embedding model (no API key needed, no rate limits)
        logger.info(f"Loading local embedding model: {EMBEDDING_MODEL}...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Load Chroma DB
        self.db = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=self.embedding_function
        )

    def add_documents(self, documents: list):
        """Adds LangChain Documents to the vector database and persists."""
        if not documents:
            logger.warning("No documents provided to add to DB.")
            return False
            
        logger.info(f"Adding {len(documents)} document chunks to Chroma DB...")
        self.db.add_documents(documents)
        logger.info(f"Successfully stored in {CHROMA_PATH}")
        return True

    def query(self, query_text: str, k: int = 4):
        """Query the database for relevant documents"""
        results = self.db.similarity_search_with_relevance_scores(query_text, k=k)
        
        # Filter strictly by configured threshold if we need to ensure relevance
        if results and results[0][1] >= RELEVANCE_THRESHOLD:
            logger.debug(f"Found {len(results)} relevant documents for query: {query_text}")
            return results
        else:
            logger.info("No highly relevant documents found in the database. Needs ingestion.")
            return []

    def get_retriever(self, k: int = 4):
        """Returns a standard LangChain retriever interface"""
        return self.db.as_retriever(search_kwargs={"k": k})
