import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from src.database import DatabaseManager
from src.config import GOOGLE_API_KEY, CHAT_MODEL

logger = logging.getLogger(__name__)

# Prompt defining how the Gemini model should answer
PROMPT_TEMPLATE = """
You are a highly capable academic research assistant. Use the following pieces of retrieved context to answer the question.
If the answer is not contained within the context, state clearly that you do not have enough information to answer. 
Do not guess or use outside knowledge. Provide a detailed, structured, and professional response. 
Focus strictly on practical implications and research findings present in the text.

Context:
{context}

---
Question: {input}
Answer:
"""

class RAGPipeline:
    def __init__(self, db_manager: DatabaseManager):
        if not GOOGLE_API_KEY:
             raise ValueError("GOOGLE_API_KEY missing")

        # Initialize the Google Gemini Chat Model
        self.llm = ChatGoogleGenerativeAI(
            model=CHAT_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3
        )
        
        self.db_manager = db_manager
        
        # Build prompt template
        self.prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        
        # Build the LangChain LCEL pipeline
        # 1. Combine retrieved documents into context
        self.docs_chain = create_stuff_documents_chain(self.llm, self.prompt)
        
        # 2. Attach the retrieval step, querying the database
        self.retrieval_chain = create_retrieval_chain(
            self.db_manager.get_retriever(k=4),
            self.docs_chain
        )

    def generate_answer(self, query: str):
        """Answers a user's question using RAG."""
        logger.info("Generating answer via Gemini...")
        
        # Invoke the chain. The input key must match the {input} variable in our prompt.
        response = self.retrieval_chain.invoke({"input": query})
        
        answer = response.get("answer", "")
        sources = response.get("context", [])
        
        return answer, sources
