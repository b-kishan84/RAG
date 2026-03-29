import sys
import logging
import argparse

# Setup logging configuration first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("main")

from src.data_ingestion import download_and_process_papers
from src.database import DatabaseManager
from src.retrieval_generation import RAGPipeline

def interactive_mode():
    """Runs an interactive REPL loop to query the database."""
    print("Initializing Database connection...")
    try:
        db_manager = DatabaseManager()
        pipeline = RAGPipeline(db_manager)
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        return

    print("\n" + "="*50)
    print("Welcome to the Academic Research Assistant via Gemini!")
    print("Note: If the database is empty, search for a topic first.")
    print("Type 'exit' or 'quit' to leave.")
    print("="*50 + "\n")

    while True:
        query = input("\nQuery > ").strip()
        if query.lower() in ['exit', 'quit']:
            break
        if not query:
            continue
            
        print("Thinking...")
        answer, sources = pipeline.generate_answer(query)
        
        print("\n" + "-"*50)
        print(f"ASSISTANT: {answer}")
        print("-" * 50)
        
        if sources:
            print("\nSources Used:")
            for i, doc in enumerate(sources, 1):
                source_val = doc.metadata.get('source', 'Unknown Paper')
                page_val = doc.metadata.get('page', 'Unknown Page')
                print(f"[{i}] {source_val} - Page: {page_val}")


def main():
    parser = argparse.ArgumentParser(description="Academic Research Assistant (RAG Pipeline)")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: 'search' (E2E ingestion + answering)
    search_parser = subparsers.add_parser("search", help="Fetch papers online, embed them, and answer your query.")
    search_parser.add_argument("query", type=str, help="Topic to search for on the internet")

    # Command: 'query' (Only answers from local DB)
    query_parser = subparsers.add_parser("query", help="Answer a question strictly using the existing local database")
    query_parser.add_argument("query", type=str, help="Your question")

    # Command: 'interactive' (REPL)
    subparsers.add_parser("interactive", help="Start an interactive chat session with the existing local database")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        db_manager = DatabaseManager()
    except Exception as e:
        logger.error(f"Initialization Error: {e}")
        sys.exit(1)

    if args.command == "search":
        logger.info(f"Action: SEARCH THE WEB & ANSWER")
        # 1. Fetch from internet
        chunks = download_and_process_papers(args.query)
        # 2. Add to database
        if chunks:
            db_manager.add_documents(chunks)
        else:
            logger.error("Could not fetch new documents. We will attempt to answer from existing DB.")
        
        # 3. Formulate Answer
        pipeline = RAGPipeline(db_manager)
        answer, sources = pipeline.generate_answer(args.query)
        
        print("\n=== ANSWER ===")
        print(answer)
        print("==============\n")
        
    elif args.command == "query":
        logger.info("Action: QUERY EXISTING LOCAL DATABASE")
        
        results = db_manager.query(args.query)
        if not results:
            logger.warning("No highly relevant documents found in local database. Consider running 'search' instead.")
            
        pipeline = RAGPipeline(db_manager)
        answer, sources = pipeline.generate_answer(args.query)
        
        print("\n=== ANSWER ===")
        print(answer)
        print("==============\n")

    elif args.command == "interactive":
        interactive_mode()

if __name__ == "__main__":
    main()
