import os
import time
import requests
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CORE_API_KEY, CORE_API_BASE_URL, DOWNLOADS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)

class CoreAPIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def search_papers(self, query: str, limit: int = 5):
        """Search the CORE API for papers with download links"""
        if not self.api_key:
            logger.error("CORE_API_KEY is missing. Please set it in your .env file.")
            return []

        search_url = f"{CORE_API_BASE_URL}/search/works"
        payload = {
            "q": query,
            "limit": limit,
            "scroll": False,
            "fields": ["title", "downloadUrl"]
        }
        try:
            response = requests.post(search_url, headers=self.headers, json=payload, timeout=15)
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])
            # Only keep results that have an actual downloadable PDF
            downloadable = [r for r in results if r.get("downloadUrl")]
            return downloadable
        except requests.exceptions.RequestException as e:
            logger.error(f"Error communicating with CORE API: {e}")
            return []

def download_and_process_papers(query: str) -> list:
    """Download papers based on query and turn them into split LangChain Documents."""
    client = CoreAPIClient(CORE_API_KEY)
    
    os.makedirs(DOWNLOADS_DIR, exist_ok=True)
    
    logger.info(f"Searching for papers about: '{query}'")
    papers = client.search_papers(query)
    
    if not papers:
        logger.warning(f"No downloadable papers found for query: '{query}'")
        return []
    
    all_chunks = []
    
    # Text splitter config
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    for i, paper in enumerate(papers, 1):
        title = paper.get('title', f'Unknown_Paper_{i}')
        url = paper.get('downloadUrl')
        
        # If the URL is an arxiv abstract page, convert it to a direct PDF link
        if url and "arxiv.org/abs/" in url:
            url = url.replace("arxiv.org/abs/", "arxiv.org/pdf/")
            
        filename = f"paper_{i}_{hash(title) % 10000}.pdf"
        save_path = os.path.join(DOWNLOADS_DIR, filename)
        
        logger.info(f"Downloading [{i}/{len(papers)}]: {title}")
        try:
            # Download PDF
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) width/100'}
            response = requests.get(url, stream=True, timeout=15, headers=headers)
            
            content_type = response.headers.get('Content-Type', '')
            if response.status_code == 200 and 'pdf' in content_type.lower():
                with open(save_path, 'wb') as file:
                    for chunk in response.iter_content(chunk_size=8192):
                        file.write(chunk)
                logger.debug(f"Saved: {save_path}")
                
                # Load PDF into LangChain
                loader = PyPDFLoader(save_path)
                documents = loader.load()
                
                # Split Documents
                chunks = text_splitter.split_documents(documents)
                all_chunks.extend(chunks)
                logger.info(f"Successfully processed {len(chunks)} text chunks from {title}")
                
            else:
                logger.warning(f"Failed to download {title} (Status: {response.status_code}, Type: {content_type})")
        
        except Exception as e:
            logger.error(f"Error downloading or processing {title}: {e}")
            
        time.sleep(1) # Be a good citizen, avoid rate limits

    return all_chunks
