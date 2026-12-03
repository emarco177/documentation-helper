import asyncio
import os
import ssl
from typing import List, Dict, Any
from dotenv import load_dotenv

import re
import certifi
import requests
from pathlib import Path
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from urllib.parse import urljoin, urlparse

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

routerai_api_key = os.getenv("ROUTERAI_API_KEY")
if not routerai_api_key:
    raise RuntimeError(
        "ROUTERAI_API_KEY is not set. Add it to your environment or .env file "
        "before creating embeddings."
    )

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=routerai_api_key,
    base_url="https://routerai.ru/api/v1",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10
)

# chroma = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
vectorstore = PineconeVectorStore(
    index_name=os.getenv("PINECONE_INDEX"),
    embedding=embeddings,
)

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TXT = "https://langchain.com/llms.txt"

from urllib.parse import urljoin, urlparse  # Добавь к импортам вверху файла.

def get_documentation_urls() -> List[str]:
    pending = [
        "https://docs.langchain.com/_llms/agent-runtime/build/python.txt"
    ]
    seen_indexes = set()
    pages = set()
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

    while pending:
        index_url = pending.pop()

        if index_url in seen_indexes:
            continue
        seen_indexes.add(index_url)

        response = requests.get(index_url, timeout=30)
        response.raise_for_status()

        for raw_url in link_pattern.findall(response.text):
            url = urljoin(index_url, raw_url)
            parsed = urlparse(url)

            if parsed.netloc != "docs.langchain.com":
                continue

            if parsed.path.endswith(".txt"):
                pending.append(url)
            elif parsed.path.endswith(".md"):
                pages.add(url)

    return sorted(pages)

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]

async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract."""
    log_info(f"TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
    response = await tavily_extract.ainvoke(input={"urls": urls})
    results = response.get("results", [])
    log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")
    return results

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"Error in batch {batch_num}: {batch_results}")
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"No content found for URL: {result.get('url', 'Unknown')}")
                continue
            doc = Document(
                page_content=result["raw_content"],
                metadata={"source": result.get("url", "Unknown")}
            )
            all_docs.append(doc)
    log_success(f"Total documents extracted: {len(all_docs)}")
    return all_docs

def split_documents(documents: List[Document]) -> List[Document]:
    """Split extracted pages into overlapping chunks for the vector store."""
    log_header("DOCUMENT SPLITTING PHASE")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    log_success(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks

async def index_documents(documents: List[Document], batch_size: int = 50) -> None:
    """Add document chunks to the Pinecone vector store."""
    log_header("VECTOR STORAGE PHASE")
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]
    log_info(f"Indexing {len(documents)} chunks in {len(batches)} batches")

    async def add_batch(batch: List[Document], batch_num: int) -> None:
        await vectorstore.aadd_documents(batch)
        log_success(
            f"Indexed batch {batch_num}/{len(batches)} ({len(batch)} chunks)"
        )

    results = await asyncio.gather(
        *(add_batch(batch, i + 1) for i, batch in enumerate(batches)),
        return_exceptions=True,
    )
    failures = [result for result in results if isinstance(result, Exception)]
    for batch_num, result in enumerate(results, start=1):
        if isinstance(result, Exception):
            log_error(f"Failed to index batch {batch_num}: {result}")
    if failures:
        raise RuntimeError(
            f"Failed to index {len(failures)} of {len(batches)} batches"
        ) from failures[0]
    log_success(f"Indexed {len(documents)} chunks into Pinecone")

async def main():
    """Extract documentation, split it, and store it in the vector index."""
    log_header("INGESTION PROCESS STARTED")
    urls = get_documentation_urls()
    log_info(f"Found {len(urls)} documentation URLs")
    url_batches = chunk_urls(urls)
    log_info(f"Split into {len(url_batches)} batches")
    docs = await async_extract(url_batches)
    if not docs:
        log_warning("No documents extracted; nothing to index")
        return
    chunks = split_documents(docs)
    await index_documents(chunks)
    log_success("Ingestion process completed")

if __name__ == "__main__":
    asyncio.run(main())