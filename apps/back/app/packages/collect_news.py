import cloudscraper
from langchain_huggingface import HuggingFaceEmbeddings
import requests
from datetime import datetime, timezone, timedelta
import trafilatura
from typing import Literal, Optional, TypeAlias
from logging import Logger
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.parse import urlparse

from ..db.update_record import update_articles_record
from ..llm.embedding import embedding_articles
from .logger import get_logger
from ..domain import Article
from ..db.connect_db import Database, DirectDatabase
from ..db.insert_record import insert_articles_record

brave_search_country_type: TypeAlias = Literal['AR','AU','AT', 'BE','BR','CA','CL', 'DK', 'FI', 'FR', 'DE', 'GR', 'HK', 'IN', 'ID', 'IT', 'JP', 'KR', 'MY', 'MX', 'NL', 'NZ', 'NO', 'CN', 'PL', 'PT', 'PH', 'RU', 'SA', 'ZA', 'ES', 'SE', 'CH', 'TW', 'TR', 'GB', 'US', 'ALL']
brave_search_language_type: TypeAlias = Literal['ar','eu', 'bn', 'bg', 'ca', 'zh-hans', 'zh-hant', 'hr', 'cs', 'da', 'nl', 'en', 'en-gb', 'et', 'fi', 'fr', 'gl', 'de', 'el', 'gu', 'he', 'hi', 'hu', 'is', 'it', 'ja', 'jp', 'kn', 'ko', 'lv', 'lt', 'ms', 'ml', 'mr', 'nb', 'pl', 'pt-br', 'pt-pt', 'pa', 'ro', 'ru', 'sr', 'sk', 'sl', 'es', 'sv', 'ta', 'te', 'th', 'tr', 'uk', 'vi']



def convert_relative_date(delta_t: str, logger: Optional[Logger] =None):
    # Convert relative dates to absolute dates in the news list
    current_date = datetime.now(timezone.utc)
    published_at = None
    
    if delta_t.endswith('ago'):
        if 'second' in delta_t:
            seconds = int(delta_t.split()[0])
            published_at = (current_date - timedelta(seconds=seconds))
        elif 'minute' in delta_t:
            minutes = int(delta_t.split()[0])
            published_at = (current_date - timedelta(minutes=minutes))
        elif 'hour' in delta_t:
            hours = int(delta_t.split()[0])
            published_at = (current_date - timedelta(hours=hours))
        elif 'day' in delta_t:
            days = int(delta_t.split()[0])
            published_at = (current_date - timedelta(days=days))
        elif 'week' in delta_t:
            weeks = int(delta_t.split()[0])
            published_at = (current_date - timedelta(weeks=weeks))
        elif 'month' in delta_t:
            months = int(delta_t.split()[0])
            published_at = (current_date - timedelta(days=30*months))
        elif 'year' in delta_t:
            years = int(delta_t.split()[0])
            published_at = (current_date - timedelta(days=365*years))
        else:
            if logger:
                logger.warning(f"Invalid delta_t '{delta_t}' provided. Defaulting to null.")
    else:
        if logger:
            logger.warning(f"Invalid delta_t '{delta_t}' provided. Defaulting to null.")
        
    return published_at


def parse_page_age(page_age: Optional[str]) -> Optional[datetime]:
    """Brave's page_age is an absolute ISO timestamp (UTC when it has no offset)."""
    if not page_age:
        return None
    try:
        parsed = datetime.fromisoformat(page_age)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def brave_search_result_interpretation(response: dict, logger: Optional[Logger] = None) -> list[Article]:
    articles = []
    results = response.get("results", [])
    article_type = response.get("type", None)
    if not results:
        if logger:
            logger.warning(f"No results found in the Brave Search response: {response}")
    
        return articles
    
    for result in results:
        published_at = parse_page_age(result.get("page_age"))
        if published_at is None and result.get("age") is not None:
            published_at = convert_relative_date(result.get("age"), logger)
        
        snippets = [result.get("description", "")]
        snippets.extend(result.get("extra_snippets", []))
        snippet = "\n".join(snippets)

        meta_url = result.get("meta_url", {})
        source = meta_url.get("hostname", None)

        articles.append(Article(
            title=result.get("title"),
            link=result.get("url"),
            snippet= snippet,
            published_at= published_at,
            source=source,
            article_language=result.get("language"),
            article_type=article_type
        ))    
    return articles


SEARCH_TIMEOUT_SECONDS = 15
SEARCH_ATTEMPTS = 4
FETCH_TIMEOUT_SECONDS = 15  # per request
FETCH_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0  # tests set this to 0


def _backoff(attempt: int) -> None:
    """Full-jitter exponential backoff before retry number `attempt` (1-based)."""
    time.sleep(random.uniform(0, min(20.0, BACKOFF_BASE_SECONDS * 2 ** attempt)))


def _transient_status(status: int) -> bool:
    return status == 429 or status >= 500


def brave_search_article(
    brave_search_api_key: str,
    query: str,
    time_range: Literal["pd", "pw", "pm", "py"] = "pd", # pd = past day, pw = past week, pm = past month, py = past year
    language: brave_search_language_type = "en",
    logger: Optional[Logger] = None,
    search_limit: Optional[int] = None,
) -> tuple[list[Article], str]:
    """One Brave news search. Retries timeouts, 429 and 5xx with backoff; other errors fail at once.
    Returns (articles, last error); articles is empty when the search failed."""
    search_params = {"q": query, "safesearch": "strict"}
    if time_range:
        search_params['freshness'] = time_range
    if language:
        search_params['search_lang'] = language
    if search_limit:
        search_params['count'] = search_limit

    error = ""
    for attempt in range(1, SEARCH_ATTEMPTS + 1):
        if attempt > 1:
            _backoff(attempt - 1)
        try:
            response = requests.get(
                "https://api.search.brave.com/res/v1/news/search",
                headers={"X-Subscription-Token": brave_search_api_key, "accept": "application/json"},
                params=search_params,
                timeout=SEARCH_TIMEOUT_SECONDS,
            )
        except (requests.Timeout, requests.ConnectionError) as e:
            error = f"Search request for query '{query}' failed: {e}"
            continue
        if response.status_code == 200:
            return brave_search_result_interpretation(response.json(), logger), ""
        error = (f"Search request failed, status code: {response.status_code}, message: {response.text}, "
                 f"query: {query}, time_range: {time_range}, language: {language}")
        if not _transient_status(response.status_code):
            break
    if logger:
        logger.error(f"Search for query '{query}' failed: {error}")
    return [], error


def brave_search_articles(
    brave_search_api_key: str,
    queries: list[str],
    time_range: Literal["pd", "pw", "pm", "py"] = "pd", # pd = past day, pw = past week, pm = past month, py = past year
    language: brave_search_language_type = "en",
    logger: Optional[Logger] = None,
    search_limit: Optional[int] = None):
    """Search every query in parallel; results keep the order of the queries."""
    if not queries:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
        results = pool.map(lambda q: brave_search_article(brave_search_api_key, q, time_range, language, logger,
                                                          search_limit)[0], queries)
        return [article for articles in results for article in articles]

def remove_duplicates_missing(article_list: list[Article]):
    seen_links = set()
    new_article_list = []
    
    # check duplicates and missing url 
    for article in article_list:
        link = article.link
        if not link or link in seen_links:
            continue  # Skip articles with missing or duplicate links

        seen_links.add(article.link)
        new_article_list.append(article)    
    
    return new_article_list

def fetch_article_content(
    url: str,
    scraper: cloudscraper.CloudScraper,
    logger: Optional[Logger] = None,
) -> tuple[str, bool]:
    """Fetch a page and extract its text. Returns (text, True), or (error message, False).

    Timeouts, connection errors, 429 and 5xx are retried with backoff. Other HTTP errors, extraction errors
    and pages with no extractable text fail at once: they come out the same on a retry."""
    error = ""
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        if attempt > 1:
            _backoff(attempt - 1)
        try:
            response = scraper.get(url, timeout=FETCH_TIMEOUT_SECONDS)
        except (requests.Timeout, requests.ConnectionError) as e:
            error = f"failed: Error fetching article content from {url}: {e}"
            continue
        except Exception as e:  # invalid URL, Cloudflare challenge, ...
            return f"failed: Error fetching article content from {url}: {e}", False
        if response.status_code >= 400:
            error = f"failed: HTTP {response.status_code} fetching {url}"
            if _transient_status(response.status_code):
                continue
            return error, False
        try:
            text = trafilatura.extract(response.text, include_comments=False, include_tables=False)
        except Exception as e:
            return f"failed: Error extracting article content from {url}: {e}", False
        if not text or not text.strip():
            return "failed: Empty content fetched", False
        return text, True
    if logger:
        logger.warning(f"Failed to fetch article content from {url} after {FETCH_ATTEMPTS} attempts. Last error: {error}")
    return error, False


def fetch_articles_content(
    urls: list[str],
    logger: Optional[Logger] = None,
    concurrency: int = 8,
    per_host: int = 2,
    total_timeout: float = 180,
) -> dict[str, tuple[str, bool]]:
    """Fetch many pages in parallel: at most `concurrency` at once and `per_host` per host. Pages not done after
    `total_timeout` seconds count as failed (their threads finish in the background; results are dropped)."""
    if not urls:
        return {}
    local = threading.local()
    host_limits: dict[str, threading.Semaphore] = defaultdict(lambda: threading.Semaphore(per_host))
    host_limits_lock = threading.Lock()

    def fetch_one(url: str) -> tuple[str, bool]:
        if not hasattr(local, "scraper"):  # requests sessions are not shared between threads
            local.scraper = cloudscraper.create_scraper(
                browser={"browser": "chrome", "platform": "windows", "mobile": False})
        with host_limits_lock:
            limit = host_limits[urlparse(url).netloc]
        with limit:
            return fetch_article_content(url, local.scraper, logger)

    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="fetch")
    futures = {pool.submit(fetch_one, url): url for url in dict.fromkeys(urls)}
    done, not_done = wait(futures, timeout=total_timeout)
    pool.shutdown(wait=False, cancel_futures=True)

    results = {}
    for future in done:
        try:
            results[futures[future]] = future.result()
        except Exception as e:
            results[futures[future]] = (f"failed: {e}", False)
    for future in not_done:
        results[futures[future]] = (f"failed: fetch time cap of {total_timeout:.0f} s reached", False)
    if not_done and logger:
        logger.warning(f"{len(not_done)} of {len(futures)} article fetches did not finish within {total_timeout:.0f} s.")
    return results


def collect_article_pipeline(
    search_api: str,
    search_api_key: str,
    query_list,
    time_range: Literal["pd", "pw", "pm", "py"] = "pd",
    language='en',
    embedding_model: HuggingFaceEmbeddings = None,
    logger: Optional[Logger] = None,
    search_limit=None,
    db: Optional[Database] = None,
    fetch_concurrency: int = 8,
    fetch_per_host: int = 2,
    fetch_total_timeout: float = 180,
):
    """Search, store, fetch and embed articles. Three units of work: store the search results; fetch pages
    (no DB connection held); write back text, fetch status and embeddings."""
    if logger is None:
        logger = get_logger(__name__)
    logger.info(f"Starting article collection pipeline with search_api: {search_api}, time_range: {time_range}, language: {language}, search_limit: {search_limit}")
    db = db or DirectDatabase()

    if search_api == "brave":
        article_list = brave_search_articles(
            brave_search_api_key=search_api_key,
            queries=query_list,
            time_range=time_range,
            language=language,
            logger=logger,
            search_limit=search_limit,
        )
    else:
        raise ValueError(f"Unsupported search API: {search_api}")

    article_list = remove_duplicates_missing(article_list)
    logger.info(f"Collected {len(article_list)} unique articles after removing duplicates and missing URLs.")

    stored = []  # (article from the search, its stored row, whether it needs fetching)
    with db.connection() as conn:
        for article in article_list:
            returned_article, inserted = insert_articles_record(conn, article, logger)
            if returned_article is None:
                raise Exception(f"Failed to insert or retrieve article record for {article.link}")
            article.id = returned_article.id
            # Already fetched on an earlier run: reuse the stored text instead of fetching again.
            needs_fetch = inserted or returned_article.content_status != "completed" or not returned_article.content
            stored.append((article, returned_article, needs_fetch))

    to_fetch = [article.link for article, _, needs_fetch in stored if needs_fetch]
    logger.info(f"Fetching content for {len(to_fetch)} articles ({len(stored) - len(to_fetch)} already stored).")
    fetched = fetch_articles_content(to_fetch, logger, concurrency=fetch_concurrency, per_host=fetch_per_host,
                                     total_timeout=fetch_total_timeout)

    article_dicts = {}
    to_embedding_articles = []
    to_update_articles = []
    for article, returned_article, needs_fetch in stored:
        if needs_fetch:
            content, success = fetched[article.link]
            if success:
                article.content = content
                article.content_status = "completed"
                article.content_error = None
                article.embedded = returned_article.embedded and returned_article.content == content
            else:
                article.content = returned_article.content  # keep whatever was stored before
                article.content_status = "failed"
                article.content_error = content
                article.embedded = returned_article.embedded
        else:
            article.content = returned_article.content
            article.content_status = returned_article.content_status
            article.content_error = returned_article.content_error
            article.embedded = returned_article.embedded
            article.published_at = returned_article.published_at or article.published_at

        if returned_article.discarded:  # discarded on an earlier run: no embedding, no update
            continue
        article_dicts[article.id] = article
        if article.content and article.embedded is False:
            to_embedding_articles.append(article.id)
        elif needs_fetch:
            to_update_articles.append(article.id)

    article_dicts = embedding_articles(article_dicts, to_embedding_articles, embedding_model=embedding_model)

    with db.connection() as conn:
        for article_id in to_embedding_articles + to_update_articles:
            update_articles_record(conn, article_dicts[article_id], logger)

    logger.info(f"Completed article collection pipeline with {len(article_dicts)} articles.")
    return article_dicts
