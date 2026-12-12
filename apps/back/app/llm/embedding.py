import threading

from langchain_huggingface import HuggingFaceEmbeddings

from ..domain import Article, Event
from uuid import UUID


# One embedding call at a time: concurrent CPU inference only competes for the same cores.
_EMBED_LOCK = threading.Lock()


def keyword_dicts_to_text(keyword_dicts):
    keywords_texts = []
    for _, details in keyword_dicts.items():
        keyword_name = details["label"]
        keyword_description = details["definition"]
        keyword_synonyms = details["synonyms"]
        parents = []
        parent_id = details["parent"]
        while parent_id:
            parent_details = keyword_dicts.get(parent_id)
            if parent_details:
                parents.append(parent_details["label"])
                parent_id = parent_details["parent"]
            else:
                break
        
        text = f"{keyword_name}\n{keyword_description}:{', '.join(keyword_synonyms)}\n{' > '.join(parents[::-1])}\n"
        keywords_texts.append(text)
    return keywords_texts

def article_title_content_to_text(article: Article):
    if article.content:
        text = f"Title: {article.title}\nContent: {article.content}\n"
    else:
        text = f"Title: {article.title}\nSnippet: {article.snippet}\n"
    return text

EMBED_BATCH_TOKENS = 8192  # padded tokens per embedding batch (estimated)


def length_batches(texts: list[str], budget_tokens: int = EMBED_BATCH_TOKENS) -> list[list[int]]:
    """Indices of `texts` in batches of similar length whose padded size stays within `budget_tokens`.

    A batch is padded to its longest text, so one 8k-token article in a batch of 16 costs as much as sixteen
    of them. Grouping by length keeps short texts together and long ones alone (5x faster on the B0 sample,
    same vectors). Token counts are estimated as len/3, which overestimates for English text."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches: list[list[int]] = []
    for i in order:
        tokens = len(texts[i]) // 3 + 1
        if batches and tokens * (len(batches[-1]) + 1) <= budget_tokens:  # sorted: this text is the longest
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def embed_texts(texts: list[str], embedding_model: HuggingFaceEmbeddings) -> list[list[float]]:
    """Embed in length batches; vectors come back in the order of `texts`."""
    vectors: list = [None] * len(texts)
    with _EMBED_LOCK:
        for batch in length_batches(texts):
            for i, vector in zip(batch, embedding_model.embed_documents([texts[i] for i in batch]), strict=True):
                vectors[i] = vector
    return vectors


def embedding_articles(article_dicts: dict[UUID, Article], to_embedding_articles: list[UUID], embedding_model: HuggingFaceEmbeddings):
    article_texts = [article_title_content_to_text(article_dicts[article_id]) for article_id in to_embedding_articles]
    if not article_texts:
        return article_dicts
    article_vectors = embed_texts(article_texts, embedding_model)

    for i, article_id in enumerate(to_embedding_articles):
        article_dicts[article_id].embedding = article_vectors[i]
        article_dicts[article_id].embedded = True  # Mark the article as embedded

    return article_dicts

def embedding_event(event: Event, embedding_model: HuggingFaceEmbeddings) -> Event:
    event_text = f"Title: {event.title}\nSummary: {event.summary}\n"
    with _EMBED_LOCK:
        event_vector = embedding_model.embed_documents([event_text])[0]
    
    event.embedding = event_vector
    event.embedded = True  # Mark the event as embedded
    
    return event