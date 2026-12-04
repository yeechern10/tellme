from datetime import datetime, date
import json
from langchain_huggingface import HuggingFaceEmbeddings
import openai
import sqlite3
from langchain_core.messages import SystemMessage, HumanMessage
import os
from logging import Logger
from uuid import UUID
import re
from transformers import AutoTokenizer
from psycopg.rows import dict_row
from langfuse import observe
from fastapi import BackgroundTasks
from typing import Optional
import tiktoken
from langfuse import get_client

from ..db.update_record import update_event_summary
from ..db.connect_db import connect_to_postgres
from ..db.insert_record import insert_events_record, insert_event_article_relationships
from ..domain import Article, Event
from ..packages import get_logger, raw_message_json
from .prompts import get_prompt
from .embedding import embedding_event
from .outputs import EventGroupingAgentResult, EventResolutionAgentResult, EventSummaryAgentResult, EventGroupingJudgerResult, EventResolutionJudgerResult, EventSummaryJudgerResult, SimpleJudgerResult
from .invoke import invoke_with_retries
from ..packages import get_langfuse_client, get_langfuse_callback_for_current_span, get_llm_client, get_structured_output_client
from .evaluation.llm_judger import score_agent_output


def json_default(o):
    if isinstance(o, (datetime, date)):
        return o.isoformat()   # aware
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


@observe(name="group_articles_by_event")
def group_articles_by_event(
    to_process_article_ids: set[UUID],
    articles_dict: dict,
    agent_model_name: str,
    agent_model_source: str,
    agent_api_key: str,
    agent_prompt_version: str = "latest",
    agent_max_retries: int = 5,
    agent_temperature: float = 0.2,
    background_tasks: Optional[BackgroundTasks] = None,
    judger_model_name: str = None,
    judger_model_source: str = None,
    judger_api_key: str = None,
    judger_prompt_version: str = "latest",
    judger_max_retries: int = 5,
    judger_temperature: float = 0.2,
    logger: Logger=None
    ) -> tuple[dict, dict]:
    
    callback_handler = get_langfuse_callback_for_current_span()
    
    system_prompt = get_prompt("article_event_grouping_agent", version=agent_prompt_version)

    article_list = []
    for id in to_process_article_ids:
        article = articles_dict.get(id)
        if not article:
            if logger:
                logger.error(f"Article with ID {id} not found in articles_dict.")
            continue
        
        article_list.append({
            "article_ref": article.ref_id,
            "title": article.title,
            "source_name": article.source,
            "published_at": article.published_at
        })
        
    if logger:
        logger.info(f"Grouping {len(article_list)} articles into events using model {agent_model_name} from source {agent_model_source}.")
    

    llm_client = get_llm_client(
        model_source=agent_model_source,
        model_name=agent_model_name,
        api_key=agent_api_key,
        reasoning=False,
        temperature=agent_temperature,
        logger=logger
    )
    
    llm_client = get_structured_output_client(llm_client, agent_model_source, EventGroupingAgentResult)
    messages=[
        SystemMessage(content=system_prompt),
        HumanMessage(content=json.dumps(article_list, default=json_default))
    ]
    
    get_client().update_current_span(
        metadata={
            "model_name": agent_model_name,
            "model_source": agent_model_source,
            "prompt_version": agent_prompt_version,
            "temperature": agent_temperature
        }
    )

    validated, complete_attempts = invoke_with_retries(
        llm_client, messages,
        parse_fn=EventGroupingAgentResult.model_validate_json,
        max_retries=agent_max_retries,
        callback_handler=callback_handler,
        logger=logger,
    )
    
    get_client().create_score(
        trace_id=get_client().get_current_trace_id(),
        observation_id=get_client().get_current_observation_id(),
        name="total_attempts",
        value=complete_attempts,
        data_type="NUMERIC",
        score_id=f"{get_client().get_current_trace_id()}-event_grouping_attempts",
        metadata={"final_status": "success", "total_attempts": complete_attempts, "model_name": agent_model_name, "model_source": agent_model_source, "prompt_version": agent_prompt_version, "temperature": agent_temperature}
    )
    
    # evaluate the grouping result using a judger model at the background
    if background_tasks and judger_model_name and judger_model_source:
        background_tasks.add_task(
            score_agent_output,
            agent_input=json.dumps(article_list, default=json_default),
            agent_output=validated.model_dump_json(),
            agent_model_name=agent_model_name,
            agent_model_source=agent_model_source,
            agent_prompt_version=agent_prompt_version,
            agent_temperature=agent_temperature,
            trace_id=get_langfuse_client().get_current_trace_id(),
            observation_id=get_langfuse_client().get_current_observation_id(),
            judger_name="article_event_grouping_judger",
            # output_schema=EventGroupingJudgerResult,
            output_schema=SimpleJudgerResult,
            model_name=judger_model_name,
            model_source=judger_model_source,
            judger_model_name=judger_model_name,
            judger_model_source=judger_model_source,
            judger_prompt_version=judger_prompt_version,
            judger_temperature=judger_temperature,
            max_retries=judger_max_retries,
            api_key=judger_api_key,
            logger=logger
        )
    
    return validated.model_dump()

@observe(name="event_resolution")
def event_resolution(
    grouped_article_ids: list[UUID],
    similar_article_event_ids: list[UUID],
    same_batch_event_ids: list[UUID],
    articles_dict: dict[UUID, Article],
    events_dict: dict[UUID, Event],
    agent_model_name: str,
    agent_model_source: str,
    agent_api_key: str,
    agent_prompt_version: str = "latest",
    agent_max_retries: int = 5,
    agent_temperature: float = 0.2,
    background_tasks: Optional[BackgroundTasks] = None,
    judger_model_name: str = None,
    judger_model_source: str = None,
    judger_api_key: str = None,
    judger_prompt_version: str = "latest",
    judger_max_retries: int = 5,
    judger_temperature: float = 0.2,
    logger: Logger = None) -> dict:
    
    callback_handler = get_langfuse_callback_for_current_span()

    sys_prompt = get_prompt("event_resolution_agent", version=agent_prompt_version)
    
    article_list = [{
        "article_ref": articles_dict[article_id].ref_id,
        "title": articles_dict[article_id].title,
        "snippet": articles_dict[article_id].snippet,
        "source_name": articles_dict[article_id].source,
        "published_at": articles_dict[article_id].published_at
    } for article_id in grouped_article_ids]
    
    similar_article_event_list = [{
        "event_ref": events_dict[event_id].ref_id,
        "event_title": events_dict[event_id].title,
        "event_summary": events_dict[event_id].summary,
        "published_at_range": (events_dict[event_id].published_at_range_start, events_dict[event_id].published_at_range_end),
        "representative_article": [articles_dict[article_id].title for article_id in list(events_dict[event_id].article_ids)[:5] if article_id in articles_dict]
    } for event_id in similar_article_event_ids]
    
    same_batch_events = [{
        "event_ref": events_dict[event_id].ref_id,
        "event_title": events_dict[event_id].title,
        "event_summary": events_dict[event_id].summary,
        "published_at_range": (events_dict[event_id].published_at_range_start, events_dict[event_id].published_at_range_end),
        "representative_article": [articles_dict[article_id].title for article_id in list(events_dict[event_id].article_ids)[:5] if article_id in articles_dict]
    } for event_id in same_batch_event_ids]
    
    content = {
        'articles': article_list,
        'similar_article_events': similar_article_event_list,
        'same_batch_events': same_batch_events
    }
    
    llm_client = get_llm_client(
        model_source=agent_model_source,
        model_name=agent_model_name,
        api_key=agent_api_key,
        temperature=agent_temperature
    )
      
    llm_client = get_structured_output_client(llm_client, agent_model_source, EventResolutionAgentResult)
    messages=[
        SystemMessage(content=sys_prompt),
        HumanMessage(content=json.dumps(content, default=json_default))
    ]
    
    get_client().update_current_span(
        metadata={
            "model_name": agent_model_name,
            "model_source": agent_model_source,
            "prompt_version": agent_prompt_version,
            "temperature": agent_temperature
        }
    )
    
    validated, complete_attempts = invoke_with_retries(
        llm_client, messages,
        parse_fn=EventResolutionAgentResult.model_validate_json,
        max_retries=agent_max_retries,
        callback_handler=callback_handler,
        logger=logger,
    )
    
    get_client().create_score(
        trace_id=get_client().get_current_trace_id(),
        observation_id=get_client().get_current_observation_id(),
        name="total_attempts",
        value=complete_attempts,
        data_type="NUMERIC",
        score_id=f"{get_client().get_current_trace_id()}-event_resolution_attempts",
        metadata={"final_status": "success", "total_attempts": complete_attempts, "model_name": agent_model_name, "model_source": agent_model_source, "prompt_version": agent_prompt_version, "temperature": agent_temperature}
    )
    
    # evaluate the resolution result using a judger model at the background
    if background_tasks and judger_model_name and judger_model_source:
        background_tasks.add_task(
            score_agent_output,
            agent_input=json.dumps(content, default=json_default),
            agent_output=validated.model_dump_json(),
            trace_id=get_langfuse_client().get_current_trace_id(),
            observation_id=get_langfuse_client().get_current_observation_id(),
            judger_name="event_resolution_judger",
            agent_model_name=agent_model_name,
            agent_model_source=agent_model_source,
            agent_prompt_version=agent_prompt_version,
            agent_temperature=agent_temperature,
            # output_schema=EventResolutionJudgerResult,
            output_schema=SimpleJudgerResult,
            model_name=judger_model_name,
            model_source=judger_model_source,
            judger_model_name=judger_model_name,
            judger_model_source=judger_model_source,
            judger_prompt_version=judger_prompt_version,
            judger_temperature=judger_temperature,
            max_retries=judger_max_retries,
            api_key=judger_api_key,
            logger=logger
        )
    
    return validated.model_dump()



def get_model_context_window_size(model_name: str, model_source: str, logger: Logger = None) -> int:
    context_size = None
    if model_source == "ollama":
        # Define context window sizes for known Ollama models
        ollama_context_sizes = {
            "gemma4:e4b": 128*1000,
            "gemma3:4b": 128*1000,
        }
        context_size = ollama_context_sizes.get(model_name)
    if model_source == "deepseek":
        # Define context window sizes for known DeepSeek models
        deepseek_context_sizes = {
            "deepseek-flash": 1000*1000,
        }
        context_size = deepseek_context_sizes.get(model_name)
        
    if context_size is None:
        if logger:
            logger.warning(f"Unknown {model_source} model '{model_name}'. Defaulting context window size to 100K tokens.")
        context_size = 100*1000  # Default to 100K tokens for unknown models

    return context_size

def model_to_hfmodel(model_name: str, logger: Logger = None) -> str:
    # Mapping of model names to Hugging Face model identifiers
    model_mapping = {
        "gemma4:e4b": "google/gemma-4-E4B-it",
        "gemma3:4b": "google/gemma-3-4b-it",
        "maternion/minicpm5:2b": "maternion/minicpm5:2b",
        "deepseek-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    }
    hf_model = model_mapping.get(model_name)
    if hf_model is None:
        if logger:
            logger.error(f"Unknown model name '{model_name}'. Please provide a valid model name.")
        raise ValueError(f"Unknown model name '{model_name}'. Please provide a valid model name.")
    
    return hf_model

class TokenizerWrapper:
    def __init__(self, model_name: str, model_source: str, logger: Logger = None):
        self.model_name = model_name
        self.model_source = model_source
        self.logger = logger
        self.tokenizer = self._initialize_tokenizer()

    def _initialize_tokenizer(self) -> AutoTokenizer | tiktoken.Encoding | None:
        if self.model_source == "ollama" or self.model_source == "deepseek":
            return AutoTokenizer.from_pretrained(model_to_hfmodel(self.model_name, self.logger))
        elif self.model_source == "openai":
            return tiktoken.encoding_for_model(self.model_name)
        else:
            if self.logger:
                self.logger.error(f"Unsupported model source: {self.model_source}")
            return None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not self.tokenizer:
            raise ValueError("Tokenizer is not initialized.")
        
        if self.model_source in ["ollama", "deepseek"]:
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        elif self.model_source == "openai":
            return list(self.tokenizer.encode(text, disallowed_special=()))

    

def get_article(article_ids:set[UUID], articles_dict: dict[UUID, Article], logger=None) :
    for article_id in article_ids:
        article = articles_dict.get(article_id)
        if not article:
            if logger:
                logger.error(f"Article with ID {article_id} not found in articles_dict.")
            continue
        
        yield article

def get_prefix(article:Article):
    prefix = f"article_title: {article.title}\narticle_source: {article.source}\narticle_published_at: {article.published_at.strftime('%Y-%m-%d %H:%M %z')}\narticle_content:\n"

    return prefix

def get_contents(
    article_ids:set[UUID],
    articles_dict: dict[UUID, Article],
    model_name: str,
    model_source: str,
    sys_prompt: str,
    max_output_tokens: int,
    tokenizer: TokenizerWrapper = None,
    logger=None
    ) -> list[list[str]]:
    CONTEXT_WINDOW_SIZE = get_model_context_window_size(model_name, model_source, logger)
    MAX_INPUT_TOKENS = CONTEXT_WINDOW_SIZE - max_output_tokens - 1000  # Reserve some buffer for system and human messages
    

    contents = []
    
    if not tokenizer:
        TOKENIZER = TokenizerWrapper(model_name, model_source, logger)
    else:
        TOKENIZER = tokenizer

    sys_prompt_token_length = len(TOKENIZER.encode(sys_prompt, add_special_tokens=True))
    
    token_length = sys_prompt_token_length
    content = []
    article_generator = get_article(article_ids, articles_dict, logger)
    truncated_info_token_length = len(TOKENIZER.encode("\ncontent_truncated: True\n", add_special_tokens=True))
    
    while True:
        article = next(article_generator, None)
        if not article:
            break #break the loop if there are no more articles
        
        prefix = get_prefix(article)
        prefix_token_length = len(TOKENIZER.encode(prefix, add_special_tokens=True))
        

        if article.content:
            article_content = article.content
            truncated = False
        else:
            article_content = article.snippet
            truncated = True
        
        if not article_content:
            if logger:
                logger.warning(f"Article {article.id} has no content or snippet. Skipping this article.")
            continue
        
        token_left = MAX_INPUT_TOKENS - token_length - prefix_token_length - truncated_info_token_length # calculate the remaining token space with last loop's token_length and the new prefix_token_length and truncated_info_token_length

        if token_left <= 100:
            contents.append(content)
            content = []
            token_length = sys_prompt_token_length
        
            # Refresh token_left after resetting content and token_length
            token_left = MAX_INPUT_TOKENS - token_length - prefix_token_length - truncated_info_token_length
        
        
            if token_left <= 100:
                if logger:
                    logger.warning(f"Not enough token space left for article {article.id} after adding prefix. Skipping this article.")
                # preventing the prefix of articles too large
                continue
        

        article_content_ids = TOKENIZER.encode(article_content, add_special_tokens=True)
        article_content_token_length = len(article_content_ids)
        
        if article_content_token_length + truncated_info_token_length > token_left:
            # chunk the article into parts
            start_idx = 0
            end_idx = start_idx + token_left
            chunk_idx = 0
            while start_idx < article_content_token_length:
                truncated = True
                truncated_article_content_ids = article_content_ids[start_idx:end_idx]
                truncated_article_content = TOKENIZER.decode(truncated_article_content_ids, skip_special_tokens=True)
                contents.append(content + [f"{prefix}{truncated_article_content}\ncontent_truncated: {truncated} (chunk_{chunk_idx})\n"])
                chunk_idx += 1
                content = [] #clear content for the next batch
                token_length = sys_prompt_token_length
                token_left = MAX_INPUT_TOKENS - token_length - prefix_token_length - truncated_info_token_length
                
                start_idx = end_idx
                end_idx = start_idx + token_left  # leave some buffer for safety
            
        else:
            # if the article content fits within the remaining token limit, add it to the content
            content.append(f"{prefix}{article_content}\ncontent_truncated: {truncated}\n")
            token_length += prefix_token_length + article_content_token_length + truncated_info_token_length
    
    if content:
        contents.append(content)

    return contents

def get_published_at_range(
    event: Event,
    articles: dict[UUID, Article],
    current_start=None, current_end=None
    ):
    for id in event.article_ids:
        article = articles.get(id)
        if article:
            published_at = article.published_at
            if published_at:
                if current_start is None or published_at < current_start:
                    current_start = published_at
                if current_end is None or published_at > current_end:
                    current_end = published_at
    return current_start, current_end

@observe(name="event_summary")
def event_summary(
    event_id: UUID|str,
    event_dict: dict[UUID|str, Event],
    articles_dict: dict[UUID, Article],
    agent_model_name: str,
    agent_model_source: str,
    agent_api_key: str,
    agent_prompt_version: str = "latest",
    agent_temperature: float = 0.2,
    max_output_tokens: int = 1000,
    agent_max_retries: int = 5,
    background_tasks: Optional[BackgroundTasks] = None,
    tokenizer: TokenizerWrapper = None,
    judger_model_name: str = None,
    judger_model_source: str = None,
    judger_api_key: str = None,
    judger_prompt_version: str = "latest",
    judger_temperature: float = 0.2,
    judger_max_retries: int = 5,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    logger: Logger = None
    ):
    
    callback_handler = get_langfuse_callback_for_current_span()

    
    sys_prompt = get_prompt("event_summary_agent", version=agent_prompt_version)
    
    event = event_dict.get(event_id)
    
    if not event:
        if logger:
            logger.error(f"Event with ID {event_id} not found in event_dict.")
        return None
    
    new_article_ids = event.new_article_ids
    if not new_article_ids:
        if event.summary:   # if no new articles but event already has a summary, we can skip the summary generation
            if logger:
                logger.info(f"No new articles to summarize for event {event_id}.")
            return None
        else:
            if logger:
                logger.warning(f"No new articles to summarize for event {event_id}, and no existing summary found. Proceeding with summary generation using existing articles.")
            new_article_ids = event.article_ids  # Use existing articles for summary generation
    
    contents = get_contents(
        article_ids=new_article_ids,
        articles_dict=articles_dict,
        model_name=agent_model_name,
        model_source=agent_model_source,
        sys_prompt=sys_prompt,
        max_output_tokens=max_output_tokens,
        tokenizer=tokenizer,
        logger=logger
    )
    
    llm_client = get_llm_client(
        model_source=agent_model_source,
        model_name=agent_model_name,
        api_key=agent_api_key,
        temperature=agent_temperature,
        max_output_tokens=max_output_tokens,
        reasoning=False,
        logger=logger
    )
    
    llm_client = get_structured_output_client(llm_client, agent_model_source, EventSummaryAgentResult)
    
    get_client().update_current_span(
        metadata={
            "model_name": agent_model_name,
            "model_source": agent_model_source,
            "prompt_version": agent_prompt_version,
            "temperature": agent_temperature
        }
    )
    
    for content_batch in contents:
        messages=[
            SystemMessage(content=sys_prompt),
            HumanMessage(content="\n".join(content_batch))
        ]
        
        
        validated, complete_attempts = invoke_with_retries(
            llm_client, messages,
            parse_fn=EventSummaryAgentResult.model_validate_json,
            max_retries=agent_max_retries,
            callback_handler=callback_handler,
            logger=logger,
        )
        
        get_client().create_score(
            trace_id=get_client().get_current_trace_id(),
            observation_id=get_client().get_current_observation_id(),
            name="total_attempts",
            value=complete_attempts,
            data_type="NUMERIC",
            score_id=f"{get_client().get_current_trace_id()}-event_summary_attempts",
            metadata={"final_status": "success", "total_attempts": complete_attempts, "model_name": agent_model_name, "model_source": agent_model_source, "prompt_version": agent_prompt_version, "temperature": agent_temperature}
        )

        # evaluate the summary result using a judger model at the background
        if background_tasks and judger_model_name and judger_model_source:
            background_tasks.add_task(
                score_agent_output,
                agent_input="\n".join(content_batch),
                agent_output=validated.model_dump_json(),
                agent_model_name=agent_model_name,
                agent_model_source=agent_model_source,
                agent_prompt_version=agent_prompt_version,
                agent_temperature=agent_temperature,
                trace_id=get_langfuse_client().get_current_trace_id(),
                observation_id=get_langfuse_client().get_current_observation_id(),
                judger_name="event_summary_judger",
                # output_schema=EventSummaryJudgerResult,
                output_schema=SimpleJudgerResult,
                model_name=judger_model_name,
                model_source=judger_model_source,
                judger_model_name=judger_model_name,
                judger_model_source=judger_model_source,
                judger_prompt_version=judger_prompt_version,
                judger_temperature=judger_temperature,
                max_retries=judger_max_retries,
                api_key=judger_api_key,
                logger=logger
            )
        

        # Update the event summary and scores
        event.summary = validated.summary
        event.confidence_score = validated.confidence_score
        event.importance_score = validated.importance_score
        event.published_at_range_start, event.published_at_range_end = get_published_at_range(event, articles_dict, event.published_at_range_start, event.published_at_range_end)

        # Update article_ids with the new articles
        event.article_ids.update(new_article_ids)
        for article_id in new_article_ids:
            article = articles_dict.get(article_id)
            if article:
                event.articles[article_id] = article  # Add the article to the event's articles dictionary

        if logger:
            logger.info(f"Updated event {event_id} summary and scores from LLM.")
            logger.debug(f"Event {event_id} summary: {validated.summary} confidence score: {validated.confidence_score} importance score: {validated.importance_score}")
        
    
    # Embedding event title and summary for future vector search
    embedding_event(event, embedding_model = embedding_model)
    
    with (connect_to_postgres() as conn, conn.transaction()):
        cursor = conn.cursor(row_factory=dict_row )
        if not event.id :
            # if the event has no ID, it means it's a new event, insert it into the db
            insert_events_record(cursor, event, logger=logger)
    
        else:
            # if the event already exists, update it in the db
            update_event_summary(cursor, event, logger=logger)
            
        # save the event-article relationships into the database
        insert_event_article_relationships(cursor, event, logger=logger)
 

                
            
                
