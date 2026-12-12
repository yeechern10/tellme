-- Indexes for the queries the pipeline and the planned event listing run.
-- articles.embedding already has an HNSW index (init.sql); keyword matching searches keywords by embedding too.
CREATE INDEX IF NOT EXISTS idx_keywords_embedding ON keywords USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_articles_published_at ON articles (published_at);
CREATE INDEX IF NOT EXISTS idx_articles_content_status ON articles (content_status);
-- Loading an event's articles filters event_article_relationships by event_id; the primary key
-- (event_id, article_id) already serves that, and idx_ear_article serves article_id.
