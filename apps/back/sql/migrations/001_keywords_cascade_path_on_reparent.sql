-- The cascade trigger in init.sql was `AFTER UPDATE OF path`. A column list only matches columns named in
-- the UPDATE's SET clause, so re-parenting (`UPDATE keywords SET parent_id = ...`, where the BEFORE trigger
-- rewrites path) never fired it and the descendants kept their old paths. Fire on any update that changes
-- path instead.
CREATE OR REPLACE FUNCTION keywords_cascade_path()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE keywords
    SET path = NEW.path || subpath(path, nlevel(OLD.path))
    WHERE path <@ OLD.path
      AND id <> NEW.id;
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_keywords_cascade_path ON keywords;
CREATE TRIGGER trg_keywords_cascade_path
AFTER UPDATE ON keywords
FOR EACH ROW
WHEN (OLD.path IS DISTINCT FROM NEW.path)
EXECUTE FUNCTION keywords_cascade_path();
