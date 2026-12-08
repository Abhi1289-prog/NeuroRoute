-- 002_knowledge_enhancements.sql
-- Adds long-text storage, ingestion status tracking, title/description, and word count to knowledge_documents.

ALTER TABLE knowledge_documents ADD COLUMN title TEXT DEFAULT '';
ALTER TABLE knowledge_documents ADD COLUMN description TEXT DEFAULT '';
ALTER TABLE knowledge_documents ADD COLUMN status TEXT NOT NULL DEFAULT 'completed';
ALTER TABLE knowledge_documents ADD COLUMN error_message TEXT DEFAULT '';
ALTER TABLE knowledge_documents ADD COLUMN raw_text TEXT DEFAULT '';
ALTER TABLE knowledge_documents ADD COLUMN word_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE knowledge_documents ADD COLUMN updated_at TEXT DEFAULT '';
