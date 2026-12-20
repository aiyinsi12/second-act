"""MySQL 8/InnoDB business schema. Vectors live exclusively in Milvus."""
SUFFIX = ' ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin'
SCHEMA = tuple(statement + SUFFIX for statement in (
    '''CREATE TABLE IF NOT EXISTS materials (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, name TEXT NOT NULL, subject VARCHAR(64) NOT NULL,
        fingerprint CHAR(64) CHARACTER SET ascii NOT NULL, status VARCHAR(32) NOT NULL, error TEXT,
        created_at VARCHAR(40) CHARACTER SET ascii NOT NULL, UNIQUE KEY uq_material_subject(subject,fingerprint))''',
    '''CREATE TABLE IF NOT EXISTS chunks (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, material_id CHAR(36) CHARACTER SET ascii NOT NULL,
        text LONGTEXT NOT NULL, locator TEXT NOT NULL, ordinal INT NOT NULL,
        indexed TINYINT NOT NULL DEFAULT 0, embedding_model VARCHAR(255),
        KEY ix_chunks_material(material_id),
        FOREIGN KEY(material_id) REFERENCES materials(id) ON DELETE CASCADE)''',
    '''CREATE TABLE IF NOT EXISTS chunk_children (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, chunk_id CHAR(36) CHARACTER SET ascii NOT NULL,
        text LONGTEXT NOT NULL, ordinal INT NOT NULL,
        UNIQUE KEY uq_child_ordinal(chunk_id,ordinal),
        FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE)''',
    '''CREATE TABLE IF NOT EXISTS faq (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, material_id CHAR(36) CHARACTER SET ascii NOT NULL,
        chunk_id CHAR(36) CHARACTER SET ascii NOT NULL, subject VARCHAR(64) NOT NULL,
        question LONGTEXT NOT NULL, answer LONGTEXT NOT NULL, signature BINARY(32) NOT NULL,
        UNIQUE KEY uq_faq_signature(signature),
        FOREIGN KEY(material_id) REFERENCES materials(id) ON DELETE CASCADE,
        FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE)''',
    '''CREATE TABLE IF NOT EXISTS sessions (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, title TEXT NOT NULL,
        created_at VARCHAR(40) CHARACTER SET ascii NOT NULL, updated_at VARCHAR(40) CHARACTER SET ascii NOT NULL)''',
    '''CREATE TABLE IF NOT EXISTS messages (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, session_id CHAR(36) CHARACTER SET ascii NOT NULL,
        role VARCHAR(32) NOT NULL, content LONGTEXT NOT NULL, status VARCHAR(32) NOT NULL, citations LONGTEXT NOT NULL,
        created_at VARCHAR(40) CHARACTER SET ascii NOT NULL,
        seq BIGINT UNSIGNED NOT NULL AUTO_INCREMENT UNIQUE,
        KEY ix_messages_session(session_id,created_at,seq),
        FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE)''',
    '''CREATE TABLE IF NOT EXISTS questions (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, subject VARCHAR(64) NOT NULL,
        question LONGTEXT NOT NULL, options LONGTEXT NOT NULL, correct_index TINYINT NOT NULL,
        explanation LONGTEXT NOT NULL, citations LONGTEXT NOT NULL)''',
    '''CREATE TABLE IF NOT EXISTS quizzes (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, title TEXT NOT NULL, subject VARCHAR(64) NOT NULL,
        difficulty VARCHAR(32) NOT NULL, created_at VARCHAR(40) CHARACTER SET ascii NOT NULL)''',
    '''CREATE TABLE IF NOT EXISTS quiz_questions (
        quiz_id CHAR(36) CHARACTER SET ascii NOT NULL, question_id CHAR(36) CHARACTER SET ascii NOT NULL,
        ordinal INT NOT NULL, PRIMARY KEY(quiz_id,question_id), UNIQUE KEY uq_quiz_ordinal(quiz_id,ordinal),
        FOREIGN KEY(quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
        FOREIGN KEY(question_id) REFERENCES questions(id))''',
    '''CREATE TABLE IF NOT EXISTS attempts (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, quiz_id CHAR(36) CHARACTER SET ascii NOT NULL,
        submission_id VARCHAR(200) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL UNIQUE,
        correct INT NOT NULL, total INT NOT NULL,
        result LONGTEXT NOT NULL, created_at VARCHAR(40) CHARACTER SET ascii NOT NULL,
        FOREIGN KEY(quiz_id) REFERENCES quizzes(id))''',
    '''CREATE TABLE IF NOT EXISTS wrong_book (
        id CHAR(36) CHARACTER SET ascii PRIMARY KEY, question_id CHAR(36) CHARACTER SET ascii NOT NULL UNIQUE,
        selected TINYINT, wrong_count INT NOT NULL, mastered TINYINT NOT NULL,
        updated_at VARCHAR(40) CHARACTER SET ascii NOT NULL,
        FOREIGN KEY(question_id) REFERENCES questions(id))''',
))
