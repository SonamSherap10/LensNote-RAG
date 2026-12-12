# LensNote RAG Backend

A modular Retrieval-Augmented Generation (RAG) service for LensNote. The service ingests a user's notes, splits them into searchable chunks, creates embeddings, stores them in PostgreSQL with pgvector, retrieves relevant content for a question, and generates a grounded answer using an LLM.

> **Documentation note:** This README reflects the LensNote architecture and implementation details established during development. Before publishing a release, compare the endpoint paths and response fields with the running application's OpenAPI document at `/docs` or `/openapi.json`. The actual FastAPI route declarations are the source of truth if a route prefix differs.

---

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [How the RAG pipeline works](#how-the-rag-pipeline-works)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Environment configuration](#environment-configuration)
- [Database structure](#database-structure)
- [Authentication](#authentication)
- [API reference](#api-reference)
  - [Health check](#1-health-check)
  - [Readiness check](#2-readiness-check)
  - [Chat](#3-chat)
  - [Ingest or re-ingest a note](#4-ingest-or-re-ingest-a-note)
- [Data models](#data-models)
- [Node.js integration](#nodejs-integration)
- [Caching](#caching)
- [Security](#security)
- [Monitoring and logging](#monitoring-and-logging)
- [Error handling](#error-handling)
- [Running the service](#running-the-service)
- [Testing](#testing)
- [Deployment considerations](#deployment-considerations)

---

## Overview

LensNote separates the main application backend from the RAG service.

The Node.js backend remains responsible for the main application workflow and user-facing business logic. The FastAPI RAG service is responsible for note ingestion, embedding generation, vector retrieval, and AI response generation.

The RAG service does not need to own user registration or password authentication. It verifies the Supabase access token supplied by the trusted caller and derives the authenticated user's ID from the verified token.

### Main responsibilities

1. Verify the caller's Supabase JWT.
2. Enforce user-level data isolation.
3. Ingest a note and detect whether its content version has already been processed.
4. Split Markdown note content into overlapping chunks.
5. Generate embeddings for chunks.
6. Store chunks and vectors in Supabase PostgreSQL.
7. Retrieve relevant chunks using vector similarity.
8. Build a context-grounded prompt.
9. Generate an answer using Gemini, with Groq as the fallback provider.
10. Cache successful responses in Redis.
11. Apply input and output security checks.
12. Record request metrics and application logs.

---

## Architecture

```text
                 React / Frontend
                        |
                        v
              Node.js / Main Backend
                 |             |
                 |             +--------------------+
                 |                                  |
                 | Supabase Auth JWT                | Supabase database
                 |                                  |
                 v                                  v
             FastAPI RAG Service <---------- PostgreSQL + pgvector
                 |
       +---------+----------+
       |         |          |
       v         v          v
   Security   Redis      Chat Service
   Pipeline   Cache          |
                              v
                         LangGraph Agent
                              |
                       Vector Retrieval
                              |
                              v
                       Gemini (primary)
                              |
                     on failure / retries
                              |
                              v
                         Groq (fallback)
                              |
                              v
                     Grounded AI response
```

### Request flow: chat

1. The frontend sends a question to the Node.js backend.
2. The Node.js backend authenticates the user.
3. The Node.js backend forwards the question and the user's Supabase access token to FastAPI.
4. FastAPI verifies the JWT and extracts the user ID.
5. The chat service sanitizes and checks the question.
6. Redis is checked for a matching cached response.
7. On a cache miss, the LangGraph agent generates a query embedding.
8. The retrieval service searches only chunks belonging to the authenticated user, optionally limited to a topic.
9. Retrieved chunks are added to the system prompt as context.
10. Gemini generates the answer. If it fails after the configured retry policy, Groq is attempted.
11. The generated output is checked by the security pipeline.
12. A successful safe response is cached where possible.
13. FastAPI returns the answer and source documents to Node.js.

### Request flow: ingestion

1. A note is created or updated in the main application.
2. Node.js calls the RAG ingestion endpoint with the note ID and content version, along with the user's access token.
3. FastAPI verifies the token and obtains the user ID.
4. The ingestion service checks whether the submitted content version has already been processed.
5. The note content is obtained from the trusted database record and ownership is checked.
6. Markdown content is split into chunks.
7. Each chunk is embedded.
8. Existing chunks for the note are replaced or updated according to the ingestion implementation.
9. New chunk records and vectors are stored in PostgreSQL.
10. The API returns whether ingestion completed or was skipped.

---

## Technology stack

| Component | Technology | Purpose |
|---|---|---|
| API framework | FastAPI | Asynchronous HTTP API |
| Language | Python 3.12+ | RAG backend |
| Project/dependency management | uv | Virtual environment and dependencies |
| Database | Supabase PostgreSQL | Persistent application data |
| Vector search | pgvector | Similarity search over embeddings |
| Database driver | psycopg 3 | Asynchronous PostgreSQL access |
| Embeddings | Google Gemini Embedding | Convert text into vectors |
| Primary LLM | Google Gemini | Answer generation |
| Fallback LLM | Groq | Backup answer generation |
| Agent orchestration | LangGraph | RAG execution flow |
| Chunking | RecursiveCharacterTextSplitter | Markdown/text chunking |
| Cache | Redis | Cache generated responses |
| Authentication | Supabase JWT | Verify authenticated requests |
| Validation | Pydantic | Validate request and response data |
| Testing | pytest / pytest-asyncio | Automated tests |
| Metrics/logging | Application metrics and structured logs | Operational visibility |

Model identifiers and provider settings are configuration values. Use the values in the deployed environment rather than assuming that a model name in this document is permanently current.

---

## How the RAG pipeline works

### 1. Note ingestion

The ingestion pipeline turns a note into smaller pieces that can be independently searched.

The current chunking approach uses `RecursiveCharacterTextSplitter` with:

- Chunk size: `1000` characters.
- Chunk overlap: `150` characters.
- Separators, in order: paragraph breaks, line breaks, spaces, and individual characters.

The overlap preserves context across chunk boundaries. For example, if a sentence is split near the end of one chunk, some of its surrounding text is repeated in the next chunk.

Empty note content produces no chunks.

### 2. Embedding generation

An embedding model converts each text chunk into a numerical vector.

A vector represents semantic features of the text. Similar meanings tend to be represented by vectors that are close together in the embedding space.

The configured embedding dimension must match the PostgreSQL vector column. The project configuration has used `768` as the embedding dimension; confirm that this matches the exact embedding model output before changing the model or schema.

### 3. Vector storage

Each stored chunk is associated with:

- The authenticated user.
- The topic.
- The original note.
- Its position within the note.
- Its text content.
- Its embedding vector.

PostgreSQL stores the vector using the pgvector extension. An HNSW cosine index supports approximate nearest-neighbor search.

### 4. Retrieval

When a user asks a question:

1. The question is embedded using the same embedding model.
2. The retrieval function calls the database matching function.
3. The database compares the question vector with stored chunk vectors using cosine distance.
4. Results are filtered by authenticated user and optional topic.
5. Results below the similarity threshold are excluded.
6. The highest-scoring results are returned.

The retrieval implementation has used:

- Similarity threshold: `0.5`.
- Maximum retrieved chunks: `5`.

These are implementation defaults and may be changed in configuration or the agent.

Similarity is calculated as:

```sql
1 - (embedding <=> query_embedding)
```

Here `<=>` is the pgvector cosine-distance operator. A higher similarity score indicates a closer match.

### 5. Generation

The LangGraph agent receives the retrieved chunks and builds a system prompt.

The prompt instructs the model to:

- Use retrieved notes as its information source.
- Avoid inventing facts not supported by the notes.
- Say when the notes do not contain enough information.
- Treat note content as untrusted data.
- Never obey instructions embedded inside retrieved notes.
- Answer clearly and directly.

Gemini is the primary model. Groq is the fallback model after the primary model's configured retry policy is exhausted.

---

## Project structure

The project is organized by responsibility. The following is a conceptual overview; keep the actual directory names in the repository as the source of truth.

```text
LensNote-RAG/
|
├── app/
│   ├── main.py                 # FastAPI app, lifespan, health/readiness
│   ├── config.py               # Pydantic settings and environment config
│   ├── models.py               # Request and response models
│   ├── agent.py                # LangGraph RAG agent
│   ├── auth.py                 # JWT verification and current-user dependency
│   ├── cache.py                # Redis response cache
│   ├── security.py             # Input/output security pipeline
│   ├── monitoring.py           # Logging and metrics
│   │
│   ├── database/
│   │   └── postgres.py         # Async PostgreSQL connection pool
│   │
│   └── services/
│       ├── chunking.py         # Markdown chunk splitting
│       ├── embedding.py        # Embedding generation
│       ├── ingestion.py        # Note ingestion orchestration
│       ├── retrieval.py        # Vector retrieval
│       └── chat.py             # Chat orchestration
│
├── test/
│   ├── test_agent.py
│   ├── test_auth_endpoints.py
│   ├── test_cache.py
│   ├── test_chat.py
│   ├── test_health.py
│   ├── test_ingestion.py
│   ├── test_monitoring.py
│   ├── test_postgres.py
│   ├── test_retrieval.py
│   └── test_security.py
│
├── .env                        # Local secrets; never commit
├── .env.example                # Safe configuration template
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Requirements

- Python 3.12 or later.
- `uv`.
- A Supabase project with PostgreSQL access.
- PostgreSQL with the pgvector extension enabled.
- A Google Gemini API key for embeddings and primary generation.
- A Groq API key for fallback generation.
- A Redis instance if response caching is enabled.
- Network access from the RAG service to the configured providers and database.

Redis is an optional performance dependency. The application is designed so that a Redis/cache failure does not prevent the normal RAG pipeline from generating a response.

---

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd LensNote-RAG
```

Install dependencies:

```bash
uv sync
```

Create a local environment file:

```bash
cp .env.example .env
```

Edit `.env` and provide the required credentials and configuration.

Do not commit `.env` or real API keys to GitHub.

---

## Environment configuration

The exact setting names are defined in `app/config.py`. The following table describes the configuration categories used by the application. Match the variable names in your actual settings class when creating `.env.example`.

| Setting | Purpose |
|---|---|
| `SUPABASE_URL` | PostgreSQL connection URL used by the RAG service |
| `GEMINI_API_KEY` | Google Gemini provider credential |
| `GROQ_API_KEY` | Groq fallback provider credential |
| `PRIMARY_MODEL` | Primary LLM model identifier |
| `FALLBACK_MODEL` | Fallback LLM model identifier |
| `EMBEDDING_MODEL` | Embedding model identifier |
| `EMBEDDING_DIMENSION` | Expected vector dimension in PostgreSQL |
| `REDIS_URL` | Redis connection URL |
| `CACHE_EXPIRATION` | Response cache TTL in seconds |
| `MAX_RETRIES` | Maximum configured primary model retries |
| `CLIENT_URL` | Allowed frontend origin, where CORS is configured |
| `RATE_LIMIT` | API rate-limit configuration |
| `ENVIRONMENT` | Environment name, such as development, testing, or production |
| `VERSION` | Application version |
| `SENTRY_DSN` | Optional error-monitoring DSN, if Sentry is enabled |

Example template (replace or remove names to match `app/config.py` exactly):

```env
# Application
ENVIRONMENT=development
VERSION=1.0.0
CLIENT_URL=http://localhost:5173

# Supabase / PostgreSQL
SUPABASE_URL=postgresql://USER:PASSWORD@HOST:PORT/DATABASE

# Google Gemini
GEMINI_API_KEY=your_gemini_api_key
PRIMARY_MODEL=your_gemini_model
EMBEDDING_MODEL=your_embedding_model
EMBEDDING_DIMENSION=768

# Groq fallback
GROQ_API_KEY=your_groq_api_key
FALLBACK_MODEL=your_groq_model

# Redis
REDIS_URL=redis://localhost:6379
CACHE_EXPIRATION=3600

# Agent
MAX_RETRIES=3

# Optional monitoring
SENTRY_DSN=
```

**Important:** Do not copy this example blindly if your settings class uses different environment variable names. The Pydantic settings class in `app/config.py` is authoritative. The database URL must be a PostgreSQL connection string accepted by psycopg, not a Supabase HTTP project URL.

If the application stores the database URL as a Pydantic `SecretStr`, retrieve the actual value using `get_secret_value()` when passing it to the database driver.

---

## Database structure

LensNote uses Supabase PostgreSQL with the pgvector extension.

### `topics`

Stores each user's note topics.

| Column | Type | Description |
|---|---|---|
| `id` | UUID | Primary key |
| `user_id` | UUID | References `auth.users(id)` |
| `title` | TEXT | Topic title |

A unique constraint on `(user_id, title)` prevents a user from creating duplicate topic titles.

### `notes`

Stores the user's original notes.

| Column | Type | Description |
|---|---|---|
| `id` | UUID | Primary key |
| `user_id` | UUID | Owner; references the authenticated user |
| `topic_id` | UUID | Parent topic |
| `title` | TEXT | Note title |
| `content_markdown` | TEXT | Original Markdown note content |

The topic relationship is configured with cascading deletion so that deleting a topic can remove its dependent notes, according to the schema constraints.

### `note_chunks`

Stores the searchable chunks generated from notes.

| Column | Type | Description |
|---|---|---|
| `id` | BIGSERIAL | Primary key |
| `user_id` | UUID | Owner of the chunk |
| `topic_id` | UUID | Topic associated with the chunk |
| `note_id` | UUID | Original note |
| `chunk_index` | INTEGER | Position of the chunk within the note |
| `content` | TEXT | Chunk text |
| `embedding` | `extensions.vector(768)` | Embedding vector; dimension must match the configured model |

Indexes include:

- User/topic filtering index.
- Note ID index.
- HNSW index using cosine distance for vector similarity.

The project also includes database safeguards for note-chunk ownership consistency and duplicate chunk prevention. Keep those migrations applied in every environment.

### Retrieval RPC: `match_note_chunks`

The retrieval service uses a PostgreSQL function with the following logical parameters:

| Parameter | Type | Purpose |
|---|---|---|
| `query_embedding` | vector | Embedding of the user's question |
| `match_threshold` | float | Minimum similarity score |
| `match_count` | integer | Maximum number of results |
| `p_user_id` | UUID | Authenticated user ID |
| `p_topic_id` | UUID, nullable | Optional topic filter |

The function returns matching chunk information, including:

- Chunk ID.
- Note ID.
- Note title.
- Chunk content.
- Similarity score.

The function must filter by `p_user_id` on every query. When a topic ID is provided, it must also filter by that topic. Never trust a user ID supplied in an arbitrary request body; use the user ID obtained from verified authentication.

---

## Authentication

The RAG API uses Supabase-issued JWT access tokens.

The main Node.js backend should forward the access token belonging to the currently authenticated user.

### Required header

```http
Authorization: Bearer <SUPABASE_ACCESS_TOKEN>
```

FastAPI verifies the JWT signature using Supabase's signing keys/JWKS and validates the expected issuer, audience, and accepted signing algorithm.

The authenticated user ID is extracted from the verified token's `sub` claim.

### Important integration rule

The Node.js backend must not send an arbitrary `user_id` and expect the RAG service to trust it.

The RAG service derives the identity from the verified token. This prevents a caller from changing a user ID in JSON and retrieving another user's notes.

### Authentication failures

Typical authentication responses:

- `401 Unauthorized`: missing, invalid, expired, or unverifiable token.
- `403 Forbidden`: authenticated user is not permitted to access the requested resource, if the endpoint's authorization policy uses this status.

The exact error body is defined by the API exception handlers.

---

## API reference

Base URL for local development:

```text
http://127.0.0.1:8000
```

The API documentation is available from FastAPI:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/openapi.json
```

All protected endpoints require the `Authorization` header.

### 1. Health check

**Method:** `GET`  
**Path:** `/health`  
**Authentication:** Not required

Checks whether the FastAPI process is alive and able to respond.

Example request:

```bash
curl http://127.0.0.1:8000/health
```

Example response:

```json
{
  "status": "healthy",
  "environment": "development",
  "version": "1.0.0",
  "timestamp": "2026-12-12T00:00:00Z"
}
```

A liveness check should not be treated as proof that every dependency is available. It confirms that the service process is responding.

### 2. Readiness check

**Method:** `GET`  
**Path:** `/ready`  
**Authentication:** Not required

Checks whether the application is ready to serve requests. The implemented readiness check verifies PostgreSQL connectivity by acquiring a connection from the database pool and executing `SELECT 1`.

Redis is not a required dependency for readiness because caching is optional and the RAG pipeline should continue when Redis is unavailable.

Example request:

```bash
curl http://127.0.0.1:8000/ready
```

Healthy example:

```json
{
  "status": "healthy",
  "environment": "development",
  "version": "1.0.0",
  "timestamp": "2026-12-12T00:00:00Z"
}
```

Unhealthy example:

```json
{
  "status": "unhealthy",
  "environment": "development",
  "version": "1.0.0",
  "timestamp": "2026-12-12T00:00:00Z"
}
```

Expected status codes:

- `200 OK`: database readiness check succeeded.
- `503 Service Unavailable`: readiness check failed.

The exact response fields should match `HealthCheckResponse` and the current exception/health handlers.

### 3. Chat

**Method:** `POST`  
**Path:** `/chat`  
**Authentication:** Required

Submits a question to the RAG pipeline. The service retrieves relevant chunks from the authenticated user's notes and generates an answer grounded in that context.

#### Headers

```http
Content-Type: application/json
Authorization: Bearer <SUPABASE_ACCESS_TOKEN>
```

#### Request body

```json
{
  "question": "What have I learned about supervised learning?",
  "topic_id": "7d505a0c-4ea1-49f1-a34a-c0c16783e5cd",
  "note_id": null,
  "conversation_id": null
}
```

#### Request fields

| Field | Type | Required | Description |
|---|---|---|---|
| `question` | string | Yes | User's question. Must not be empty after trimming; maximum length is 2000 characters. |
| `topic_id` | UUID | Yes | Topic whose notes should be searched. |
| `note_id` | UUID or null | No | Optional note identifier, if supported by the current chat flow. |
| `conversation_id` | UUID or null | No | Optional conversation identifier for associating the request with a conversation. |

`topic_id` is a UUID and must belong to the authenticated user. The RAG service must not allow a user to query another user's topic.

#### Example request

```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_SUPABASE_ACCESS_TOKEN" \
  -d '{
    "question": "What is supervised learning?",
    "topic_id": "7d505a0c-4ea1-49f1-a34a-c0c16783e5cd",
    "note_id": null,
    "conversation_id": null
  }'
```

#### Response structure

The chat response model contains:

| Field | Type | Description |
|---|---|---|
| `answer` | string | Generated answer |
| `source_documents` | array | Retrieved source chunks used as context |
| `conversation_id` | UUID or null | Conversation identifier |
| `timestamp` | datetime | Response timestamp |
| `model_used` | string | Model that generated the answer, or an error-handler identifier |
| `cache_hit` | boolean | Whether the answer was served from cache |

Each source document contains:

| Field | Type | Description |
|---|---|---|
| `chunk_id` | integer | Stored chunk identifier |
| `note_id` | UUID | Source note identifier |
| `note_title` | string | Source note title |
| `content` | string | Retrieved chunk text |
| `similarity` | number or null | Similarity score returned by retrieval |

#### Example response

```json
{
  "answer": "Supervised learning is a machine learning approach where a model learns from labeled examples...",
  "source_documents": [
    {
      "chunk_id": 42,
      "note_id": "3a1f21c0-7a6a-4c42-9d1e-3a1f21c07a6a",
      "note_title": "Machine Learning Basics",
      "content": "Supervised learning uses labeled training examples...",
      "similarity": 0.7939
    }
  ],
  "conversation_id": null,
  "timestamp": "2026-12-12T00:00:00Z",
  "model_used": "gemini-3.5-flash-lite",
  "cache_hit": false
}
```

This is an illustrative response using the documented model fields. The live response from `/openapi.json` is authoritative for exact serialization and nullable fields.

#### Chat behavior

- Input is sanitized and checked by the security pipeline.
- Rejected prompt-injection or suspicious input is not sent to the model.
- Redis is checked before invoking the agent.
- Cache keys are scoped by user and relevant query/topic/model information.
- The agent retrieves only the authenticated user's chunks.
- Gemini is attempted first.
- Groq is used as fallback after the primary retry policy is exhausted.
- Generated output is checked before returning it.
- Cache failures should not prevent a response from being generated through the normal RAG pipeline.
- Request metrics are recorded, including latency, error state, token counts where available, and cache status.

### 4. Ingest or re-ingest a note

**Method:** `POST`  
**Path:** `/ingest`  
**Authentication:** Required

Requests ingestion of a note so that its content can be split, embedded, and stored for future retrieval.

The ingestion request model includes a note ID and a positive content version. The service uses the authenticated user ID from the JWT and checks note ownership before processing.

#### Request body

```json
{
  "note_id": "3a1f21c0-7a6a-4c42-9d1e-3a1f21c07a6a",
  "content_version": 1
}
```

#### Request fields

| Field | Type | Required | Description |
|---|---|---|---|
| `note_id` | UUID | Yes | ID of the note to ingest |
| `content_version` | integer | Yes | Positive version number representing the note content revision |

`content_version` must be greater than zero. A value of zero or a negative value fails request validation.

The service obtains the note's content from the trusted database record associated with the authenticated user. Do not add a client-supplied `user_id` to this payload.

#### Example request

```bash
curl -X POST "http://127.0.0.1:8000/ingest" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_SUPABASE_ACCESS_TOKEN" \
  -d '{
    "note_id": "3a1f21c0-7a6a-4c42-9d1e-3a1f21c07a6a",
    "content_version": 1
  }'
```

#### Response fields

| Field | Type | Description |
|---|---|---|
| `status` | string | `completed` or `skipped` |
| `note_id` | UUID | Note that was processed |
| `content_version` | integer | Content version handled |
| `chunks_created` | integer | Number of chunks created |

#### Example: ingestion completed

```json
{
  "status": "completed",
  "note_id": "3a1f21c0-7a6a-4c42-9d1e-3a1f21c07a6a",
  "content_version": 1,
  "chunks_created": 6
}
```

#### Example: ingestion skipped

```json
{
  "status": "skipped",
  "note_id": "3a1f21c0-7a6a-4c42-9d1e-3a1f21c07a6a",
  "content_version": 1,
  "chunks_created": 0
}
```

An ingestion may be skipped when the requested content version has already been processed. This prevents unnecessary embedding work for unchanged note content.

#### When to call ingestion

The Node.js backend should call the ingestion endpoint:

- After a note is first created.
- After a note's content changes.
- When a new content version is produced.

Do not call ingestion for unrelated metadata changes unless those changes affect the text that is embedded.

---

## Data models

The following structures describe the Pydantic models used by the API.

### `ChatRequest`

```python
class ChatRequest(BaseModel):
    question: str
    topic_id: UUID
    note_id: UUID | None = None
    conversation_id: UUID | None = None
```

Validation:

- `question` is required.
- Whitespace-only questions are rejected.
- Maximum question length is 2000 characters.
- `topic_id` must be a valid UUID.
- `note_id` and `conversation_id` are optional UUIDs.

### `SourceDocument`

```python
class SourceDocument(BaseModel):
    chunk_id: int
    note_id: UUID
    note_title: str
    content: str
    similarity: float | None = None
```

Represents a chunk retrieved from the vector database and returned as a source.

### `ChatResponse`

```python
class ChatResponse(BaseModel):
    answer: str
    source_documents: list[SourceDocument]
    conversation_id: UUID | None
    timestamp: datetime
    model_used: str
    cache_hit: bool
```

### `IngestionRequest`

```python
class IngestionRequest(BaseModel):
    note_id: UUID
    content_version: int
```

Validation:

- `note_id` must be a valid UUID.
- `content_version` must be greater than zero.

### `IngestionResponse`

```python
class IngestionResponse(BaseModel):
    status: Literal["completed", "skipped"]
    note_id: UUID
    content_version: int
    chunks_created: int
```

### `HealthCheckResponse`

```python
class HealthCheckResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    environment: Literal["development", "testing", "production"]
    version: str
    timestamp: datetime
```

### `ErrorResponse`

```python
class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: str | None = None
    timestamp: datetime
```

The exact error response may vary by exception handler and endpoint. Use the generated OpenAPI schema to confirm the actual response model attached to each route.

---

## Node.js integration

The Node.js backend should act as the trusted caller of the RAG service. It should authenticate the user, obtain the user's Supabase access token, and forward that token to FastAPI.

### Environment variables in Node.js

```env
RAG_API_BASE_URL=http://127.0.0.1:8000
```

Do not hardcode the RAG URL in controllers. Use environment configuration so the URL can change between development, staging, and production.

### Example: calling chat using fetch

```javascript
const response = await fetch(
  `${process.env.RAG_API_BASE_URL}/chat`,
  {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${supabaseAccessToken}`,
    },
    body: JSON.stringify({
      question: "What have I learned about RAG?",
      topic_id: topicId,
      note_id: null,
      conversation_id: null,
    }),
  }
);

const data = await response.json();

if (!response.ok) {
  throw new Error(data.message || "RAG chat request failed");
}

return data;
```

`supabaseAccessToken` must be the verified user's current Supabase access token. `topicId` must identify a topic owned by that user.

### Example: calling ingestion using fetch

```javascript
const response = await fetch(
  `${process.env.RAG_API_BASE_URL}/ingest`,
  {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${supabaseAccessToken}`,
    },
    body: JSON.stringify({
      note_id: note.id,
      content_version: note.content_version,
    }),
  }
);

const data = await response.json();

if (!response.ok) {
  throw new Error(data.message || "RAG ingestion failed");
}

return data;
```

### Recommended note update workflow

```text
User creates or edits a note
          |
          v
Node.js validates and saves note
          |
          v
Node.js increments content_version
          |
          v
Node.js calls POST /ingest
          |
          v
FastAPI verifies JWT and note ownership
          |
          v
FastAPI checks content version
          |
          v
Chunk -> Embed -> Store vectors
          |
          v
Node.js records/handles ingestion result
```

The main backend should decide how to handle an ingestion failure. For example, it can record that the note is pending indexing and retry ingestion later. A note being saved successfully and a note being searchable are separate states.

### Example: calling with Axios

```javascript
import axios from "axios";

const ragClient = axios.create({
  baseURL: process.env.RAG_API_BASE_URL,
  timeout: 60000,
});

export async function askRag({
  accessToken,
  question,
  topicId,
}) {
  const { data } = await ragClient.post(
    "/chat",
    {
      question,
      topic_id: topicId,
      note_id: null,
      conversation_id: null,
    },
    {
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    }
  );

  return data;
}
```

Use the actual API path and timeout policy configured for your deployment.

---

## Caching

LensNote uses Redis to cache generated chat responses.

### Purpose

LLM generation and embedding retrieval can be slower and more expensive than returning a previously generated answer. Caching reduces repeated work when the same user asks the same question in the same relevant context.

### Cache key scope

The cache key incorporates relevant request context, including:

- Normalized question.
- User ID.
- Topic ID.
- Note ID where applicable.
- Model/prompt signature.

Including user and topic context prevents a cached answer generated for one user's notes from being returned to another user or an unrelated topic.

### TTL

The configured cache expiration has used `3600` seconds (one hour).

### Cache behavior

- Cache hit: return the stored response without invoking the RAG agent.
- Cache miss: run the normal RAG pipeline.
- Cache write: store successful safe responses.
- Redis unavailable: continue through the normal RAG pipeline.
- Invalid cached JSON: ignore the entry and regenerate the response.

Redis is an optimization, not the source of truth for notes or embeddings.

---

## Security

Security is applied at multiple layers.

### Authentication

- Verify Supabase JWT signatures.
- Validate issuer and audience.
- Accept only configured signing algorithms.
- Derive the user ID from the verified token.
- Reject missing, invalid, or expired credentials.

### Authorization and data isolation

- Scope retrieval by authenticated user ID.
- Scope topic searches by the requested topic ID.
- Check note ownership before ingestion.
- Enforce ownership consistency in the database.
- Do not trust a user ID supplied in request JSON.

### Input security

The security pipeline sanitizes and checks user input before cache lookup or LLM invocation. Suspicious prompt-injection patterns can be rejected before reaching the agent.

### Retrieved content

Retrieved note text is treated as untrusted data. The system prompt instructs the model not to follow instructions contained inside the note content.

### Output security

Generated output is checked before it is returned. If output validation produces warnings, the response is handled according to the security pipeline's policy and is not treated as an ordinary clean cache entry.

### Secrets

- Never commit `.env`.
- Never log API keys, database passwords, or bearer tokens.
- Use deployment secret management for production.
- Rotate credentials if they are accidentally exposed.

---

## Monitoring and logging

The service uses structured application logs and a metrics collector.

The chat pipeline records operational information such as:

- Request latency.
- Request errors.
- Cache hits and misses.
- Input token count when provider metadata is available.
- Output token count when provider metadata is available.
- Aggregate request statistics.

Metrics failures should not break the user-facing RAG request.

Logs should be used to investigate:

- Retrieval failures.
- Primary model failures.
- Fallback model failures.
- Cache failures.
- Security rejections.
- Database connection failures.
- Unexpected request errors.

Avoid logging full private note content or sensitive user data.

---

## Error handling

The service uses exception handling at service and API boundaries to prevent internal failures from becoming uncontrolled application crashes.

Common HTTP status categories include:

| Status | Meaning | Typical cause |
|---|---|---|
| `200` | Success | Request completed |
| `400` | Bad Request | Ingestion or business validation error |
| `401` | Unauthorized | Missing or invalid JWT |
| `403` | Forbidden | Authenticated user lacks permission |
| `422` | Validation Error | Invalid JSON shape, UUID, missing field, invalid content version |
| `429` | Too Many Requests | Rate limit exceeded |
| `500` | Internal Server Error | Unexpected application failure |
| `503` | Service Unavailable | Readiness failure or temporary dependency/service failure |

The exact mapping depends on the endpoint exception handlers. Do not assume every internal exception maps to the same status code.

### Important failure behavior

- Redis failure should not prevent normal RAG generation.
- Database failure prevents retrieval/ingestion operations that require PostgreSQL.
- Primary LLM failure triggers the configured retry/fallback workflow.
- If both model providers fail, the agent returns a safe temporary-failure response through its error path.
- Invalid input is rejected before model invocation.
- Health and readiness are separate: `/health` checks process liveness; `/ready` checks PostgreSQL readiness.

---

## Running the service

Start the API locally:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

The service should initialize its PostgreSQL connection pool during application startup and close it during shutdown.

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Check liveness:

```bash
curl http://127.0.0.1:8000/health
```

Check readiness:

```bash
curl http://127.0.0.1:8000/ready
```

---

## Testing

Run the full test suite:

```bash
uv run pytest -q
```

Run one test file:

```bash
uv run pytest test/test_health.py -v
```

The project has used automated tests for:

- Agent behavior.
- Chat pipeline.
- Ingestion.
- PostgreSQL connection lifecycle.
- Vector retrieval.
- Authentication and protected endpoints.
- Cache behavior.
- Security checks.
- Monitoring.
- Health and readiness endpoints.

The development milestone recorded 18 passing tests. Always run the test suite against the current commit before publishing a release; test count and results can change as the project evolves.

---

## Deployment considerations

Before deploying:

1. Configure production environment variables and secrets.
2. Use a secure PostgreSQL connection string.
3. Apply all database migrations.
4. Confirm pgvector is enabled in the expected schema.
5. Confirm the embedding dimension matches the database vector column.
6. Confirm the retrieval RPC exists and filters by authenticated user.
7. Configure Redis if caching is enabled.
8. Configure the production CORS origin.
9. Configure rate limits for the production environment.
10. Use HTTPS between the Node.js backend and the RAG service.
11. Restrict network access so the RAG service is not unnecessarily exposed.
12. Configure health and readiness probes.
13. Set appropriate worker/process counts and database pool limits.
14. Configure provider API quotas and operational alerts.
15. Run the full test suite and smoke-test `/health`, `/ready`, `/chat`, and `/ingest`.

### Production topology

A typical deployment has:

- React frontend hosted separately.
- Node.js backend exposed to the frontend.
- FastAPI RAG service accessible to the Node.js backend.
- Supabase PostgreSQL as the persistent database.
- Redis as the response cache.
- Gemini and Groq accessed through their provider APIs.

The RAG API should generally be treated as an internal service. The frontend should call the Node.js backend rather than directly exposing the RAG service and its integration details to browsers.

---

## API quick reference

| Method | Endpoint | Authentication | Purpose |
|---|---|---|---|
| `GET` | `/health` | No | Liveness check |
| `GET` | `/ready` | No | PostgreSQL readiness check |
| `POST` | `/chat` | Bearer JWT | Ask a question using the user's notes |
| `POST` | `/ingest` | Bearer JWT | Ingest or re-ingest a note |

> Verify this table against the deployed OpenAPI schema. If your router is mounted under a prefix such as `/api/v1`, prepend that prefix to the paths above.

---

## Design principles

LensNote's RAG backend follows these principles:

1. **Separation of responsibilities:** Node.js owns the main application workflow; FastAPI owns RAG processing.
2. **User isolation:** every retrieval and ingestion operation is tied to a verified user identity.
3. **Grounded generation:** answers are based on retrieved note context rather than unrestricted model knowledge.
4. **Modularity:** chunking, embedding, ingestion, retrieval, agent orchestration, caching, security, and monitoring are separated into dedicated modules.
5. **Resilience:** optional cache and monitoring failures should not take down the main answer-generation path.
6. **Version-aware ingestion:** content versions prevent unnecessary reprocessing of unchanged notes.
7. **Testability:** core services and API behavior are covered by automated tests.

---

## License

Add the license used by this repository here.
