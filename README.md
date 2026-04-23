GPT-5 Enterprise Workflow Assistant

Overview
This project provides a GPT-5 powered enterprise assistant for natural-language search across internal documents.
Documents are embedded and stored in SQLite, then retrieved for grounded responses via REST APIs.

Tech Stack
- Python + Flask REST APIs
- OpenAI GPT-5 + embeddings
- SQLite
- n8n workflow integration via API triggers

Core Capabilities
- Document ingestion and indexing with embeddings
- Semantic search over indexed enterprise documents
- Chat endpoint with retrieval-augmented context
- Workflow endpoints for n8n-driven indexing, alerts, and daily reports

Setup
1. Install dependencies:
	 pip install -r requirements.txt

2. Configure environment variables in .env:
	 OPENAI_API_KEY=your_key
	 CHAT_MODEL=gpt-5
	 EMBEDDING_MODEL=text-embedding-3-small
	 EMBEDDING_PROVIDER=auto
	 EMBEDDING_FALLBACK_ENABLED=true
	 LOCAL_EMBEDDING_DIM=1536
	 WORKFLOW_TOKEN=optional_shared_secret_for_n8n

3. Run the API:
	 python app.py

Embedding Modes
- auto: Uses OpenAI embeddings when available. Falls back to local deterministic embeddings when OpenAI is not configured or fails.
- local: Always uses local deterministic embeddings (no OpenAI calls for embeddings).
- openai: Always uses OpenAI embeddings and does not switch providers unless EMBEDDING_FALLBACK_ENABLED=true.

API Endpoints

GET /
- Health and capability summary.

POST /api/v1/documents
- Ingest a single document.
- Body:
	{
		"text": "policy content",
		"source": "confluence",
		"metadata": {"department": "finance", "doc_id": "FIN-102"}
	}

POST /api/v1/search
- Semantic search over indexed docs.
- Body:
	{
		"query": "expense approval threshold",
		"top_k": 5
	}

POST /api/v1/chat
- RAG chat using retrieved documents as context.
- Body:
	{
		"question": "What is our travel reimbursement policy?",
		"top_k": 5
	}

POST /api/v1/workflows/index
- Batch ingestion endpoint for n8n.
- Requires header X-Workflow-Token when WORKFLOW_TOKEN is set.
- Body:
	{
		"source": "n8n",
		"documents": [
			{
				"text": "doc text",
				"metadata": {"doc_id": "OPS-1"}
			}
		]
	}

GET /api/v1/workflows/alerts
- Returns simple operational alerts for automation flows.
- Requires header X-Workflow-Token when WORKFLOW_TOKEN is set.

GET /api/v1/workflows/daily-report
- Returns report payload with total document count and recent ingested items.
- Requires header X-Workflow-Token when WORKFLOW_TOKEN is set.

Backward Compatibility
- Legacy routes remain available:
	- POST /upload (alias of /api/v1/documents)
	- POST /ask (alias of /api/v1/chat)

n8n Workflow Ideas
- Indexing pipeline:
	Cron/Webhook -> Fetch source docs -> Transform -> POST /api/v1/workflows/index
- Alerts pipeline:
	Cron -> GET /api/v1/workflows/alerts -> IF alerts exist -> Slack/Email
- Daily reporting pipeline:
	Cron -> GET /api/v1/workflows/daily-report -> Format summary -> Email/Teams

n8n Template File
- Import this workflow JSON directly in n8n:
	n8n/enterprise-workflow-template.json
- After import, update baseUrl and workflowToken values in the Set nodes.

n8n Credential-Based Template
- Import this workflow JSON to avoid hardcoding workflowToken in Set nodes:
	n8n/enterprise-workflow-credential-template.json
- In n8n, create an HTTP Header Auth credential:
	- Header Name: X-Workflow-Token
	- Header Value: your WORKFLOW_TOKEN value
- Attach that credential to each HTTP Request node after import.

n8n Environment URL Template
- Import this workflow JSON to use an n8n environment variable for API base URL:
	n8n/enterprise-workflow-env-template.json
- Configure n8n environment variable:
	- ASSISTANT_API_BASE_URL=https://your-api-host
- This template falls back to http://localhost:5000 when ASSISTANT_API_BASE_URL is not set.
- Keep using HTTP Header Auth credential for X-Workflow-Token.