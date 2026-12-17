# Azure Blob RAG Chatbot

A command-line chatbot that answers questions using documents indexed from Azure Blob Storage. Azure AI Search retrieves relevant content, and Azure OpenAI generates a conversational answer grounded in that content.

## Project Flow

```text
Azure Blob Storage
        |
        | Azure AI Search data source, indexer, and index
        v
Azure AI Search index
        |
        | Text search, or optional vector search
        v
rag.py retrieves up to five relevant results
        |
        | Retrieved context + recent conversation
        v
Azure OpenAI chat deployment (GPT-5 mini)
        |
        v
Answer in the terminal and append session output to chat_log.txt
```

Blob import and indexing are configured in Azure AI Search. This Python project queries the resulting index; it does not upload blobs or create the Search data source, index, or indexer.

## Requirements

- Python 3.10 or later
- An Azure OpenAI resource with chat and embedding deployments
- An Azure AI Search service with an index populated from your Blob Storage documents
- The Search index's searchable content field should contain the document text

Install dependencies from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, run this in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Configuration

Create a `.env` file in the project directory using `.env.example` as a template, then set the values for your Azure resources:

| Variable | Purpose |
| --- | --- |
| `AZURE_OAI_ENDPOINT` | Azure OpenAI resource endpoint |
| `AZURE_OAI_KEY` | Azure OpenAI API key |
| `AZURE_OAI_DEPLOYMENT` | Chat model deployment name, for example `gpt-5-mini` |
| `AZURE_OAI_EMBEDDING_DEPLOYMENT` | Embedding deployment name, for example `text-embedding-3-large` |
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search service endpoint |
| `AZURE_SEARCH_KEY` | Azure AI Search API key |
| `AZURE_SEARCH_INDEX` | Name of the populated Search index |
| `AZURE_OAI_API_VERSION` | Optional API version; defaults to `2024-10-21` in the script |
| `AZURE_SEARCH_VECTOR_FIELD` | Optional vector field in the Search index; when omitted, the script uses text search |

Keep `.env` private and do not commit it. The API keys grant access to your Azure resources.

## Run the Chatbot

From the project directory, with the virtual environment active:

```powershell
python .\rag.py
```

Enter questions at the `You:` prompt. The chatbot uses up to five retrieved results and includes up to four previous question-and-answer turns as conversational context. Type `exit`, `quit`, or `bye` to end the session.

Conversation history is kept in memory for the current process only; it is not restored when you start the program again. The assistant does not print document sources in the terminal.

## Search Behavior

- If `AZURE_SEARCH_VECTOR_FIELD` is not set, retrieval uses Azure AI Search text search.
- If it is set, the script creates a query embedding and attempts vector search against that field. If vector search fails, it logs the failure and falls back to text search.
- The configured vector field must exist in the index, be a vector field, and have a compatible dimension for the embedding deployment.
- Search result extraction checks common content fields such as `content`, `chunk`, `text`, and `content_text`. If your index uses a different content field, update the field mapping in `retrieve_context` in `rag.py`.

## Logging

Terminal output and application log messages are appended to `chat_log.txt` in the project directory. This includes user prompts and assistant replies, so treat the log as potentially sensitive and remove or protect it according to your data-handling requirements.

## Project Files

- `rag.py`: Loads configuration, searches the index, builds the prompt, calls Azure OpenAI, runs the chat loop, and writes logs.
- `.env.example`: Template for required environment variables.
- `requirements.txt`: Python package dependencies.
- `chat_log.txt`: Runtime log file created/appended by the application.
