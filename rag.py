import os
import sys
from datetime import datetime
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery


LOG_FILE = os.path.join(os.path.dirname(__file__), "chat_log.txt")


class Tee:
    def __init__(self, stream, log_path):
        self.stream = stream
        self.log_path = log_path

    def write(self, data):
        if data:
            self.stream.write(data)
            self.stream.flush()
            with open(self.log_path, "a", encoding="utf-8") as log_file:
                log_file.write(data)

    def flush(self):
        self.stream.flush()


def write_log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] {message}\n")


def load_config():
    load_dotenv()

    config = {
        "azure_oai_endpoint": os.getenv("AZURE_OAI_ENDPOINT"),
        "azure_oai_key": os.getenv("AZURE_OAI_KEY"),
        "azure_oai_api_version": os.getenv("AZURE_OAI_API_VERSION", "2024-10-21"),
        "azure_oai_chat_deployment": os.getenv("AZURE_OAI_DEPLOYMENT", "gpt-5-mini"),
        "azure_oai_embedding_deployment": os.getenv("AZURE_OAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
        "azure_search_endpoint": os.getenv("AZURE_SEARCH_ENDPOINT"),
        "azure_search_key": os.getenv("AZURE_SEARCH_KEY"),
        "azure_search_index": os.getenv("AZURE_SEARCH_INDEX"),
        "azure_search_vector_field": os.getenv("AZURE_SEARCH_VECTOR_FIELD"),
    }

    required = [
        "azure_oai_endpoint",
        "azure_oai_key",
        "azure_oai_chat_deployment",
        "azure_oai_embedding_deployment",
        "azure_search_endpoint",
        "azure_search_key",
        "azure_search_index",
    ]
    missing = [name for name in required if not config.get(name)]
    if missing:
        raise ValueError(f"Missing required settings: {', '.join(missing)}")

    return config


def create_embedding(client, text, deployment_name):
    response = client.embeddings.create(model=deployment_name, input=[text])
    return response.data[0].embedding


def retrieve_context(search_client, query, embedding_client=None, embedding_deployment=None, vector_field=None):
    retrieved_docs = []
    top_k = 5

    write_log(f"Retrieving context for: {query}")

    try:
        if vector_field and embedding_client and embedding_deployment:
            try:
                embedding = create_embedding(embedding_client, query, embedding_deployment)
                vector_query = VectorizedQuery(
                    vector=embedding,
                    k_nearest_neighbors=top_k,
                    fields=vector_field,
                )
                results = search_client.search(
                    search_text=query,
                    vector_queries=[vector_query],
                    top=top_k,
                )
            except Exception as exc:
                write_log(f"Vector search failed, falling back to text search: {exc}")
                print(f"Vector search unavailable, using text search: {exc}")
                results = search_client.search(
                    search_text=query,
                    top=top_k,
                )
        else:
            results = search_client.search(
                search_text=query,
                top=top_k,
            )
    except Exception as exc:
        write_log(f"Search request failed: {exc}")
        print(f"Search request failed: {exc}")
        return retrieved_docs

    for result in results:
        title = (
            result.get("title")
            or result.get("metadata_storage_name")
            or result.get("name")
            or "Document"
        )
        content = (
            result.get("content")
            or result.get("chunk")
            or result.get("text")
            or result.get("content_text")
            or ""
        )
        source = (
            result.get("metadata_storage_path")
            or result.get("source")
            or result.get("url")
            or ""
        )
        if isinstance(content, str) and content.strip():
            retrieved_docs.append({"title": title, "content": content, "source": source})

    return retrieved_docs


def build_prompt(history, question, docs):
    if not docs:
        context_text = "No retrieved documents were found."
    else:
        context_blocks = []
        for index, doc in enumerate(docs, start=1):
            context_blocks.append(f"[{index}] Title: {doc['title']}\nContent: {doc['content']}")
        context_text = "\n\n".join(context_blocks)

    past_messages = ""
    if history:
        past_messages = "\n".join(
            [f"User: {item['user']}\nAssistant: {item['assistant']}" for item in history[-4:]]
        )

    return (
        "You are a helpful assistant. Use the retrieved context to answer the user's question. "
        "If the answer is not in the context, say that you do not have enough information. "
        "Keep the response concise and conversational.\n\n"
        f"Previous conversation:\n{past_messages}\n\n"
        f"Retrieved context:\n{context_text}\n\n"
        f"Current user question: {question}"
    )


def main():
    try:
        sys.stdout = Tee(sys.stdout, LOG_FILE)
        sys.stderr = Tee(sys.stderr, LOG_FILE)

        config = load_config()

        openai_client = AzureOpenAI(
            api_key=config["azure_oai_key"],
            azure_endpoint=config["azure_oai_endpoint"],
            api_version=config["azure_oai_api_version"],
        )

        search_client = SearchClient(
            endpoint=config["azure_search_endpoint"],
            index_name=config["azure_search_index"],
            credential=AzureKeyCredential(config["azure_search_key"]),
        )

        write_log("Chat session started")
        print("Chat started. Type 'exit' to end the conversation.\n")
        history = []

        while True:
            question = input("You: ").strip()
            write_log(f"User: {question}")

            if not question:
                write_log("Empty input received")
                print("Please enter a question or type 'exit' to quit.\n")
                continue

            if question.lower() in {"exit", "quit", "bye"}:
                write_log("User ended the chat")
                print("Assistant: Goodbye!")
                break

            print("\nAssistant is retrieving relevant information...")
            docs = retrieve_context(
                search_client=search_client,
                query=question,
                embedding_client=openai_client,
                embedding_deployment=config["azure_oai_embedding_deployment"],
                vector_field=config["azure_search_vector_field"],
            )

            prompt = build_prompt(history, question, docs)

            response = openai_client.chat.completions.create(
                model=config["azure_oai_chat_deployment"],
                max_completion_tokens=800,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant grounded in the retrieved Azure AI Search content. Answer naturally and concisely."},
                    {"role": "user", "content": prompt},
                ],
            )

            answer = response.choices[0].message.content or ""
            write_log(f"Assistant: {answer}")
            print(f"\nAssistant: {answer}\n")
            history.append({"user": question, "assistant": answer})

    except Exception as ex:
        write_log(f"Error: {ex}")
        print(f"An error occurred: {ex}")


if __name__ == "__main__":
    main()

