# flowhawk-sdk (Python)

The Flowhawk SDK for Python: a thin OpenTelemetry distribution that tags every span, log and metric with the business flow and step it belongs to, samples whole traces by the flow's collection policy, redacts attributes, and takes new settings from the Flowhawk control plane without a redeploy. It behaves the same as the Node SDK (`@flowhawk/sdk-node`).

```bash
pip install flowhawk-sdk
```

Python 3.10 or later. Docs: [flowhawk.dev/docs/sending-data](https://flowhawk.dev/docs/sending-data).

## Where it sends

On the hosted service, set these where the service runs. The key is a **Services** key from Settings > API keys.

```
FLOWHAWK_API_KEY=<ingest key>
FLOWHAWK_CONTROL_URL=https://api.flowhawk.dev
OTEL_EXPORTER_OTLP_ENDPOINT=https://ingest.flowhawk.dev
FLOWHAWK_ENVIRONMENT=production
```

Without the two addresses the SDK sends to a Flowhawk on this machine (`http://localhost:4000` and `http://localhost:4318`). Set `FLOWHAWK_ENVIRONMENT` where the service runs in production: flow health, flow alerts and the watcher count `production` and `prod` only, and an SDK with no environment reports `development`.

## Set up

Call `init` once, before importing your web framework:

```python
import flowhawk_sdk
flowhawk_sdk.init(service="recommendations")
```

Options: `service`, `version`, `environment`, `endpoint` (OTLP HTTP, default `OTEL_EXPORTER_OTLP_ENDPOINT` or `http://localhost:4318`), `control_url` (default `FLOWHAWK_CONTROL_URL` or `http://localhost:4000`), `api_key` (default `FLOWHAWK_API_KEY`; not needed in local dev mode), `code_skip` (default `FLOWHAWK_CODE_SKIP`), `instrumentations` (names to load, default all that apply), `console_logs=False` (or `FLOWHAWK_CONSOLE_LOGS=off`) to stop exporting `logging` records, and `instrument=False` to load no instrumentation.

What is traced with no code change: every OpenTelemetry instrumentation whose library your app has is loaded, as `opentelemetry-instrument` does, and the common ones come with the SDK: FastAPI, Django, Flask, Starlette and aiohttp; requests, httpx, urllib3 and aiohttp clients; psycopg, psycopg2, SQLAlchemy, asyncpg, PyMySQL, mysqlclient, MySQL Connector, sqlite3, MongoDB and Redis; Celery, Kafka (kafka-python and confluent-kafka), RabbitMQ (pika, aio-pika) and SQS; gRPC. Install any other `opentelemetry-instrumentation-*` package and it is loaded too. `OTEL_PYTHON_DISABLED_INSTRUMENTATIONS=redis,sqlite3` turns some off.

Errors and logs: a request that raises gets the exception on its span, named by its route (`GET /orders/{id}`). Records from the standard `logging` module are exported with their trace, span, flow and step; `logger.exception(...)` and `flowhawk_sdk.logger.error("charge failed", err=e)` carry the exception type, message and stack, so they show in Issues. An exception nothing catches (in the main thread or another thread) is sent as a FATAL log before the process exits as it would have.

## API

```python
# A job or queue consumer that no route matches
with flowhawk_sdk.with_step("payouts", "settle"):
    settle(batch)

# Who the request is for (an id, not an email): their page lists it, and issues count them
flowhawk_sdk.set_customer(account.id)

# An error you caught and handled: it becomes an issue and the request counts as failed
try:
    charge(order)
except PaymentError as e:
    flowhawk_sdk.record_error(e)

flowhawk_sdk.logger.info("payout settled")

# App metrics: flow and step come from the active request
flowhawk_sdk.count("orders.placed", 1, {"plan": "team"})
flowhawk_sdk.histogram("pdf.render_ms", ms)
flowhawk_sdk.gauge("queue.depth", lambda: queue.qsize(), {"queue": "emails"})

# An LLM call as a gen_ai span
with flowhawk_sdk.trace_llm(system="anthropic", model="claude-haiku-5-5", input=prompt) as call:
    reply = client.messages.create(...)
    call.record(output=text, input_tokens=reply.usage.input_tokens, output_tokens=reply.usage.output_tokens)
```

`shutdown()` flushes before exit; `current_config()` returns the config the control plane last sent.

## Tests

```bash
cd packages/sdk-python
pip install -e ".[test]"
pytest
```
