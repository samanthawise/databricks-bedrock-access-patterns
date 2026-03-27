# Accessing AWS Services from Databricks Apps

This example demonstrates how to call **Amazon Bedrock** and other AWS services (S3, SQS, etc.) from a **Databricks App**. It covers two complementary patterns that can be used together in production agents.

## Overview

| Pattern | Endpoint | Auth mechanism | Best for |
|---------|----------|----------------|----------|
| **1. Direct AWS SDK** | `POST /chat/direct` | AWS credentials from Databricks Secrets | Agent tools accessing any AWS service (S3, SQS, Bedrock, DynamoDB) |
| **2. Model Serving Gateway** | `POST /chat/gateway` | Databricks service principal (automatic) | LLM inference in production **(recommended)** |

**Why two patterns?**

- **Pattern 2 is recommended for LLM inference** because it provides AI Gateway benefits — unified guardrails, rate limiting, PII detection, MLflow tracing, usage tracking, and pay-per-token logging — without managing AWS credentials in your application code.
- **Pattern 1 is needed for non-LLM AWS services** (S3, SQS, DynamoDB, etc.) that your agent tools interact with. It also works for Bedrock if you prefer direct SDK access.

Both patterns can be used side-by-side in the same application.

---

## Prerequisites

- A Databricks workspace on AWS
- [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) installed and authenticated
- An AWS IAM user or role with permissions for the services you need

---

## Setup

### Step 1: Create a Databricks Secret Scope

Store your AWS credentials securely using [Databricks Secret Scopes](https://docs.databricks.com/security/secrets/index.html):

```bash
# Create the scope (one-time)
databricks secrets create-scope aws-credentials

# Store your AWS credentials
databricks secrets put-secret aws-credentials access-key-id --string-value "AKIA..."
databricks secrets put-secret aws-credentials secret-access-key --string-value "wJal..."
```

> **Security note:** Use an IAM user or role with least-privilege permissions scoped to only the services and actions your agents require:
> - `bedrock:InvokeModel` / `bedrock:Converse` for the specific models you need
> - `s3:GetObject`, `s3:ListBucket` for the specific buckets you need
> - `sqs:SendMessage`, `sqs:ReceiveMessage` for the specific queues you need

### Step 2: Create and deploy the app

```bash
# Create the app
databricks apps create bedrock-access-example

# Sync source code to workspace
databricks sync . /Workspace/Users/<your-email>/bedrock-access-example

# Deploy
databricks apps deploy bedrock-access-example \
  --source-code-path /Workspace/Users/<your-email>/bedrock-access-example
```

### Step 3: Add secret resources in the App UI

Navigate to **Compute > Apps > bedrock-access-example > Edit** and add the following resources:

| Resource type | Resource key | Secret scope | Secret key | Permission |
|---------------|-------------|--------------|------------|------------|
| Databricks secret | `aws-access-key-id` | `aws-credentials` | `access-key-id` | READ |
| Databricks secret | `aws-secret-access-key` | `aws-credentials` | `secret-access-key` | READ |

These are referenced via `valueFrom` in `app.yaml` and injected as `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` environment variables at runtime. The `boto3` SDK auto-discovers these — no additional configuration is required in your application code.

For more details, see: [Add a secret resource to a Databricks App](https://docs.databricks.com/dev-tools/databricks-apps/secrets.html)

### Step 4: Create a Model Serving endpoint (Pattern 2)

To use the recommended gateway pattern for LLM inference:

1. In the Databricks UI, go to **Serving > Create serving endpoint**
2. Configure:
   - **Name**: `bedrock-claude` (or your preferred name)
   - **Endpoint type**: External model
   - **Provider**: Amazon Bedrock
   - **Model**: `anthropic.claude-sonnet-4-20250514-v1:0`
   - **AWS region**: your target region (e.g. `eu-west-2`, `ap-south-1`)
   - **Authentication**: Instance profile, [Service Credential](https://docs.databricks.com/connect/unity-catalog/cloud-services/service-credentials.html), or AWS access keys

3. Add the endpoint as an app resource:

| Resource type | Resource key | Endpoint name | Permission |
|---------------|-------------|---------------|------------|
| Model serving endpoint | `serving-endpoint` | `bedrock-claude` | CAN_QUERY |

4. Update `SERVING_ENDPOINT_NAME` in `app.yaml` to match your endpoint name.

For more details, see: [External models in Mosaic AI Model Serving](https://docs.databricks.com/generative-ai/external-models/)

### Step 5: Redeploy to pick up resources

```bash
databricks apps deploy bedrock-access-example \
  --source-code-path /Workspace/Users/<your-email>/bedrock-access-example
```

---

## Configuration

All configuration is via environment variables in `app.yaml`:

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_ACCESS_KEY_ID` | Injected from secret resource | — |
| `AWS_SECRET_ACCESS_KEY` | Injected from secret resource | — |
| `AWS_DEFAULT_REGION` | AWS region for boto3 calls | `eu-west-2` |
| `BEDROCK_MODEL_ID` | Bedrock model identifier | `anthropic.claude-sonnet-4-20250514-v1:0` |
| `S3_BUCKET_NAME` | S3 bucket for the list example | `my-agent-data` |
| `SERVING_ENDPOINT_NAME` | Databricks Model Serving endpoint | `bedrock-claude` |

---

## Testing

```bash
APP_URL="https://<your-app-name>-<workspace-id>.aws.databricksapps.com"

# Health check
curl $APP_URL/health

# Interactive API docs (Swagger UI)
open $APP_URL/docs

# Pattern 1: Direct boto3 to Bedrock
curl -X POST $APP_URL/chat/direct \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarise the key benefits of data governance."}'

# Pattern 2: Via Model Serving gateway (recommended)
curl -X POST $APP_URL/chat/gateway \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarise the key benefits of data governance."}'

# S3 access example
curl "$APP_URL/s3/list?prefix=data/"
```

---

## Integration with LangGraph

Both patterns integrate directly with LangChain and LangGraph:

```python
import os
import boto3
from langchain_openai import ChatOpenAI

# --- Pattern 2: LLM via Model Serving (recommended) ---
# Uses the OpenAI-compatible API exposed by the serving endpoint.
# Works with ChatOpenAI, ChatLiteLLM, or any OpenAI-compatible client.

llm = ChatOpenAI(
    model="bedrock-claude",                                    # your endpoint name
    base_url=f"{os.environ['DATABRICKS_HOST']}/serving-endpoints",
    api_key=os.environ["DATABRICKS_TOKEN"],
)

# --- Pattern 1: AWS services in agent tools ---
# boto3 auto-discovers credentials from the injected env vars.

session = boto3.Session(region_name="eu-west-2")

def read_s3_document(bucket: str, key: str) -> str:
    """LangGraph tool: read a document from S3."""
    s3 = session.client("s3")
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read().decode("utf-8")

def send_sqs_message(queue_url: str, message: str) -> str:
    """LangGraph tool: send a message to an SQS queue."""
    sqs = session.client("sqs")
    sqs.send_message(QueueUrl=queue_url, MessageBody=message)
    return f"Message sent to {queue_url}"
```

---

## Further reading

- [Databricks Apps documentation](https://docs.databricks.com/dev-tools/databricks-apps/)
- [App secrets and environment variables](https://docs.databricks.com/dev-tools/databricks-apps/secrets.html)
- [External models in Mosaic AI Model Serving](https://docs.databricks.com/generative-ai/external-models/)
- [Unity Catalog Service Credentials (AWS)](https://docs.databricks.com/connect/unity-catalog/cloud-services/service-credentials.html)
- [AI Gateway overview](https://docs.databricks.com/ai-gateway/)

---

## Files

| File | Description |
|------|-------------|
| `app.py` | FastAPI application with both access patterns |
| `app.yaml` | Databricks App configuration (environment variables, resource references) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
