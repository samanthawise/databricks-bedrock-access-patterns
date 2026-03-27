"""
Databricks App: AWS Bedrock Access Patterns
============================================
Demonstrates two ways to call AWS Bedrock from a Databricks App:
  1. Direct boto3 (credentials from Databricks Secret Scopes)
  2. Via Databricks Model Serving external model endpoint (recommended)

Reference example for LangGraph agent deployments.
"""

import json
import os
from contextlib import asynccontextmanager
from typing import Optional

import boto3
import openai
import uvicorn
from databricks.sdk import WorkspaceClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
AWS_REGION = os.environ.get("AWS_DEFAULT_REGION", "eu-west-2")
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-sonnet-4-20250514-v1:0")
S3_BUCKET = os.environ.get("S3_BUCKET_NAME", "my-agent-data")
SERVING_ENDPOINT = os.environ.get("SERVING_ENDPOINT_NAME", "bedrock-claude")

# Detect if running inside a Databricks App (env vars auto-injected)
IS_DATABRICKS_APP = bool(os.environ.get("DATABRICKS_APP_NAME"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_boto3_session() -> boto3.Session:
    """
    Build a boto3 session from secret-sourced env vars.
    In Databricks Apps, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are
    injected from the secret resources configured in app.yaml / the UI.
    """
    return boto3.Session(
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name=AWS_REGION,
    )


def get_workspace_host() -> str:
    """Return workspace URL with https:// prefix."""
    host = os.environ.get("DATABRICKS_HOST", "")
    if host and not host.startswith("http"):
        host = f"https://{host}"
    return host


def get_databricks_token() -> Optional[str]:
    """Get OAuth token for Model Serving calls."""
    try:
        w = WorkspaceClient()
        if w.config.token:
            return w.config.token
        headers = w.config.authenticate()
        if headers and "Authorization" in headers:
            return headers["Authorization"].replace("Bearer ", "")
    except Exception as e:
        print(f"Warning: could not get Databricks token: {e}")
    return None


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 1024


class ChatResponse(BaseModel):
    pattern: str
    response: str
    model: str


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Starting app  |  IS_DATABRICKS_APP={IS_DATABRICKS_APP}")
    print(f"AWS region={AWS_REGION}  |  Bedrock model={BEDROCK_MODEL_ID}")
    print(f"Serving endpoint={SERVING_ENDPOINT}")
    yield

app = FastAPI(
    title="Bedrock Access Example",
    description="Two patterns for calling AWS Bedrock from Databricks Apps",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Pattern 1 -- Direct boto3 to Bedrock
# ---------------------------------------------------------------------------
@app.post("/chat/direct", response_model=ChatResponse)
async def chat_direct(req: ChatRequest):
    """
    Call Amazon Bedrock directly using boto3.
    AWS credentials come from Databricks Secret Scopes, injected as env vars.

    This is the pattern you would use inside LangGraph tool nodes that need
    raw AWS access (Bedrock, S3, SQS, etc.).
    """
    try:
        session = get_boto3_session()
        bedrock = session.client("bedrock-runtime", region_name=AWS_REGION)

        # Bedrock converse API (works for Claude, Titan, Mistral, etc.)
        response = bedrock.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": req.message}],
                }
            ],
            inferenceConfig={"maxTokens": req.max_tokens, "temperature": 0.7},
        )

        output_text = response["output"]["message"]["content"][0]["text"]
        return ChatResponse(
            pattern="direct-boto3",
            response=output_text,
            model=BEDROCK_MODEL_ID,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bedrock direct call failed: {e}")


# ---------------------------------------------------------------------------
# Pattern 1 bonus -- S3 access (same credentials)
# ---------------------------------------------------------------------------
@app.get("/s3/list")
async def s3_list_objects(prefix: str = ""):
    """
    Example: list objects in an S3 bucket using the same AWS credentials.
    Demonstrates that agent tools can access any AWS service.
    """
    try:
        session = get_boto3_session()
        s3 = session.client("s3", region_name=AWS_REGION)
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix, MaxKeys=20)
        keys = [obj["Key"] for obj in response.get("Contents", [])]
        return {"bucket": S3_BUCKET, "prefix": prefix, "keys": keys}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"S3 list failed: {e}")


# ---------------------------------------------------------------------------
# Pattern 2 -- Via Databricks Model Serving (recommended)
# ---------------------------------------------------------------------------
@app.post("/chat/gateway", response_model=ChatResponse)
async def chat_gateway(req: ChatRequest):
    """
    Call Bedrock through a Databricks Model Serving external model endpoint.
    Uses the OpenAI-compatible API, so LangChain / LangGraph ChatOpenAI works.

    Benefits:
      - AI Gateway: rate limiting, guardrails, usage tracking
      - Unified auth (Databricks tokens, no AWS creds needed in app code)
      - Pay-per-token logging in system tables
      - Easy model swapping without app redeployment

    This is the RECOMMENDED pattern for LLM inference in production agents.
    """
    try:
        host = get_workspace_host()
        token = get_databricks_token()

        if not host or not token:
            raise HTTPException(
                status_code=503,
                detail="Databricks host/token not available. Is the serving-endpoint resource configured?",
            )

        client = openai.OpenAI(
            api_key=token,
            base_url=f"{host}/serving-endpoints",
        )

        response = client.chat.completions.create(
            model=SERVING_ENDPOINT,
            messages=[{"role": "user", "content": req.message}],
            max_tokens=req.max_tokens,
            temperature=0.7,
        )

        return ChatResponse(
            pattern="model-serving-gateway",
            response=response.choices[0].message.content,
            model=SERVING_ENDPOINT,
        )

    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"Model Serving call failed: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gateway call failed: {e}")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "is_databricks_app": IS_DATABRICKS_APP,
        "aws_region": AWS_REGION,
        "bedrock_model": BEDROCK_MODEL_ID,
        "serving_endpoint": SERVING_ENDPOINT,
        "aws_key_configured": bool(os.environ.get("AWS_ACCESS_KEY_ID")),
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
