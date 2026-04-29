# Bedrock Configuration Fixes for Biomni

## Changes made to `/cv/home/wangh256/hanchen/Biomni/biomni/llm.py`

### 1. Switched to ChatBedrockConverse
**Problem:** `ChatBedrock` didn't properly handle `stop_sequences` - agent generated multiple `<execute>` blocks in one response.

**Cause:** `ChatBedrock` uses `stop` parameter but it wasn't working correctly for Anthropic models.

**Fix:** Switched from `ChatBedrock` to `ChatBedrockConverse` (newer recommended API) which has proper `stop_sequences` support.

### 2. Max Tokens
**Problem:** Responses were getting truncated mid-code.

**Cause:** Bedrock had no `max_tokens` set (other providers had 8192).

**Fix:** Added `max_tokens=8192` to config.

### 3. Read Timeout
**Problem:** `ReadTimeoutError` - Bedrock requests timing out.

**Cause:** Default timeout (60s) too short for Claude Sonnet 4.5 with long responses.

**Fix:** Added custom boto3 client with:
- `read_timeout=300` (5 minutes)
- `connect_timeout=60`
- `retries={"max_attempts": 3}`

## Final Bedrock Configuration

```python
elif source == "Bedrock":
    from langchain_aws import ChatBedrockConverse
    import boto3
    from botocore.config import Config

    bedrock_config = Config(
        read_timeout=300,  # 5 minutes
        connect_timeout=60,
        retries={"max_attempts": 3}
    )
    bedrock_client = boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        config=bedrock_config,
    )

    # Use ChatBedrockConverse (newer API with better stop sequence support)
    return ChatBedrockConverse(
        model=model,
        temperature=temperature,
        stop_sequences=stop_sequences,
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        max_tokens=8192,
        client=bedrock_client,
    )
```

## Key Differences: ChatBedrock vs ChatBedrockConverse

| Feature | ChatBedrock | ChatBedrockConverse |
|---------|-------------|---------------------|
| Stop param | `stop` (broken) | `stop_sequences` (works) |
| API | Legacy | New Converse API |
| Status | Deprecated | Recommended |

## Run Script Configuration

File: `/cv/data/regevlab/hanchen/orion_dev/biomni_discovery/run_biomni_discovery.py`

- AWS Profile: `spatialagent`
- Model: `us.anthropic.claude-sonnet-4-5-20250929-v1:0`
- Timeout: 7200 seconds (2 hours)
- Output: `discovery_results/run_X_TIMESTAMP/`
- Verified_Hypothesis.txt: Shared across runs (cumulative)

## Tested & Verified

Stop sequences tested and working:
```
LLM type: <class 'langchain_aws.chat_models.bedrock_converse.ChatBedrockConverse'>
stop_sequences=['</execute>', '</solution>']
✓ PASS: Response stopped before </execute>
```

## Date
2026-02-01
