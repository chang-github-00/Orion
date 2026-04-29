"""
LLM and Embedding Model Factory for Azure OpenAI, Anthropic Claude, Google Gemini, AWS Bedrock, and Voyage AI

Supported Models (2025):
- GPT-5 family: gpt-5, gpt-5-mini, gpt-5-nano, gpt-5.1, gpt-5.2 (400K context)
  - gpt-5-codex, gpt-5-pro (require registration)
- GPT-4o family: gpt-4o (128K context)
- O-series reasoning: o1, o1-mini, o3, o3-mini, o3-pro, o4-mini (200K context)
- GPT-4.1 family: gpt-4.1, gpt-4.1-mini, gpt-4.1-nano (1M context)
- Claude Sonnet 4.5: claude-sonnet-4-5-20250929 (200K/1M context, 64K output)
- Claude Haiku 4.5: claude-haiku-4-5-20251001 (200K context, 64K output)
- Claude Opus 4.5: claude-opus-4-5-20251101 (200K context, 32K output)
- Gemini 2.5 Pro: gemini-2.5-pro (1M context, 65K output, adaptive thinking)
- Gemini 2.5 Flash: gemini-2.5-flash (1M context, 65K output, best price-performance)
- Gemini 3 Pro Preview: gemini-3-pro-preview (latest preview)
- Gemini 3 Flash Preview: gemini-3-flash-preview (latest preview)
- AWS Bedrock Claude: us.anthropic.claude-* (via SSO profile)

Required environment variables:
- AZURE_OPENAI_API_KEY_SC: Azure OpenAI API key for Sweden Central
- AZURE_OPENAI_API_KEY_EUS2: Azure OpenAI API key for East US 2
- ANTHROPIC_API_KEY: Anthropic API key for Claude models
- GOOGLE_API_KEY: Google API key for Gemini models
- VOYAGE_API_KEY: Voyage AI API key for embedding models (optional, commented out)

For AWS Bedrock:
- Configure AWS SSO profile in ~/.aws/config (default profile: "spatialagent")
- Run `aws sso login --profile spatialagent` before using Bedrock models

AWS Bedrock Setup (HPC):
  1. Add SSO profile to ~/.aws/config:
     ```
     [profile spatialagent]
     sso_start_url = https://d-996713358d.awsapps.com/start
     sso_region = eu-central-1
     sso_account_id = 924305740533
     sso_role_name = common-usecase-pwrusr
     region = us-west-2
     output = json
     ```
  2. Login from a node with internet access (e.g., login node, not compute node):
     ```
     ml load awscli        # Load AWS CLI module on HPC
     aws sso login --profile spatialagent
     ```
  3. Credentials are cached (~8-12 hours) and can be used from compute nodes
"""

import os, logging, tiktoken, warnings
warnings.filterwarnings("ignore")
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# Model family constants
REASONING_MODELS = ("o1", "o3", "o4", "gpt-5")  # Models with special parameter handling

# Bedrock model prefixes (Claude via AWS)
BEDROCK_MODEL_PREFIXES = (
    "anthropic.claude-",      # Standard Bedrock Claude
    "us.anthropic.claude-",   # Cross-region inference
    "amazon.titan-",
    "meta.llama-",
    "mistral.",
    "cohere.",
    "ai21.",
)

class BedrockConfig:
    """AWS Bedrock configuration using SSO profile."""
    PROFILE_NAME = os.environ.get("AWS_PROFILE", "spatialagent")
    REGION = os.environ.get("AWS_REGION", "us-west-2")

    @classmethod
    def get_boto3_client(cls, profile_name: str = None, region_name: str = None):
        """Get boto3 bedrock-runtime client using SSO profile."""
        import boto3
        profile = profile_name or cls.PROFILE_NAME
        region = region_name or cls.REGION
        session = boto3.Session(profile_name=profile)
        return session.client("bedrock-runtime", region_name=region)


# Extended Thinking for Bedrock (uncomment to use)
# Ref: https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference-extended-thinking.html
# def bedrock_converse_with_thinking(model_id, messages, budget_tokens=10000, max_tokens=16000):
#     import boto3
#     client = boto3.Session(profile_name="spatialagent").client("bedrock-runtime", region_name="us-west-2")
#     response = client.converse(
#         modelId=model_id, messages=messages,
#         inferenceConfig={"maxTokens": max_tokens},
#         additionalModelRequestFields={"thinking": {"type": "enabled", "budget_tokens": budget_tokens}}
#     )
#     result = {"thinking": "", "text": "", "usage": response.get("usage", {})}
#     for block in response.get("output", {}).get("message", {}).get("content", []):
#         if "reasoningContent" in block:
#             result["thinking"] = block["reasoningContent"].get("reasoningText", {}).get("text", "")
#         elif "text" in block:
#             result["text"] = block["text"]
#     return result


class AzureConfig:
    """Azure OpenAI configuration"""
    # https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle
    # https://learn.microsoft.com/en-us/azure/ai-foundry/openai/overview

    API_VERSION = "2024-10-21"  # Using stable GA version
    API_VERSION_PREVIEW = "2025-04-01-preview"  # For preview features
    API_KEY_EUS2 = os.environ.get("AZURE_OPENAI_API_KEY_EUS2", "")
    API_KEY_SC = os.environ.get("AZURE_OPENAI_API_KEY_SC", "")
    URL_SC = "https://regevlab-swedencentral-test.openai.azure.com/"
    URL_EUS2 = "https://regevlab-eastus2-test.openai.azure.com/"

    # Models available in Sweden Central
    SWEDEN_CENTRAL_MODELS = {
        "gpt-4o",
        "o1", "o1-mini", "o3", "o3-mini", "o3-pro", "o4-mini",
        "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
        "gpt-5.1", "gpt-5.2",  # Latest GPT-5 series
        "text-embedding-3-large"
    }

    # Models available in East US 2
    EAST_US2_MODELS = {
        "gpt-5", "gpt-5-mini", "gpt-5-nano",
        "gpt-5-codex", "gpt-5-pro",  # Require registration
        "text-embedding-3-small"
    }

    @classmethod
    def get_credentials(cls, model_type: str, use_preview: bool = True):
        """Get Azure credentials based on model type."""
        api_version = cls.API_VERSION_PREVIEW if use_preview else cls.API_VERSION

        if model_type in cls.SWEDEN_CENTRAL_MODELS:
            return cls.API_KEY_SC, cls.URL_SC, api_version
        if model_type in cls.EAST_US2_MODELS:
            return cls.API_KEY_EUS2, cls.URL_EUS2, api_version
        raise ValueError(f"Model {model_type} not supported")

# API cost rates (dollars per 1,000 tokens)
# Updated based on current Azure OpenAI pricing: https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/#pricing
api_rates = {
    # GPT-4o family
    "gpt-4o": {"prompt": 0.0025, "completion": 0.01},
    
    # O-series reasoning models
    "o1": {"prompt": 0.015, "completion": 0.06},
    "o1-mini": {"prompt": 0.0015, "completion": 0.006},
    "o3": {"prompt": 0.01, "completion": 0.03},
    "o3-mini": {"prompt": 0.0011, "completion": 0.0044},
    "o3-pro": {"prompt": 0.02, "completion": 0.08},
    "o4-mini": {"prompt": 0.01, "completion": 0.03},
    
    # GPT-4.1 family
    "gpt-4.1": {"prompt": 0.01, "completion": 0.03},
    "gpt-4.1-mini": {"prompt": 0.0015, "completion": 0.006},
    "gpt-4.1-nano": {"prompt": 0.00075, "completion": 0.003},
    
    # GPT-5 family (2025-08-07 release, 400K context)
    "gpt-5": {"prompt": 0.02, "completion": 0.08},
    "gpt-5-mini": {"prompt": 0.002, "completion": 0.008},
    "gpt-5-nano": {"prompt": 0.001, "completion": 0.004},
    "gpt-5-codex": {"prompt": 0.025, "completion": 0.1},  # Optimized for coding (2025-09-11) - Requires registration
    "gpt-5-pro": {"prompt": 0.03, "completion": 0.12},    # Advanced reasoning (2025-10-06) - Requires registration
    "gpt-5.1": {"prompt": 0.02, "completion": 0.08},      # Latest GPT-5 series
    "gpt-5.2": {"prompt": 0.025, "completion": 0.1},      # Latest GPT-5 series
    
    # Claude models (updated from https://docs.anthropic.com/en/docs/about-claude/models/overview)
    # Current Claude Models (2025)
    "claude-sonnet-4-5-20250929": {"prompt": 0.003, "completion": 0.015},  # Best balance
    "claude-haiku-4-5-20251001": {"prompt": 0.0008, "completion": 0.004},  # Fastest
    "claude-opus-4-5-20251101": {"prompt": 0.015, "completion": 0.075},    # Most capable
    # Legacy Claude models (still available)
    "claude-sonnet-4-20250514": {"prompt": 0.003, "completion": 0.015},
    "claude-3-7-sonnet-20250219": {"prompt": 0.003, "completion": 0.015},
    "claude-3-5-haiku-20241022": {"prompt": 0.0008, "completion": 0.004},
    "claude-3-haiku-20240307": {"prompt": 0.00025, "completion": 0.00125},
    
    # Azure OpenAI Embeddings
    "text-embedding-3-large": {"prompt": 0.00013, "completion": 0},
    "text-embedding-3-small": {"prompt": 0.00002, "completion": 0},

    # Google Gemini models (1M context)
    # Ref: https://ai.google.dev/gemini-api/docs/pricing
    "gemini-2.5-pro": {"prompt": 0.00125, "completion": 0.01},  # Up to 200K tokens: $1.25/$10 per 1M tokens
    "gemini-2.5-flash": {"prompt": 0.0003, "completion": 0.0025},  # $0.30/$2.50 per 1M tokens
    "gemini-3-pro-preview": {"prompt": 0.002, "completion": 0.012},  # Preview pricing
    "gemini-3-flash-preview": {"prompt": 0.0005, "completion": 0.003},  # Preview pricing

    # AWS Bedrock Claude models (same pricing as direct Anthropic API)
    # Ref: https://aws.amazon.com/bedrock/pricing/
    "us.anthropic.claude-sonnet-4-20250514-v1:0": {"prompt": 0.003, "completion": 0.015},
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": {"prompt": 0.003, "completion": 0.015},
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": {"prompt": 0.0008, "completion": 0.004},
    "us.anthropic.claude-opus-4-5-20251101-v1:0": {"prompt": 0.015, "completion": 0.075},
    "anthropic.claude-3-5-sonnet-20241022-v2:0": {"prompt": 0.003, "completion": 0.015},
    "anthropic.claude-3-5-haiku-20241022-v1:0": {"prompt": 0.0008, "completion": 0.004},

    # Voyage AI Embeddings (recommended by Anthropic) - commented out for now
    # "voyage-3-large": {"prompt": 0.00012, "completion": 0},
    # "voyage-3.5": {"prompt": 0.00008, "completion": 0},
    # "voyage-3.5-lite": {"prompt": 0.00002, "completion": 0},
    # "voyage-code-3": {"prompt": 0.00012, "completion": 0},
    # "voyage-finance-2": {"prompt": 0.00012, "completion": 0},
}


class CostCallback(BaseCallbackHandler):
    """Cost tracking callback with improved error handling and logging."""
    def __init__(self, model: str):
        self.rates = api_rates.get(model, {"prompt": 0.002, "completion": 0.002})
        try:
            self.enc = tiktoken.encoding_for_model(model)
        except Exception as e:
            logging.warning(f"Failed to get tokenizer for {model}, using default: {e}")
            self.enc = tiktoken.get_encoding("cl100k_base")