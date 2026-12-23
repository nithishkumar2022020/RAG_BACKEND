import base64
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from app.core.config import Settings
from app.services.azure_openai import AzureOpenAIClient, create_model_client


def _settings(**overrides):
    return Settings(
        model_provider="azure_openai",
        azure_openai_endpoint="https://models.example.test",
        azure_openai_api_key="test-key",
        azure_openai_generation_deployment="chat-deployment",
        azure_openai_embedding_deployment="embedding-deployment",
        _env_file=None,
        **overrides,
    )


def test_azure_openai_factory_uses_deployments_and_adapts_embeddings():
    with patch("openai.AzureOpenAI") as client_factory:
        client = create_model_client(_settings())
        client.models._client.embeddings.create.return_value.data = [
            SimpleNamespace(index=1, embedding=[0.4, 0.5, 0.6]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3]),
        ]

        result = client.models.embed_content(
            model="legacy-model-name",
            contents=["one", "two"],
            config=SimpleNamespace(output_dimensionality=3),
        )

    assert client_factory.call_args.kwargs["azure_endpoint"] == "https://models.example.test"
    assert result.embeddings[0].values == [0.1, 0.2, 0.3]
    assert result.embeddings[1].values == [0.4, 0.5, 0.6]
    assert client.models._client.embeddings.create.call_args.kwargs == {
        "model": "embedding-deployment",
        "input": ["one", "two"],
        "dimensions": 3,
    }


def test_azure_openai_adapts_json_generation_and_usage_metadata():
    with patch("openai.AzureOpenAI"):
        client = AzureOpenAIClient(_settings())
        client.models._client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"result":"ok"}'))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
        )

        response = client.models.generate_content(
            model="ignored-alias",
            contents="Generate JSON",
            config=SimpleNamespace(
                system_instruction="Use evidence only",
                response_mime_type="application/json",
                temperature=0,
                max_output_tokens=100,
            ),
        )

    request = client.models._client.chat.completions.create.call_args.kwargs
    assert request["model"] == "chat-deployment"
    assert request["response_format"] == {"type": "json_object"}
    assert request["max_completion_tokens"] == 100
    assert response.text == '{"result":"ok"}'
    assert response.usage_metadata.prompt_token_count == 12


def test_azure_openai_converts_visual_page_parts_to_data_urls():
    image = types.Part.from_bytes(data=b"png-data", mime_type="image/png")
    with patch("openai.AzureOpenAI"):
        client = AzureOpenAIClient(_settings())

        content = client.models._message_content(["Describe the page", image])

    assert content[0] == {"type": "text", "text": "Describe the page"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"png-data").decode("ascii")
    )


def test_azure_openai_streaming_adapts_chat_completion_chunks():
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=" world"))]),
    ]
    with patch("openai.AzureOpenAI"):
        client = AzureOpenAIClient(_settings())
        client.models._client.chat.completions.create.return_value = iter(chunks)

        response = list(
            client.models.generate_content_stream(
                model="ignored-alias",
                contents="Say hello",
                config=SimpleNamespace(system_instruction="Be brief"),
            )
        )

    assert [item.text for item in response] == ["Hello", " world"]
