import base64
from types import SimpleNamespace
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings


class ModelProviderError(Exception):
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.code = status_code
        self.response = SimpleNamespace(headers=headers or {})
        self.details: dict[str, Any] = {}
        super().__init__(f"Azure OpenAI request failed with HTTP {status_code}")


class _AzureOpenAIModels:
    def __init__(self, settings: Settings) -> None:
        from openai import AzureOpenAI

        client_options: dict[str, Any] = {
            "azure_endpoint": settings.azure_openai_endpoint,
            "api_version": settings.azure_openai_api_version,
            "timeout": settings.azure_openai_timeout_seconds,
            "max_retries": 0,
        }
        if settings.azure_openai_use_managed_identity:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            credential = DefaultAzureCredential()
            client_options["azure_ad_token_provider"] = get_bearer_token_provider(
                credential,
                "https://cognitiveservices.azure.com/.default",
            )
            self._credential = credential
        else:
            client_options["api_key"] = settings.azure_openai_api_key
            self._credential = None
        self._client = AzureOpenAI(**client_options)
        self._settings = settings

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        from openai import APIStatusError

        del model
        options: dict[str, Any] = {
            "model": self._settings.azure_openai_embedding_deployment,
            "input": contents,
        }
        dimension = getattr(config, "output_dimensionality", None)
        if dimension is not None:
            options["dimensions"] = dimension
        try:
            result = self._client.embeddings.create(**options)
        except APIStatusError as error:
            raise self._provider_error(error) from error
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=item.embedding)
                for item in sorted(result.data, key=lambda item: item.index)
            ]
        )

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        from openai import APIStatusError

        del model
        options = self._completion_options(contents, config)
        try:
            result = self._client.chat.completions.create(**options)
        except APIStatusError as error:
            raise self._provider_error(error) from error
        choice = result.choices[0]
        usage = result.usage
        return SimpleNamespace(
            text=choice.message.content or "",
            usage_metadata=SimpleNamespace(
                prompt_token_count=usage.prompt_tokens if usage else None,
                candidates_token_count=usage.completion_tokens if usage else None,
            ),
        )

    def generate_content_stream(self, *, model: str, contents: Any, config: Any):
        from openai import APIStatusError

        del model
        options = self._completion_options(contents, config)
        options["stream"] = True
        try:
            response = self._client.chat.completions.create(**options)
        except APIStatusError as error:
            raise self._provider_error(error) from error

        def chunks():
            try:
                for item in response:
                    text = item.choices[0].delta.content
                    yield SimpleNamespace(text=text or "")
            except APIStatusError as error:
                raise self._provider_error(error) from error

        return chunks()

    def close(self) -> None:
        self._client.close()
        if self._credential is not None:
            self._credential.close()

    def _completion_options(self, contents: Any, config: Any) -> dict[str, Any]:
        system_instruction = getattr(config, "system_instruction", None)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": self._message_content(contents)})
        options: dict[str, Any] = {
            "model": self._settings.azure_openai_generation_deployment,
            "messages": messages,
        }
        response_format = getattr(config, "response_mime_type", None)
        if response_format == "application/json":
            options["response_format"] = {"type": "json_object"}
        temperature = getattr(config, "temperature", None)
        if temperature is not None:
            options["temperature"] = temperature
        max_tokens = getattr(config, "max_output_tokens", None)
        if max_tokens is not None:
            options["max_completion_tokens"] = max_tokens
        return options

    @staticmethod
    def _message_content(contents: Any) -> str | list[dict[str, Any]]:
        if isinstance(contents, str):
            return contents
        parts = []
        for part in contents:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
                continue
            inline_data = getattr(part, "inline_data", None)
            data = getattr(inline_data, "data", None)
            mime_type = getattr(inline_data, "mime_type", None)
            if not isinstance(data, bytes) or not isinstance(mime_type, str):
                raise TypeError("Azure OpenAI content contains an unsupported part")
            encoded = base64.b64encode(data).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                }
            )
        if len(parts) == 1 and parts[0]["type"] == "text":
            return parts[0]["text"]
        return parts

    @staticmethod
    def _provider_error(error: Any) -> ModelProviderError:
        response = getattr(error, "response", None)
        headers = dict(response.headers) if response is not None else {}
        return ModelProviderError(int(error.status_code), headers)


class AzureOpenAIClient:
    def __init__(self, settings: Settings) -> None:
        self.models = _AzureOpenAIModels(settings)

    def close(self) -> None:
        self.models.close()


def create_model_client(settings: Settings) -> Any:
    if settings.model_provider == "azure_openai":
        return AzureOpenAIClient(settings)

    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=settings.gemini_timeout_ms,
        ),
    )
