import os
import httpx


class SwitchableLlmClient:
    """Unified OpenAI-compatible client for local or Zhipu cloud models."""

    def __init__(
        self,
        provider: str = "local",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.provider = provider.strip().lower()
        if self.provider not in {"local", "zhipu"}:
            raise ValueError("provider must be 'local' or 'zhipu'")

        self.timeout = timeout

        if self.provider == "local":
            self.base_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("LOCAL_LLM_BASE_URL")
                or "http://127.0.0.1:18080/v1"
            ).rstrip("/")
            self.model = (
                model
                or os.environ.get("MODEL_ID")
                or os.environ.get("LOCAL_LLM_MODEL")
                or "qwen-local"
            )
            self.api_key = (
                api_key
                or os.environ.get("OPENAI_API_KEY")
                or os.environ.get("LOCAL_LLM_API_KEY")
                or "local-llm"
            )
        else:
            self.base_url = (
                base_url
                or os.environ.get("ZHIPU_BASE_URL")
                or "https://open.bigmodel.cn/api/paas/v4"
            ).rstrip("/")
            self.model = model or os.environ.get("ZHIPU_MODEL") or "glm-4-flash"
            self.api_key = api_key or os.environ.get("ZHIPU_API_KEY")
            if not self.api_key:
                raise ValueError("ZHIPU_API_KEY is required when provider='zhipu'")
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._client = None

    async def create_chat_completion(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = "auto",
        stream: bool = False,
    ) -> dict:
        print(f"正在调用大语言模型（provider={self.provider}, model={self.model}）...")
        await self.start()
        assert self._client is not None
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
        }
        if tools is not None:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        response = await self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
        )
        response.raise_for_status()
        response = response.json()
        print("大语言模型响应成功。")
        return response

    async def generate(self, prompt: str, system_prompt: str) -> str:
        """
        Backward-compatible helper. New code should prefer create_chat_completion.
        """
        try:
            response = await self.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                tools=None,
                tool_choice=None,
                stream=False,
            )
            return response["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            detail = e.response.text
            print(f"调用LLM API时发生HTTP错误: {e.response.status_code} - {detail}")
            return self._format_error_finish(
                f"调用{self.provider}模型失败（HTTP {e.response.status_code}），请检查API配置与额度。"
            )
        except httpx.RequestError as e:
            print(f"调用LLM API时发生网络错误: {e}")
            if self.provider == "local":
                return self._format_error_finish(
                    "本地大模型未连接成功。请先启动 llama-server（127.0.0.1:18080）后重试。"
                )
            return self._format_error_finish(
                "云端模型网络不可达，请检查网络或稍后重试。"
            )
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return self._format_error_finish(
                f"调用{self.provider}模型异常，请检查配置和服务状态。"
            )

    @staticmethod
    def _format_error_finish(message: str) -> str:
        return (
            "Thought: 当前无法继续执行工具链，需要先修复模型连接。\n"
            f"Action: Finish[{message}]"
        )
