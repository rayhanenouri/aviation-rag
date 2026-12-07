"""Judge LLM adapters for DeepEval and RAGAS (eval environment only).

Default judge: qwen3.8-27b on Groq, a different model family from the generator (gpt-oss-120b),
so the generator never grades its own answers. Gemini is an optional second judge, used on a
small subset to measure inter-judge agreement (its free tier allows only ~20 calls a day).
"""

import os

from deepeval.models import DeepEvalBaseLLM

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
JUDGES = {
    "qwen3.8-27b": ("groq", "qwen/qwen3.8-27b"),
    "gemini-3.5-flash": ("gemini", "gemini-3.5-flash"),
}
DEFAULT_JUDGE = "qwen3.8-27b"


class GroqJudge(DeepEvalBaseLLM):
    """DeepEval judge on Groq: temperature 0, JSON mode whenever DeepEval asks for a schema.

    The original src/evaluate.py judge ignored the schema argument, so DeepEval had to parse
    free-form text; returning a validated pydantic object removes that failure mode.
    """

    def __init__(self, model: str):
        from groq import AsyncGroq, Groq

        self.model = model
        self.client = Groq()
        self.aclient = AsyncGroq()

    def load_model(self):
        return self.client

    def _request(self, prompt, schema):
        kwargs = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_format": "hidden",  # qwen3 thinks before answering; keep only the answer
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    @staticmethod
    def _parse(text, schema):
        return schema.model_validate_json(text) if schema is not None else text

    def generate(self, prompt, schema=None):
        reply = self.client.chat.completions.create(**self._request(prompt, schema))
        return self._parse(reply.choices[0].message.content, schema)

    async def a_generate(self, prompt, schema=None):
        reply = await self.aclient.chat.completions.create(**self._request(prompt, schema))
        return self._parse(reply.choices[0].message.content, schema)

    def get_model_name(self):
        return self.model


class GeminiJudge(DeepEvalBaseLLM):
    """DeepEval judge on Gemini (second judge for inter-judge agreement)."""

    def __init__(self, model: str):
        from google import genai

        self.model = model
        # bounded timeout (ms): a hung free-tier request must fail and be retried, not block the run
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 60_000}
        )

    def load_model(self):
        return self.client

    def generate(self, prompt, schema=None):
        config = {"temperature": 0}
        if schema is not None:
            config["response_mime_type"] = "application/json"
        reply = self.client.models.generate_content(
            model=self.model, contents=prompt, config=config
        )
        return schema.model_validate_json(reply.text) if schema is not None else reply.text

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return self.model


def deepeval_judge(name: str) -> DeepEvalBaseLLM:
    provider, model = JUDGES[name]
    return GroqJudge(model) if provider == "groq" else GeminiJudge(model)


def ragas_judge(name: str):
    provider, model = JUDGES[name]
    if provider != "groq":
        raise ValueError("RAGAS metrics run with the Groq judge only (Gemini quota is too small)")
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    client = AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=os.environ["GROQ_API_KEY"])
    # groq-specific option goes through extra_body, the OpenAI client rejects unknown kwargs
    return llm_factory(
        model,
        provider="openai",
        client=client,
        temperature=0,
        extra_body={"reasoning_format": "hidden"},
    )
