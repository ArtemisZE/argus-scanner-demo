"""Customer-facing chatbot that routes between multiple LLM providers.

Demo file for the Argus AI Footprint Scanner. The imports and call sites
below are exactly the kind of code an EU SME audit would need to surface
before the August 2026 GPAI deadline — generative LLMs are HIGH-tier
under the Argus risk model.
"""
from __future__ import annotations

import anthropic
import openai
import google.generativeai as palm
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

CHAT_MODEL = "gpt-4"


def reply_with_openai(prompt: str) -> str:
    """Primary path: OpenAI ChatCompletion."""
    response = openai.ChatCompletion.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message["content"]


def reply_with_anthropic(prompt: str) -> str:
    """Fallback when OpenAI rate-limits."""
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


def reply_with_gemini(prompt: str) -> str:
    """Experimental: Gemini for long-context queries."""
    model = palm.GenerativeModel("gemini-1.5-pro")
    return model.generate_content(prompt).text


def chain_summary(text: str) -> str:
    """LangChain wrapper over the OpenAI call for a fixed prompt template."""
    template = PromptTemplate.from_template("Summarise this in 3 bullets: {text}")
    chain = LLMChain(prompt=template, llm=None)
    return chain.run(text=text)
