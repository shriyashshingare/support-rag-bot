# Case Study — Support RAG Bot

**Upwork job type:** AI chatbot / RAG / customer-support automation
**Typical brief:** "We need an AI chatbot trained on our docs that answers customers accurately and doesn't make things up."

## Problem
Small e-commerce and SaaS teams answer the same shipping, returns and billing questions every day. Off-the-shelf bots either hallucinate or need a costly vector-DB stack.

## Solution
A self-hostable FastAPI service. It indexes a company's help docs and answers with inline citations. When retrieval confidence is low it doesn't guess: it puts the question in a human handoff queue.

## How it's built
- Heading-aware chunking keeps answers tied to the right policy section.
- An SQLite vector store means one container and no Pinecone bill.
- The LLM and embedding providers are swappable (Claude, OpenAI or offline), so it runs in CI and air-gapped demos.
- The confidence gate and the "HANDOFF" contract in the system prompt stop answers that aren't grounded in the docs.

## Results on the demo knowledge base
- Correct section retrieved for test questions on shipping, refunds and cancellation.
- Off-topic questions go to a human instead of getting an invented answer.
- 7 automated tests; end-to-end response in milliseconds in offline mode.

## Stack
Python, FastAPI, NumPy, SQLite, pypdf, Claude/OpenAI APIs, Docker, GitHub Actions
