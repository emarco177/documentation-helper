# Example trace: "what are deep agents?"

A saved copy of the LangSmith trace used in the course lessons "Run, Debug, Trace RAG Agent" (Udemy) and "Trace the RAG Agent in LangSmith" / "Hands-On: Trace One Question" (Coursera).

- Live trace (LangSmith): https://smith.langchain.com/public/187f334f-3f63-4a7f-a840-d5b7824b2355/r
- LangSmith deletes traces after its retention period, so this folder keeps a permanent copy.

Recorded on 2026-12-07 by running `uv run python -m backend.core` on branch `2-retrieval-qa-finish`.

## What you see in the trace

![Trace overview](trace-overview.jpg)

The run has four messages, in order:

1. **Human**: "what are deep agents?"
2. **AI**: a tool call to `retrieve_context` with the search query the model chose.
3. **Tool**: the `retrieve_context` result. Its `content` is the serialized text sent to the model; its `artifact` is the list of retrieved `Document` objects.
4. **AI**: the final answer, citing the retrieved sources.

## Files

- `trace-overview.jpg`: screenshot of the trace in LangSmith.
- `run.json`: the root run exported from the public LangSmith API (inputs, outputs and all four messages).
