# SETree — The requirements, directions and designs

SETree is an agentic RAG algorithm for LLMs that constructs context from a knowledge base about something, based on the agent's needs.

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/adr/0001–00xx (AI-maintained decisions), architecture.md (modules).

---

## Core Philosophy

- The result will give the consumer LLM an **overview** of the subject while also being able to present the **details** when needed. The result will give the **minimum useful info** to the consumer LLM.
- The result should also serve as a **roadmap**, so the agents will know **when to explore more**.
- All the formula used should be **elegant** and **not expensive to compute**.

---

## Tree Shape

- The leaves will be **semantically grouped together** and form a **hierarchical structure**. Each node will hold a summary for all its children.
- Natural hierarchical structure that **aligns with human intuition** is encouraged.
- The singleton community will be **carried forward** to the next level without forming a chain.
- An internal node should have **either** all internal nodes or all leaves as children.
- Each summary should know its **fidelity** from the theoretical truth, so **accumulative drifts can be prevented**, and each reader **will know the limitation of a node**.

---

## Retrieval

- Retrieval should be fast enough (under 1000 ms), and without calling extra LLM.
- The retrieval will be a **Tree Cover**, where each leaf is covered at least once by its selected ancestors, and the node whose descendants already cover everything it covers will not be selected (they are carried).
- The Tree Cover will grow from the root greedily, so the **most important areas** can be explored with limited budget.
- Each node should have relevant information so the consumer LLM can know **which area is weak**, which area needs exploration, and also how to send the next follow-up retrieval request.

---

## Build & Insertion & Maintenance

- The insertion call itself should finish fast so the consumer will not wait.
- Insertion and should always trigger the maintenance.
- The maintenance should not cause the insertion and any other user interaction to be stalled long.
- The maintenance will maintain the tree **incrementally** for the changed parts only each time. Maintenance will try to make the tree have a quality **close to being fully rebuilt**.

---

## Summarizer

- Ensure that the summaries are not **factually wrong** or **ambiguous**, but it can be **syntehtic** or **generalized**.
- Always ensure that the summary are **not stale**. When the quality won't noticeably drop, reuse old summaries to save LLM cost if possible.
- The summary of higher level nodes should serve as **roadmaps** that directs the consumer LLM downward.
- The summary will be made with respect to the **fidelity** of the children.

### Faithfulness

- reflect how much of P's summary is **not wrong** (can be synthetic or generalized but not wrong or ambiguous) when projected to the summaries of all P's leaves. Scaled from -100% to 100%, natural to read and understand for the LLM that consume the `retrieval`.
- Most normal nodes should have relatively high confidence, and the difference from 100% should be only due to LLM's non-deterministical errors during summarization or children set change after summarization.

## Server

- The server will be a unified typescript application that hosts both MCP stdio server and inspection CLI & web client.
- The server will do the orchestration of tasks and command the C++ engine, so the user will feel smooth interacting with the server.
