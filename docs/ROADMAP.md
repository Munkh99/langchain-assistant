# Roadmap: a claude.ai-style assistant on our LangChain agent

Date: 2026-10-18 · Status: agreed direction. Item 1 is done; the rest is planned.

## Goal

A claude.ai / Open WebUI–style assistant: Unitel staff first, external customers later. It runs on **our own stack**:
- **Backend:** a LangChain deep agent. In production that's `data-agent`; `langchain_assistant` is the test bed, run with `langgraph dev`.
- **Frontend:** assistant-ui. In production that's `data-agent-assistant-ui`.

We considered putting Open WebUI or LibreChat in front instead, and rejected it. Both only reach a LangGraph agent through an OpenAI-style chat endpoint, so we'd lose:
- HITL approvals
- subagent views
- custom state such as `pinned_skills`
- our threads

They are **design references**, not code we ship.

## Ground rules

- **Use what the libraries already provide.** Check the LangChain docs and the assistant-ui docs first. Write custom code only for gaps, and name them.
- **References:**
  - **LibreChat (MIT):** the main reference for UX and data models. Its code interpreter is Apache-2.0.
  - **Open WebUI:** for reading only. Its license restricts rebranding and requires a CLA, so we don't copy its code. A read-only clone is at `~/PythonProjects/open-webui` (v0.12.3).
- **No async subagents.** They can't pass the user's token that our MCP servers need for impersonation; use synchronous `task` subagents. Item 12 could lift this.
- **No LangSmith.** Feedback, traces and evals live in our own storage, or are left out.
- **Per-feature flow:**
  1. Brainstorm, then spec, then plan.
  2. Build the backend part in `langchain_assistant` against `langgraph dev`.
  3. Build the UI directly in `data-agent-assistant-ui`.
  4. Write a backend handoff for `data-agent`, like `HANDOFF-model-picker.md`.

## Overview

| # | Item | Phase | Size* | Status |
|---|---|---|---|---|
| 1 | Model and thinking-level picker | 1 | — | ✅ UI branch `feat/model-picker`; backend: `HANDOFF-model-picker.md` |
| 2 | Auto titles and follow-up suggestions | 1 | 2–3 d | next |
| 3 | File uploads | 1 | ~1 w | |
| 4 | Artifacts panel | 1 | 1–2 w | |
| 5 | Subagent and todo progress | 1 | 3–5 d | |
| 6 | Custom instructions and memory panel | 2 | ~1 w | |
| 7 | Sharing (snapshot links) | 2 | 3–4 d | |
| 8 | History and polish: search, archive, pin, mobile, dark mode | 2 | ~1 w | |
| 9 | Feedback (thumbs), stored by us | 2 | 2 d | parked |
| 10 | Projects and knowledge | 3 | 2–3 w | |
| 11 | Admin, roles, model access | 3 | ~2 w | |
| 12 | MCP connectors and user identity | 3 | 1–2 w | depends on the MCP gateway |
| 13 | Usage and quotas | 3 | ~1 w | |
| 14 | Code sandbox | 3 | 1–2 w | |

\*One developer working with Claude Code. Rough, and before brainstorming.

**Already have** (keep them working):
- HITL approve/edit/reject. LibreChat only shipped this in v0.8.8.
- Store-backed skills with pinning. LibreChat's Agent Skills shipped in v0.8.6.
- Long-term memory files (`/memories/`).
- Context compaction (deep agents' `SummarizationMiddleware`).
- Resumable streams on our agent server (Redis streams).

---

## Phase 1: staff can use it daily

### 2. Auto titles and follow-up suggestions
- **Users get:** a short LLM-written title after the first reply instead of the first 60 characters, and optional follow-up chips under each answer.
- **UI:** assistant-ui's `TitleGenerationAdapter.generateTitle(messages)` / `generateTitle` on the thread list runtime. Our `langgraph-thread-list-adapter` already stores the title in thread metadata. The follow-up suggestion element already exists in the UI repo and only needs data.
- **Backend:** a `POST /title` route on `http.app` (the same mechanism as `/models`) that calls the cheap model (`gemini-3.5-flash-lite`). Follow-ups come from a structured-output call on the same model.
- **Reference:**
  - **Open WebUI:** a "task model", separate from the chat model, runs title, tag and follow-up jobs after the stream ends (`backend/open_webui/utils/middleware.py` ~3503, `routers/tasks.py`).
  - **LibreChat:** `titleConvo`, `titleModel`, `titleTiming: immediate|final`.
- **Decide:** a title only, or also tags? And does it run alongside the first reply or after it?

### 3. File uploads
- **Users get:** attach PDFs, images and text files to a message.
- **UI:** assistant-ui `AttachmentAdapter`, either `CompositeAttachmentAdapter` or our own. The attachment button and previews already exist and are switched off. `@assistant-ui/react-langchain` sends file parts as content blocks.
- **Backend:** Gemini reads PDFs and images natively (Deep Agents docs: *Multimodal inputs*, `read_file` returns images). Large files go into the agent's filesystem at `/uploads/`, where it can `ls`/`read_file`/`grep` them, rather than into the prompt. Deep agents' `UnsupportedContentMiddleware` already handles content the model can't accept.
- **Reference:**
  - **LibreChat:** three modes: *File Search* (RAG tool), *File Context* (text extracted into the instructions) and *Upload as Text*. It extracts with OCR, then speech-to-text, then plain parsing.
  - **Open WebUI:** a per-file toggle between *Focused retrieval* and *Using entire document*, plus admin limits on size, count and types (`routers/files.py`, `retrieval/loaders/main.py`).
- **Decide:** the size limit, and native multimodal versus the filesystem for each file type. RAG waits for item 10.

### 4. Artifacts panel
- **Users get:** HTML, SVG, Mermaid and code previews in a side panel, with versions, fullscreen and download.
- **UI:** assistant-ui `canvas-split` (already in the UI repo's elements) and `artifact-card`, plus the `with-artifacts` example's sandboxed iframe.
- **Backend:**
  - **v1:** nothing. The UI detects HTML/SVG/Mermaid code blocks in replies.
  - **v2:** the agent writes artifacts as files (`/artifacts/…`), and the UI reads them through `useLangChainState("files")`.
- **Reference:**
  - **Open WebUI** v1 is entirely client-side: parse code blocks, render in a sandboxed iframe, step through versions (`src/lib/components/chat/Artifacts.svelte`).
  - **LibreChat** runs React/HTML/SVG/Mermaid/Markdown in Sandpack. v0.8.6 added DOCX/XLSX/PPTX/CSV previews, and v0.8.8 added pop-out and export.
- **Decide:** whether to support React artifacts (Sandpack, heavier) or only HTML/SVG/Mermaid at first.

### 5. Subagent and todo progress
- **Users get:** a live view of the agent's plan (todos), delegated subagent tasks and the files it touches.
- **UI:** assistant-ui elements `subagent-list`, `task-card`, `todo-list`, `file-tree`, fed by `useLangChainSubagents` and `useLangChainState("todos")` / `("files")`. Reference: Deep Agents frontend guides *subagent-streaming* and *todo-list*.
- **Backend:** nothing new. The deep agent already streams todos and `task` subagents.

## Phase 2: feels like claude.ai

### 6. Custom instructions and memory panel
- **Users get:** an "About me / how to answer" setting, and a panel to view, edit and delete what the assistant remembers, plus a per-chat "use memory" toggle.
- **Backend:**
  - Custom instructions live in the store under the user's namespace and are injected with LangChain's `@dynamic_prompt` middleware.
  - Memory already lives in `/memories/` (store-backed). Deep agents' `memory=[...]` loads memory files into the prompt.
- **UI:** a settings page that reads and writes the store; assistant-ui `settings-panel` element.
- **Reference:**
  - **LibreChat:** key/value memory with token and character caps, an optional background memory agent, `set_memory`/`delete_memory` tools, a per-chat `personalize` toggle and a panel.
  - **Open WebUI:** a `memory` table plus per-user vectors, `add_memory`/`update_memory` tools, and a background review every N turns (`utils/memory.py`, `Settings/Personalization.svelte`).
- **Decide:** bounded, user-visible memory like LibreChat, or semantic recall like Open WebUI. We recommend LibreChat's model.

### 7. Sharing
- **Users get:** a read-only link to a conversation. Signed-in viewers can continue it.
- **Backend:** copy the thread's messages into a share record (a store namespace), and serve it read-only through `http.app`. "Update link" makes a new snapshot.
- **UI:** assistant-ui `shared-conversation` element.
- **Reference:** both use **snapshots**, not live links. LibreChat shares one branch, with "Update link", a QR code, and login required unless `ALLOW_SHARED_LINKS_PUBLIC`. Open WebUI uses a `shared_chat` table and access grants.
- **Depends on:** login enabled, to decide who can open a link.

### 8. History and polish
- **Users get:** search across all chats (not just loaded titles), an archive view, pinned chats, a mobile sidebar and dark mode.
- **Backend:** server-side search on thread metadata and message text.
- **Reference:**
  - **Open WebUI:** `chat` columns `archived`, `pinned`, `folder_id` and tags, with search filters `tag:`, `folder:`, `pinned:`, `archived:`.
  - **LibreChat:** keyword search via Meilisearch, and bookmarks as tags.

### 9. Feedback (parked)
- **Users get:** a thumbs up or down, with an optional comment, on each reply.
- **UI:** assistant-ui `FeedbackAdapter`; the buttons already exist.
- **Backend:** store the rating with a snapshot of the message. Open WebUI's `feedback` table keeps a chat snapshot and later feeds an Elo leaderboard.
- **Why parked:** without LangSmith, nobody reads the data yet.

## Phase 3: company-wide

### 10. Projects and knowledge
- **Users get:** a project with its own instructions and files, whose chats all use them.
- **Backend:**
  - A project is a store namespace holding its instructions and files, mounted in the agent's filesystem (`CompositeBackend` route `/projects/<id>/`).
  - The agent searches it with the `ls`/`read_file`/`grep` tools it already has; this is Open WebUI's "native" knowledge mode.
  - Semantic search is added later with the store's pgvector index (`store.index` in `langgraph.json`; Deep Agents docs: *RAG*, *Retrieval*).
- **Reference:**
  - **LibreChat Projects** (v0.8.7): name, instructions (16k characters), up to 50 files searched by File Search, and the chats. **No model settings, and private.**
  - **Open WebUI:** folders carry `system_prompt` and files. "Knowledge" collections have access grants, and in native mode the model gets `ls/cat/grep` and `query_knowledge_files` tools.
- **Decide:** whether projects can be shared, which is item 11, or stay private like LibreChat's.

### 11. Admin, roles, model access
- **Users get:** admins manage users, groups and what each group may use, including which models.
- **Backend:**
  - Groups and permissions are enforced in the LangGraph auth handlers (`auth.py`).
  - `/models` becomes per-user (`enable_custom_route_auth`), and `ModelSelectionMiddleware` checks the pick against the user's allowed models.
- **Reference:**
  - **Open WebUI:** roles admin/user/pending; groups whose permission keys (`chat.controls`, `chat.params`, `chat.file_upload`, `chat.share`, `features.*`) are combined across a user's groups; per-resource `access_grant` (read/write) (`config.py` ~1972, `utils/access_control/`). Its thinking-level "Model Controls" are admin-defined per model, with options mapped to params.
  - **LibreChat:** role feature permissions (USE/CREATE/SHARE/SHARE_PUBLIC), per-resource ACL (Viewer/Editor/Owner), system grants, Entra ID group sync, and a separate admin-panel app (still in preview).

### 12. MCP connectors and user identity
- **Users get:** tools that act as *them*. Later, they can also add their own connectors.
- **Backend:** pass the user's token to MCP calls for each run, without persisting it in checkpoints. Once that works inside the agent runtime, **async subagents become possible again**.
- **Reference (closest to our impersonation problem):**
  - **LibreChat:**
    - `Authorization: Bearer {{LIBRECHAT_OPENID_ACCESS_TOKEN}}` header passthrough, with one connection per user.
    - **On-Behalf-Of token exchange** (v0.8.7: `obo: { scopes: ... }`).
    - Servers that users add themselves may **not** use OIDC or profile placeholders; only their own `customUserVars`. That's a good safety rule to copy.
  - **Open WebUI:** tool-server auth types `session` (forwards the user's token), `system_oauth` (the user's SSO token) and per-user OAuth 2.1 (`utils/tools.py` `build_tool_server_headers`).
- **Depends on:** production's MCP gateway; coordinate with the `data-agent` team.

### 13. Usage and quotas
- **Users get:** a usage view. Admins get limits per user or group.
- **Backend:**
  - Aggregate LangChain `usage_metadata` per message by user and model in the store.
  - Enforce limits in middleware. The prebuilt `ModelCallLimitMiddleware` / `ToolCallLimitMiddleware` cover per-run and per-thread caps; budgets need a small custom check.
- **Reference:**
  - **LibreChat:** a `balance` block with credits (1000 = $0.001), a `Transactions` record per charge (tokens × rate, cache rates), auto-refill and a context gauge.
  - **Open WebUI:** analytics only (per-message `usage`, admin dashboards), with no quotas.

### 14. Code sandbox
- **Users get:** the agent runs Python on their data (charts, CSV/Excel) and shows the output.
- **Backend:** a deep agents sandbox backend gives the agent an `execute` tool (Deep Agents docs: *Sandboxes* lists Daytona, E2B, Modal, Runloop, Vercel and AgentCore). Data stays internal, so a **self-hosted** sandbox matters.
- **Reference:**
  - **LibreChat's code interpreter** is open source (Apache-2.0, NsJail/libkrun microVMs, S3 file server, self-hostable).
  - **Open WebUI:** Pyodide in the browser, or Jupyter on the server (`utils/code_interpreter.py`).

## Later or unscheduled
- **Message queue and steering mid-run:** LibreChat shipped this in v0.8.8. `@assistant-ui/react-langgraph` supports it, but our `react-langchain` runtime doesn't yet.
- **Web search and fetch, image generation, voice:** in production these come through the MCP gateway or model features.
- **Prompt library** (`/command` templates with versions): both references have one. It overlaps with our skills.

## Next step

Brainstorm item 2 (auto titles): about 2–3 days, using assistant-ui's title adapter, a `/title` route and the Flash-Lite model.
