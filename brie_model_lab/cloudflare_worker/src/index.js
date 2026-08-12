import { MODEL_DATA } from "./model_data.js";
import { RESPONSE_MEMORY } from "./response_memory.js";

const DEFAULT_ALLOWED_ORIGINS = [
  "http://localhost",
  "http://127.0.0.1",
  "https://brieai-frontend.pages.dev",
];
const MAX_CHAT_BYTES = 12_000;
const MAX_PROMPT_CHARS = 8_000;
const MAX_KNOWLEDGE_CHARS = 4_000;
const SESSION_TTL_SECONDS = 60 * 60 * 24 * 14;
const RATE_LIMIT_WINDOW_SECONDS = 60;
const RATE_LIMIT_MAX_REQUESTS = 30;
const TEXT_ENCODER = new TextEncoder();

const tensors = decodeModelTensors(MODEL_DATA.tensors);
const chars = MODEL_DATA.tokenizer.chars;
const stoi = new Map(chars.map((char, index) => [char, index]));
const newlineId = stoi.get("\n") ?? 0;
const spaceId = stoi.get(" ") ?? newlineId;
const STOP_WORDS = new Set([
  "a",
  "an",
  "and",
  "are",
  "can",
  "do",
  "for",
  "how",
  "i",
  "is",
  "it",
  "me",
  "my",
  "of",
  "the",
  "to",
  "what",
  "with",
  "you",
]);

export default {
  async fetch(request, env, ctx) {
    try {
      return await handleRequest(request, env ?? {}, ctx);
    } catch (error) {
      logError("unhandled", error);
      return errorResponse("internal_error", "BRIE failed to process this request.", 500, request);
    }
  },
};

async function handleRequest(request, env, ctx) {
  const url = new URL(request.url);

  if (request.method === "OPTIONS") {
    return new Response(null, { headers: corsHeadersForRequest(request, env) });
  }

  if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
    return jsonResponse({
      ok: true,
      model: MODEL_DATA.name,
      type: "from-scratch-tiny-character-model",
      storage: {
        d1: Boolean(env.BRIE_DB),
        r2: Boolean(env.BRIE_PROJECTS),
        cache: Boolean(env.BRIE_CACHE || env.BRIE_MEMORY),
      },
      search: {
        google: Boolean(env.GOOGLE_SEARCH_API_KEY && env.GOOGLE_SEARCH_CX),
        wikipedia: true,
        duckDuckGo: true,
      },
      modelServer: Boolean(env.MODEL_SERVER_URL && env.MODEL_SERVER_SECRET),
      authReady: Boolean(env.SESSION_SIGNING_SECRET),
      production: isProduction(env),
      note:
        "Cloudflare is the secure gateway. BRIE generation uses the BRIE-owned model server when configured, otherwise the local tiny from-scratch fallback.",
    }, 200, request, env);
  }

  if (request.method === "POST" && url.pathname === "/v1/sessions/anonymous") {
    return handleAnonymousSession(request, env, ctx);
  }

  if (request.method === "POST" && (url.pathname === "/chat" || url.pathname === "/v1/chat")) {
    return handleChat(request, env, ctx);
  }

  if (request.method === "POST" && url.pathname === "/v1/chat/stream") {
    return handleChatStream(request, env, ctx);
  }

  if (request.method === "POST" && url.pathname === "/v1/projects/index") {
    return handleProjectIndex(request, env, ctx);
  }

  if (request.method === "POST" && url.pathname === "/v1/projects/search") {
    return handleProjectSearch(request, env, ctx);
  }

  if (url.pathname === "/teach") {
    return errorResponse(
      "teaching_endpoint_removed",
      "Public teaching is disabled. Use protected admin knowledge endpoints.",
      410,
      request,
      env,
    );
  }

  const adminKnowledgeMatch = url.pathname.match(/^\/v1\/admin\/knowledge(?:\/([^/]+))?$/);
  if (adminKnowledgeMatch) {
    return handleAdminKnowledge(request, env, ctx, adminKnowledgeMatch[1] ?? null);
  }

  return errorResponse("not_found", "Endpoint not found.", 404, request, env);
}

async function handleChat(request, env, ctx) {
  const contentLength = Number(request.headers.get("content-length") ?? "0");
  if (contentLength > MAX_CHAT_BYTES) {
    return errorResponse("payload_too_large", "Message payload is too large for BRIE.", 413, request, env);
  }

  const auth = await requireUser(request, env);
  if (auth.response) {
    return auth.response;
  }

  const rate = await checkRateLimit(auth.user.userId, request, env, ctx);
  if (rate.response) {
    return rate.response;
  }

  const body = await readJson(request);
  if (body.error) {
    return errorResponse("invalid_json", body.error, 400, request, env);
  }

  const message = typeof body.message === "string" ? body.message.trim() : "";
  if (!message) {
    return errorResponse("invalid_request", "Send JSON with a non-empty message field.", 400, request, env);
  }
  if (message.length > MAX_PROMPT_CHARS) {
    return errorResponse("prompt_too_large", "Message is too large for this BRIE endpoint.", 413, request, env);
  }

  if (/^\s*(learn|teach)\s*:?\s*/i.test(message)) {
    await auditLog(env, ctx, auth.user.userId, "blocked_inline_teach", { path: new URL(request.url).pathname });
    return errorResponse(
      "teaching_requires_admin",
      "Teaching BRIE now requires a protected admin knowledge endpoint. User feedback is allowed, but it is not trusted knowledge automatically.",
      403,
      request,
      env,
    );
  }

  const maxTokens = clampNumber(body.maxTokens, 20, 220, 120);
  const temperature = clampNumber(body.temperature, 0.05, 1.2, 0.2);
  const mode = typeof body.mode === "string" ? body.mode : "general";
  const conversationId =
    typeof body.conversationId === "string" && body.conversationId.length < 80
      ? body.conversationId
      : crypto.randomUUID();
  const projectContext = sanitizeProjectContext(body.projectContext);
  const modelResult = await generateBrieDraft(message, {
    env,
    mode,
    projectContext,
    maxTokens,
    temperature,
  });
  const modelReply = modelResult.reply;
  const forceSearch = shouldSearchFirst(message);
  const learnedReply = forceSearch ? null : await findLearnedReply(message, env, auth.user.userId);
  const simpleReply = forceSearch ? null : answerSimpleQuestion(message);
  const memoryReply = forceSearch ? null : findEnglishReply(message, mode);
  const webAnswer =
    forceSearch || (!learnedReply && !simpleReply && !memoryReply)
      ? await searchAndAnswer(message, env, auth.user.userId, ctx)
      : null;
  const route = chooseResponseRoute({ message, mode, projectContext, forceSearch });
  const reply = composeFinalReply({
    message,
    mode,
    route,
    modelReply,
    projectContext,
    webAnswer,
    learnedReply,
    simpleReply,
    memoryReply,
  });

  await saveConversationTurn(env, ctx, {
    userId: auth.user.userId,
    conversationId,
    mode,
    userMessage: message,
    assistantMessage: reply,
    sources: webAnswer?.sources ?? learnedReply?.sources ?? [],
  });

  return jsonResponse({
    reply,
    sources: webAnswer?.sources ?? learnedReply?.sources ?? [],
    learned: Boolean(learnedReply),
    model: MODEL_DATA.name,
    fromScratch: true,
    modelUsed: true,
    route,
    conversationId,
    language: "English",
    maxTokens,
    temperature,
    ...(shouldExposeDebug(env) ? { debug: { modelReply, modelSource: modelResult.source } } : {}),
  }, 200, request, env);
}

async function handleChatStream(request, env, ctx) {
  const result = await handleChat(request, env, ctx);
  if (!result.ok) {
    return result;
  }
  const data = await result.clone().json();
  const encoder = new TextEncoder();
  const chunks = splitForStream(data.reply ?? "");
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(`event: meta\ndata: ${JSON.stringify({ conversationId: data.conversationId })}\n\n`));
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(`event: token\ndata: ${JSON.stringify({ token: chunk })}\n\n`));
      }
      controller.enqueue(encoder.encode("event: done\ndata: {}\n\n"));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: {
      ...corsHeadersForRequest(request, env),
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function saveLearnedAnswer(question, answer, env, userId, metadata = {}) {
  if (!env.BRIE_DB && !env.BRIE_MEMORY) {
    return { key: null };
  }

  const normalizedQuestion = normalize(question);
  const key = `learned:${stableHash(normalizedQuestion)}`;
  const value = {
    id: crypto.randomUUID(),
    userId,
    question,
    normalizedQuestion,
    answer,
    source: metadata.source ?? "admin",
    category: metadata.category ?? "general",
    status: metadata.status ?? "approved",
    learnedAt: new Date().toISOString(),
  };

  if (env.BRIE_DB) {
    await env.BRIE_DB.prepare(
      `INSERT INTO learned_examples
        (id, user_id, question, normalized_question, answer, source, category, status, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
      .bind(
        value.id,
        userId,
        value.question,
        value.normalizedQuestion,
        value.answer,
        value.source,
        value.category,
        value.status,
        value.learnedAt,
        value.learnedAt,
      )
      .run();
    return { key: value.id };
  }

  await env.BRIE_MEMORY.put(`${userId}:${key}`, JSON.stringify(value));
  return { key: `${userId}:${key}` };
}

async function findLearnedReply(message, env, userId) {
  if (!env.BRIE_DB && !env.BRIE_MEMORY) {
    return null;
  }

  const query = normalize(message);
  if (env.BRIE_DB) {
    const exact = await env.BRIE_DB.prepare(
      `SELECT answer, source, category FROM learned_examples
       WHERE (user_id = ? OR user_id = 'admin') AND normalized_question = ? AND status = 'approved'
       LIMIT 1`,
    )
      .bind(userId, query)
      .first();
    if (exact?.answer) {
      return {
        reply: exact.answer,
        sources: [{ title: "BRIE approved knowledge", url: "", provider: "BRIE Knowledge" }],
      };
    }
    return null;
  }

  const exactKey = `${userId}:learned:${stableHash(query)}`;
  const adminExactKey = `admin:learned:${stableHash(query)}`;
  const exact = await env.BRIE_MEMORY.get(exactKey, "json");
  const adminExact = exact?.answer ? null : await env.BRIE_MEMORY.get(adminExactKey, "json");
  if (exact?.answer || adminExact?.answer) {
    const item = exact?.answer ? exact : adminExact;
    return {
      reply: item.answer,
      sources: [{ title: "BRIE user knowledge", url: "", provider: "BRIE Memory" }],
    };
  }

  const listing = await env.BRIE_MEMORY.list({ prefix: `${userId}:learned:`, limit: 100 });
  let best = null;
  let bestScore = 0;

  for (const keyInfo of listing.keys) {
    const item = await env.BRIE_MEMORY.get(keyInfo.name, "json");
    if (!item?.answer || !item?.normalizedQuestion) {
      continue;
    }

    const score = similarityScore(query, item.normalizedQuestion);
    if (score > bestScore) {
      best = item;
      bestScore = score;
    }
  }

  if (best && bestScore >= 0.42) {
    return {
      reply: best.answer,
      sources: [{ title: "BRIE learned memory", url: "", provider: "BRIE Memory" }],
    };
  }

  return null;
}

async function handleAnonymousSession(request, env, ctx) {
  if (!env.SESSION_SIGNING_SECRET) {
    return errorResponse(
      "session_signing_not_configured",
      "SESSION_SIGNING_SECRET must be configured before issuing BRIE sessions.",
      503,
      request,
      env,
    );
  }

  const body = await readJson(request, true);
  if (body.error) {
    return errorResponse("invalid_json", body.error, 400, request, env);
  }

  const now = Math.floor(Date.now() / 1000);
  const userId =
    typeof body.deviceId === "string" && body.deviceId.length >= 12 && body.deviceId.length <= 96
      ? `anon_${stableHash(body.deviceId)}`
      : `anon_${crypto.randomUUID()}`;
  const sessionId = crypto.randomUUID();
  const token = await signToken(
    {
      sub: userId,
      sid: sessionId,
      role: "user",
      iat: now,
      exp: now + SESSION_TTL_SECONDS,
    },
    env,
  );

  if (env.BRIE_DB) {
    ctx?.waitUntil?.(
      createUserSession(env, {
        userId,
        sessionId,
        expiresAt: new Date((now + SESSION_TTL_SECONDS) * 1000).toISOString(),
      }),
    );
  }

  return jsonResponse(
    {
      accessToken: token,
      tokenType: "Bearer",
      expiresIn: SESSION_TTL_SECONDS,
      user: { id: userId, anonymous: true },
    },
    200,
    request,
    env,
  );
}

async function handleAdminKnowledge(request, env, ctx, knowledgeId) {
  const admin = await requireAdmin(request, env);
  if (admin.response) {
    return admin.response;
  }

  if (request.method === "GET") {
    const items = env.BRIE_DB
      ? await listKnowledge(env)
      : [];
    return jsonResponse({ items }, 200, request, env);
  }

  if (request.method === "POST" && !knowledgeId) {
    const body = await readJson(request);
    if (body.error) {
      return errorResponse("invalid_json", body.error, 400, request, env);
    }

    const question = typeof body.question === "string" ? body.question.trim() : "";
    const answer = typeof body.answer === "string" ? body.answer.trim() : "";
    if (!question || !answer || question.length > 600 || answer.length > MAX_KNOWLEDGE_CHARS) {
      return errorResponse("invalid_knowledge", "Knowledge requires question and answer within size limits.", 400, request, env);
    }

    const result = await saveLearnedAnswer(question, answer, env, admin.user.userId, {
      source: typeof body.source === "string" ? body.source.slice(0, 120) : "admin",
      category: typeof body.category === "string" ? body.category.slice(0, 80) : "general",
      status: body.status === "draft" ? "draft" : "approved",
    });
    await auditLog(env, ctx, admin.user.userId, "admin_knowledge_create", { key: result.key });
    return jsonResponse({ ok: true, id: result.key }, 201, request, env);
  }

  if ((request.method === "PUT" || request.method === "DELETE") && knowledgeId) {
    if (!env.BRIE_DB) {
      return errorResponse("database_required", "D1 is required for updating or deleting knowledge.", 503, request, env);
    }

    if (request.method === "DELETE") {
      await env.BRIE_DB.prepare(
        "UPDATE learned_examples SET status = 'disabled', updated_at = ? WHERE id = ?",
      )
        .bind(new Date().toISOString(), knowledgeId)
        .run();
      await auditLog(env, ctx, admin.user.userId, "admin_knowledge_disable", { id: knowledgeId });
      return jsonResponse({ ok: true }, 200, request, env);
    }

    const body = await readJson(request);
    if (body.error) {
      return errorResponse("invalid_json", body.error, 400, request, env);
    }
    const status = ["draft", "approved", "disabled"].includes(body.status) ? body.status : "draft";
    await env.BRIE_DB.prepare(
      `UPDATE learned_examples
       SET answer = COALESCE(?, answer), source = COALESCE(?, source), category = COALESCE(?, category),
           status = ?, updated_at = ?
       WHERE id = ?`,
    )
      .bind(
        typeof body.answer === "string" ? body.answer.slice(0, MAX_KNOWLEDGE_CHARS) : null,
        typeof body.source === "string" ? body.source.slice(0, 120) : null,
        typeof body.category === "string" ? body.category.slice(0, 80) : null,
        status,
        new Date().toISOString(),
        knowledgeId,
      )
      .run();
    await auditLog(env, ctx, admin.user.userId, "admin_knowledge_update", { id: knowledgeId });
    return jsonResponse({ ok: true }, 200, request, env);
  }

  return errorResponse("method_not_allowed", "Method is not allowed for this knowledge endpoint.", 405, request, env);
}

async function handleProjectIndex(request, env, ctx) {
  const auth = await requireUser(request, env);
  if (auth.response) {
    return auth.response;
  }
  const body = await readJson(request);
  if (body.error) {
    return errorResponse("invalid_json", body.error, 400, request, env);
  }

  const projectName = typeof body.projectName === "string" ? body.projectName.slice(0, 120) : "Untitled project";
  const files = Array.isArray(body.files) ? body.files.slice(0, 200) : [];
  if (files.length === 0) {
    return errorResponse("invalid_project", "Provide at least one source file to index.", 400, request, env);
  }

  const projectId = crypto.randomUUID();
  const chunks = [];
  for (const file of files) {
    const path = normalizeProjectPath(file.path);
    const content = typeof file.content === "string" ? file.content : "";
    if (!path || shouldExcludeProjectPath(path) || content.length > 200_000 || looksBinary(content)) {
      continue;
    }
    chunks.push(...chunkProjectFile(projectId, path, content));
  }

  if (env.BRIE_DB) {
    const now = new Date().toISOString();
    await env.BRIE_DB.prepare(
      "INSERT INTO projects (id, user_id, name, detected_framework, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
    )
      .bind(projectId, auth.user.userId, projectName, detectProjectFramework(files.map((f) => f.path ?? "")), now, now)
      .run();
    for (const chunk of chunks) {
      await env.BRIE_DB.prepare(
        `INSERT INTO project_chunks
          (id, project_id, user_id, file_path, language, start_line, end_line, content, tokens, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
        .bind(
          chunk.id,
          projectId,
          auth.user.userId,
          chunk.filePath,
          chunk.language,
          chunk.startLine,
          chunk.endLine,
          chunk.content,
          chunk.tokens,
          now,
        )
        .run();
    }
  }
  await auditLog(env, ctx, auth.user.userId, "project_index", { projectId, chunks: chunks.length });

  return jsonResponse(
    {
      projectId,
      projectName,
      indexedFiles: new Set(chunks.map((chunk) => chunk.filePath)).size,
      chunks: chunks.length,
      framework: detectProjectFramework(files.map((f) => f.path ?? "")),
    },
    200,
    request,
    env,
  );
}

async function handleProjectSearch(request, env) {
  const auth = await requireUser(request, env);
  if (auth.response) {
    return auth.response;
  }
  const body = await readJson(request);
  if (body.error) {
    return errorResponse("invalid_json", body.error, 400, request, env);
  }
  const query = typeof body.query === "string" ? body.query : "";
  const projectId = typeof body.projectId === "string" ? body.projectId : "";
  if (!query || !projectId) {
    return errorResponse("invalid_project_search", "Provide projectId and query.", 400, request, env);
  }
  const chunks = await searchProjectChunks(env, auth.user.userId, projectId, query);
  return jsonResponse({ chunks }, 200, request, env);
}

function answerSimpleQuestion(message) {
  const query = normalize(message);

  if (/\b(can|could)\s+(u|you)\s+(talk|chat|speak)\b/.test(query)) {
    return "Yes. I can talk with you in English. Ask me a simple question, tell me what you are building, or ask me to search for information.";
  }

  if (/\b(hello|hi|hey)\b/.test(query)) {
    return "Hi. I am BRIE. I can chat in English, answer simple questions, and look up basic information online.";
  }

  if (/\bwho\s+are\s+you\b/.test(query)) {
    return "I am BRIE, a small assistant we are building from scratch. I can use my tiny training data and public web lookup to answer more useful questions.";
  }

  if (/\bwhy\s+is\s+the\s+sky\s+blue\b/.test(query) || /\bsky\s+blue\b/.test(query)) {
    return "The sky looks blue because air molecules scatter sunlight. Blue light has shorter wavelengths, so it scatters more than red light. This scattering sends blue light in many directions, which makes the daytime sky look blue.";
  }

  if (/\bwhat\s+is\s+the\s+internet\b/.test(query)) {
    return "The internet is a global network of connected computers and servers. It lets people send data, open websites, use apps, stream media, and communicate across the world.";
  }

  const mathReply = answerMathExpression(message);
  if (mathReply) {
    return mathReply;
  }

  return null;
}

function answerMathExpression(message) {
  const cleaned = String(message)
    .toLowerCase()
    .replace(/\bwhat\s+is\b/g, "")
    .replace(/\bsolve\b/g, "")
    .replace(/\bplus\b/g, "+")
    .replace(/\bminus\b/g, "-")
    .replace(/\btimes\b/g, "*")
    .replace(/\bmultiplied\s+by\b/g, "*")
    .replace(/\bdivide(d)?\s+by\b/g, "/")
    .replace(/[=?]/g, "")
    .trim();

  if (!/^[\d\s+\-*/().]+$/.test(cleaned) || !/[+\-*/]/.test(cleaned)) {
    return null;
  }

  const result = evaluateMath(cleaned);
  if (result == null) {
    return null;
  }

  return `The answer is ${Number.isInteger(result) ? result : result.toFixed(4).replace(/0+$/, "").replace(/\.$/, "")}.`;
}

function evaluateMath(expression) {
  const tokens = expression.match(/\d+(?:\.\d+)?|[+\-*/()]/g);
  if (!tokens) {
    return null;
  }

  let position = 0;

  function parseExpression() {
    let value = parseTerm();
    while (position < tokens.length && (tokens[position] === "+" || tokens[position] === "-")) {
      const operator = tokens[position];
      position += 1;
      const right = parseTerm();
      value = operator === "+" ? value + right : value - right;
    }
    return value;
  }

  function parseTerm() {
    let value = parseFactor();
    while (position < tokens.length && (tokens[position] === "*" || tokens[position] === "/")) {
      const operator = tokens[position];
      position += 1;
      const right = parseFactor();
      value = operator === "*" ? value * right : value / right;
    }
    return value;
  }

  function parseFactor() {
    const token = tokens[position];
    position += 1;

    if (token === "(") {
      const value = parseExpression();
      if (tokens[position] === ")") {
        position += 1;
      }
      return value;
    }

    if (token === "-") {
      return -parseFactor();
    }

    return Number(token);
  }

  const result = parseExpression();
  if (position !== tokens.length || !Number.isFinite(result)) {
    return null;
  }

  return result;
}

function shouldSearchFirst(message) {
  return /^(search|look up|find|latest|current|today|news)\b/i.test(String(message).trim());
}

async function searchAndAnswer(message, env, userId, ctx) {
  const query = buildSearchQuery(message);
  if (!query || query.length < 2) {
    return null;
  }

  const google = await searchGoogle(query, env);
  if (google) {
    await logSearch(env, ctx, userId, query, "google", google.sources.length);
    return google;
  }

  const wiki = await searchWikipedia(query);
  if (wiki) {
    await logSearch(env, ctx, userId, query, "wikipedia", wiki.sources.length);
    return wiki;
  }

  const duck = await searchDuckDuckGo(query);
  if (duck) {
    await logSearch(env, ctx, userId, query, "duckduckgo", duck.sources.length);
    return duck;
  }

  await logSearch(env, ctx, userId, query, "none", 0);
  return null;
}

function buildSearchQuery(message) {
  let query = String(message)
    .trim()
    .replace(/^(search|look up|find|latest|current|today|news)\s+/i, "")
    .trim()
    .replace(/^(tell me about|what is|who is|explain)\s+/i, "")
    .replace(/[?!.]+$/g, "");

  return query.slice(0, 120);
}

async function searchGoogle(query, env) {
  if (!env.GOOGLE_SEARCH_API_KEY || !env.GOOGLE_SEARCH_CX) {
    return null;
  }

  const url = new URL("https://customsearch.googleapis.com/customsearch/v1");
  url.searchParams.set("key", env.GOOGLE_SEARCH_API_KEY);
  url.searchParams.set("cx", env.GOOGLE_SEARCH_CX);
  url.searchParams.set("q", query);
  url.searchParams.set("num", "5");

  const data = await fetchJson(url.toString(), { timeoutMs: 3500, retries: 1 });
  const items = Array.isArray(data?.items) ? data.items.slice(0, 3) : [];
  if (items.length === 0) {
    return null;
  }

  const answerText = items
    .map((item) => item.snippet)
    .filter(Boolean)
    .join(" ");

  if (!answerText) {
    return null;
  }

  return {
    reply: cleanExtract(`I searched Google and found this: ${answerText}`),
    sources: items.map((item) => ({
      title: item.title ?? "Google result",
      url: item.link ?? "",
      provider: "Google",
      snippet: item.snippet ?? "",
      searchedAt: new Date().toISOString(),
    })),
  };
}

async function searchWikipedia(query) {
  const searchUrl = new URL("https://en.wikipedia.org/w/api.php");
  searchUrl.searchParams.set("action", "query");
  searchUrl.searchParams.set("list", "search");
  searchUrl.searchParams.set("srsearch", query);
  searchUrl.searchParams.set("format", "json");
  searchUrl.searchParams.set("origin", "*");

  const searchResponse = await fetchJson(searchUrl.toString(), { timeoutMs: 3500, retries: 1 });
  const firstResult = searchResponse?.query?.search?.[0];
  if (!firstResult?.title) {
    return null;
  }

  const summaryUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(firstResult.title)}`;
  const summary = await fetchJson(summaryUrl, { timeoutMs: 3500, retries: 1 });
  if (!summary?.extract) {
    return null;
  }

  const title = summary.title ?? firstResult.title;
  const sourceUrl = summary.content_urls?.desktop?.page ?? `https://en.wikipedia.org/wiki/${encodeURIComponent(firstResult.title)}`;
  const extract = cleanExtract(summary.extract);

  return {
    reply: `${title}: ${extract}`,
    sources: [
      {
        title,
        url: sourceUrl,
        provider: "Wikipedia",
        snippet: extract.slice(0, 220),
        searchedAt: new Date().toISOString(),
      },
    ],
  };
}

async function searchDuckDuckGo(query) {
  const url = new URL("https://api.duckduckgo.com/");
  url.searchParams.set("q", query);
  url.searchParams.set("format", "json");
  url.searchParams.set("no_html", "1");
  url.searchParams.set("skip_disambig", "1");

  const data = await fetchJson(url.toString(), { timeoutMs: 3500, retries: 1 });
  const answer = data?.AbstractText || data?.Answer;
  if (!answer) {
    return null;
  }

  return {
    reply: cleanExtract(answer),
    sources: [
      {
        title: data?.Heading || query,
        url: data?.AbstractURL || "https://duckduckgo.com/",
        provider: "DuckDuckGo",
        snippet: String(answer).slice(0, 220),
        searchedAt: new Date().toISOString(),
      },
    ],
  };
}

async function fetchJson(url, options = {}) {
  const timeoutMs = options.timeoutMs ?? 4000;
  const retries = options.retries ?? 0;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort("timeout"), timeoutMs);
    try {
      const response = await fetch(url, {
        headers: {
          Accept: "application/json",
          "Api-User-Agent": "BRIEAI/0.2 (learning assistant; https://brieai-frontend.pages.dev)",
        },
        signal: controller.signal,
      });

      if (!response.ok) {
        return null;
      }

      return response.json();
    } catch (error) {
      if (attempt >= retries) {
        logError("fetch_json_failed", error);
        return null;
      }
      await sleep(150 * (attempt + 1));
    } finally {
      clearTimeout(timeout);
    }
  }
  return null;
}

function cleanExtract(value) {
  const text = String(value).replace(/\s+/g, " ").trim();
  if (text.length <= 700) {
    return text;
  }
  return `${text.slice(0, 700).replace(/\s+\S*$/, "")}.`;
}

function findEnglishReply(message, mode) {
  const query = normalize(message);
  if (!query) {
    return null;
  }

  let best = null;
  let bestScore = 0;
  for (const item of RESPONSE_MEMORY) {
    const candidate = normalize(item.prompt);
    const score = similarityScore(query, candidate);
    if (score > bestScore) {
      best = item;
      bestScore = score;
    }
  }

  if (best && bestScore >= 0.34) {
    return best.reply;
  }

  return modeReply(message, mode);
}

function modeReply(message, mode) {
  const normalizedMode = typeof mode === "string" ? mode.toLowerCase() : "";
  const normalizedMessage = normalize(message);

  if (normalizedMode === "code" || /\b(code|bug|flutter|dart|api|error|backend)\b/.test(normalizedMessage)) {
    return "I will help in English. First, describe what should happen, what actually happens, and any error message. Then we can isolate the smallest fix.";
  }

  if (normalizedMode === "study" || /\b(study|explain|teach|learn|homework|question)\b/.test(normalizedMessage)) {
    return "I will explain it in simple English. Start with the main idea, then use one example, then test yourself with a short question.";
  }

  if (normalizedMode === "business" || /\b(business|brand|customer|market|price|launch)\b/.test(normalizedMessage)) {
    return "I will keep it practical. Define the customer, name the problem, write the offer, and test it with real people before building too much.";
  }

  if (normalizedMode === "creative" || /\b(write|caption|story|script|idea|creative)\b/.test(normalizedMessage)) {
    return "I will make it clear and simple. Start with one strong idea, write a short first version, then improve the words until they feel direct.";
  }

  if (normalizedMode === "pdf" || /\b(pdf|document|summarize|summary|notes)\b/.test(normalizedMessage)) {
    return "Paste the document text. I will answer in English by finding the main idea, key points, and useful study notes.";
  }

  return null;
}

function buildEnglishFallback(message) {
  const safeMessage = String(message).slice(0, 160);
  return `I can answer in English, but I could not find a clear result for "${safeMessage}" yet. Try asking it as a simple factual question, for example "what is gravity" or "who is Nelson Mandela".`;
}

function similarityScore(query, candidate) {
  if (query === candidate) {
    return 1;
  }

  if (candidate.includes(query) || query.includes(candidate)) {
    return 0.92;
  }

  const queryTokens = contentTokens(query);
  const candidateTokens = contentTokens(candidate);
  if (queryTokens.size === 0 || candidateTokens.size === 0) {
    return 0;
  }

  let overlap = 0;
  for (const token of queryTokens) {
    if (candidateTokens.has(token)) {
      overlap += 1;
    }
  }

  return overlap / Math.max(queryTokens.size, candidateTokens.size);
}

function normalize(value) {
  return String(value)
    .toLowerCase()
    .replace(/[^a-z0-9 ]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function contentTokens(value) {
  const tokens = String(value).split(" ").filter(Boolean);
  const filtered = tokens.filter((token) => !STOP_WORDS.has(token));
  return new Set(filtered.length > 0 ? filtered : tokens);
}

function stableHash(value) {
  let hash = 5381;
  for (let i = 0; i < value.length; i += 1) {
    hash = ((hash << 5) + hash + value.charCodeAt(i)) >>> 0;
  }
  return hash.toString(36);
}

function corsHeadersForRequest(request, env = {}) {
  const requestOrigin = request?.headers?.get("Origin") ?? "";
  const allowed = String(env.ALLOWED_ORIGINS ?? "")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean);
  const origins = allowed.length > 0 ? allowed : DEFAULT_ALLOWED_ORIGINS;
  const origin = isOriginAllowed(requestOrigin, origins) ? requestOrigin : origins[0];
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, X-BRIE-Admin-Key",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function isOriginAllowed(origin, allowedOrigins) {
  if (!origin) {
    return false;
  }
  return allowedOrigins.some((allowed) => origin === allowed || origin.startsWith(`${allowed}:`));
}

function isProduction(env) {
  return String(env.ENVIRONMENT ?? "production").toLowerCase() === "production";
}

function shouldExposeDebug(env) {
  return String(env.BRIE_DEBUG_RESPONSES ?? "false").toLowerCase() === "true" && !isProduction(env);
}

async function readJson(request, allowEmpty = false) {
  try {
    const text = await request.text();
    if (!text.trim()) {
      return allowEmpty ? {} : { error: "Request body must be JSON." };
    }
    return JSON.parse(text);
  } catch {
    return { error: "Request body is not valid JSON." };
  }
}

async function requireUser(request, env) {
  const authorization = request.headers.get("Authorization") ?? "";
  const match = authorization.match(/^Bearer\s+(.+)$/i);
  if (!match) {
    return { response: errorResponse("unauthorized", "Missing bearer token.", 401, request, env) };
  }

  try {
    const payload = await verifyToken(match[1], env);
    if (!payload?.sub || payload.exp <= Math.floor(Date.now() / 1000)) {
      return { response: errorResponse("unauthorized", "Session expired or invalid.", 401, request, env) };
    }
    return {
      user: {
        userId: String(payload.sub),
        sessionId: String(payload.sid ?? ""),
        role: String(payload.role ?? "user"),
      },
    };
  } catch {
    return { response: errorResponse("unauthorized", "Session token is invalid.", 401, request, env) };
  }
}

async function requireAdmin(request, env) {
  const configuredKey = env.ADMIN_API_KEY;
  if (!configuredKey) {
    return { response: errorResponse("admin_not_configured", "Admin API key is not configured.", 503, request, env) };
  }
  const supplied = request.headers.get("X-BRIE-Admin-Key") ?? "";
  if (!(await timingSafeCompare(supplied, configuredKey))) {
    return { response: errorResponse("forbidden", "Admin credentials are invalid.", 403, request, env) };
  }
  return { user: { userId: "admin", role: "admin" } };
}

async function signToken(payload, env) {
  if (!env.SESSION_SIGNING_SECRET) {
    throw new Error("SESSION_SIGNING_SECRET is required.");
  }
  const header = { alg: "HS256", typ: "JWT" };
  const encodedHeader = base64UrlEncode(JSON.stringify(header));
  const encodedPayload = base64UrlEncode(JSON.stringify(payload));
  const signature = await hmac(`${encodedHeader}.${encodedPayload}`, env.SESSION_SIGNING_SECRET);
  return `${encodedHeader}.${encodedPayload}.${signature}`;
}

async function verifyToken(token, env) {
  if (!env.SESSION_SIGNING_SECRET) {
    throw new Error("SESSION_SIGNING_SECRET is required.");
  }
  const parts = token.split(".");
  if (parts.length !== 3) {
    throw new Error("Invalid token format.");
  }
  const expected = await hmac(`${parts[0]}.${parts[1]}`, env.SESSION_SIGNING_SECRET);
  if (!(await timingSafeCompare(parts[2], expected))) {
    throw new Error("Invalid token signature.");
  }
  return JSON.parse(base64UrlDecode(parts[1]));
}

async function hmac(value, secret) {
  const key = await crypto.subtle.importKey(
    "raw",
    TEXT_ENCODER.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign("HMAC", key, TEXT_ENCODER.encode(value));
  return base64UrlEncodeBytes(new Uint8Array(signature));
}

function base64UrlEncode(value) {
  return base64UrlEncodeBytes(TEXT_ENCODER.encode(value));
}

function base64UrlEncodeBytes(bytes) {
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlDecode(value) {
  const normalized = value.replace(/-/g, "+").replace(/_/g, "/");
  const padded = normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "=");
  return atob(padded);
}

async function timingSafeCompare(left, right) {
  const leftBytes = TEXT_ENCODER.encode(String(left));
  const rightBytes = TEXT_ENCODER.encode(String(right));
  if (leftBytes.length !== rightBytes.length) {
    await crypto.subtle.digest("SHA-256", leftBytes);
    return false;
  }
  let diff = 0;
  for (let i = 0; i < leftBytes.length; i += 1) {
    diff |= leftBytes[i] ^ rightBytes[i];
  }
  return diff === 0;
}

async function checkRateLimit(userId, request, env, ctx) {
  const now = Math.floor(Date.now() / 1000);
  const windowId = Math.floor(now / RATE_LIMIT_WINDOW_SECONDS);
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const key = `rate:${stableHash(`${userId}:${ip}:${windowId}`)}`;

  if (env.BRIE_DB) {
    const existing = await env.BRIE_DB.prepare("SELECT count FROM rate_limits WHERE key = ?").bind(key).first();
    const count = Number(existing?.count ?? 0) + 1;
    await env.BRIE_DB.prepare(
      `INSERT INTO rate_limits (key, user_id, ip_hash, window_start, count, updated_at)
       VALUES (?, ?, ?, ?, ?, ?)
       ON CONFLICT(key) DO UPDATE SET count = ?, updated_at = ?`,
    )
      .bind(key, userId, stableHash(ip), windowId * RATE_LIMIT_WINDOW_SECONDS, count, new Date().toISOString(), count, new Date().toISOString())
      .run();
    if (count > RATE_LIMIT_MAX_REQUESTS) {
      await auditLog(env, ctx, userId, "rate_limited", { key });
      return { response: errorResponse("rate_limited", "Too many requests. Please slow down.", 429, request, env) };
    }
    return {};
  }

  const cache = env.BRIE_CACHE ?? env.BRIE_MEMORY;
  if (cache) {
    const current = Number((await cache.get(key)) ?? "0") + 1;
    await cache.put(key, String(current), { expirationTtl: RATE_LIMIT_WINDOW_SECONDS * 2 });
    if (current > RATE_LIMIT_MAX_REQUESTS) {
      return { response: errorResponse("rate_limited", "Too many requests. Please slow down.", 429, request, env) };
    }
  }
  return {};
}

async function createUserSession(env, session) {
  if (!env.BRIE_DB) {
    return;
  }
  const now = new Date().toISOString();
  await env.BRIE_DB.prepare(
    "INSERT OR IGNORE INTO users (id, kind, created_at, updated_at) VALUES (?, 'anonymous', ?, ?)",
  )
    .bind(session.userId, now, now)
    .run();
  await env.BRIE_DB.prepare(
    "INSERT INTO user_sessions (id, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
  )
    .bind(session.sessionId, session.userId, session.expiresAt, now)
    .run();
}

async function saveConversationTurn(env, ctx, turn) {
  if (!env.BRIE_DB) {
    return;
  }
  const now = new Date().toISOString();
  const work = async () => {
    await env.BRIE_DB.prepare(
      "INSERT OR IGNORE INTO conversations (id, user_id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
    )
      .bind(turn.conversationId, turn.userId, turn.userMessage.slice(0, 80), turn.mode, now, now)
      .run();
    await env.BRIE_DB.prepare(
      "UPDATE conversations SET updated_at = ?, mode = ? WHERE id = ? AND user_id = ?",
    )
      .bind(now, turn.mode, turn.conversationId, turn.userId)
      .run();
    for (const item of [
      { role: "user", text: turn.userMessage },
      { role: "assistant", text: turn.assistantMessage },
    ]) {
      await env.BRIE_DB.prepare(
        "INSERT INTO messages (id, conversation_id, user_id, role, content, sources_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
      )
        .bind(
          crypto.randomUUID(),
          turn.conversationId,
          turn.userId,
          item.role,
          item.text,
          item.role === "assistant" ? JSON.stringify(turn.sources ?? []) : "[]",
          now,
        )
        .run();
    }
  };
  ctx?.waitUntil ? ctx.waitUntil(work()) : await work();
}

async function auditLog(env, ctx, userId, action, metadata = {}) {
  if (!env.BRIE_DB) {
    return;
  }
  const work = env.BRIE_DB.prepare(
    "INSERT INTO audit_logs (id, user_id, action, metadata_json, created_at) VALUES (?, ?, ?, ?, ?)",
  )
    .bind(crypto.randomUUID(), userId, action, JSON.stringify(metadata).slice(0, 2000), new Date().toISOString())
    .run();
  ctx?.waitUntil ? ctx.waitUntil(work) : await work;
}

async function logSearch(env, ctx, userId, query, provider, resultCount) {
  if (!env.BRIE_DB) {
    return;
  }
  const work = env.BRIE_DB.prepare(
    "INSERT INTO search_logs (id, user_id, query, provider, result_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
  )
    .bind(crypto.randomUUID(), userId, query, provider, resultCount, new Date().toISOString())
    .run();
  ctx?.waitUntil ? ctx.waitUntil(work) : await work;
}

async function listKnowledge(env) {
  if (!env.BRIE_DB) {
    return [];
  }
  const result = await env.BRIE_DB.prepare(
    `SELECT id, question, source, category, status, created_at, updated_at
     FROM learned_examples
     ORDER BY updated_at DESC
     LIMIT 100`,
  ).all();
  return result.results ?? [];
}

async function generateBrieDraft(message, options) {
  const server = await callModelServer(message, options);
  if (server?.reply) {
    return { reply: server.reply, source: "model_server" };
  }
  const contextPrefix = options.projectContext?.chunks?.length
    ? `Project context:\n${options.projectContext.chunks.map((chunk) => `${chunk.filePath}:${chunk.startLine}-${chunk.endLine}\n${chunk.content}`).join("\n\n")}\n\n`
    : "";
  const prompt = `${contextPrefix}Mode: ${options.mode}\nUser: ${message}\nBRIE:`;
  const raw = generateText(prompt.slice(-MODEL_DATA.config.contextSize * 4), options.maxTokens, options.temperature);
  return { reply: extractReply(raw), source: "worker_tiny_model" };
}

async function callModelServer(message, options) {
  const { env } = options;
  if (!env.MODEL_SERVER_URL || !env.MODEL_SERVER_SECRET) {
    return null;
  }
  const url = new URL("/v1/chat", env.MODEL_SERVER_URL);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort("timeout"), 8000);
  try {
    const response = await fetch(url.toString(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-BRIE-Internal-Token": env.MODEL_SERVER_SECRET,
      },
      body: JSON.stringify({
        message,
        mode: options.mode,
        projectContext: options.projectContext,
        maxTokens: options.maxTokens,
        temperature: options.temperature,
      }),
      signal: controller.signal,
    });
    if (!response.ok) {
      return null;
    }
    const data = await response.json();
    return typeof data.reply === "string" ? data : null;
  } catch (error) {
    logError("model_server_unavailable", error);
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

function chooseResponseRoute({ message, mode, projectContext, forceSearch }) {
  const query = normalize(message);
  if (forceSearch || mode === "research") return "web_research";
  if (projectContext?.chunks?.length || mode === "code" || /\b(code|error|bug|test|refactor|flutter|dart|python|javascript|typescript)\b/.test(query)) {
    return "coding";
  }
  if (mode === "study" || mode === "tutor") return "tutor";
  if (mode === "pdf" || mode === "document") return "document";
  return "direct";
}

function composeFinalReply({ message, mode, route, modelReply, projectContext, webAnswer, learnedReply, simpleReply, memoryReply }) {
  if (learnedReply?.reply) {
    return learnedReply.reply;
  }
  if (simpleReply) {
    return simpleReply;
  }

  const modelSentence = usefulModelReply(modelReply) ? modelReply : null;
  const base =
    webAnswer?.reply ??
    memoryReply ??
    buildEnglishFallback(message, mode);

  if (route === "coding") {
    const contextLine = projectContext?.chunks?.length
      ? `I used ${projectContext.chunks.length} relevant project chunk${projectContext.chunks.length === 1 ? "" : "s"} as context.`
      : "Send code, logs, or indexed project files for a more exact patch.";
    return [
      modelSentence ? `BRIE draft: ${modelSentence}` : null,
      contextLine,
      base,
      "I will separate explanations, commands, warnings, and test claims. I will not say tests passed unless they were actually run.",
    ]
      .filter(Boolean)
      .join("\n\n");
  }

  if (modelSentence && !base.includes(modelSentence)) {
    return `${modelSentence}\n\n${base}`;
  }
  return base;
}

function usefulModelReply(reply) {
  const text = String(reply ?? "").trim();
  if (text.length < 20 || text.length > 700) return false;
  const letters = text.replace(/[^a-z]/gi, "").length;
  const spaces = text.split(/\s+/).length;
  return letters / Math.max(text.length, 1) > 0.55 && spaces >= 4 && !/(.)\1{5,}/.test(text);
}

function sanitizeProjectContext(value) {
  if (!value || !Array.isArray(value.chunks)) {
    return { chunks: [] };
  }
  return {
    chunks: value.chunks.slice(0, 8).map((chunk) => ({
      filePath: normalizeProjectPath(chunk.filePath ?? chunk.path ?? "") ?? "unknown",
      language: detectLanguage(chunk.filePath ?? chunk.path ?? ""),
      startLine: Number(chunk.startLine ?? 1),
      endLine: Number(chunk.endLine ?? chunk.startLine ?? 1),
      content: String(chunk.content ?? "").slice(0, 2000),
    })),
  };
}

function normalizeProjectPath(path) {
  const cleaned = String(path).replace(/\\/g, "/").replace(/^\/+/, "").trim();
  if (!cleaned || cleaned.includes("..")) {
    return null;
  }
  return cleaned.slice(0, 240);
}

function shouldExcludeProjectPath(path) {
  const lower = path.toLowerCase();
  const blocked = [
    "build/",
    ".dart_tool/",
    ".git/",
    "node_modules/",
    "android/.gradle/",
    ".idea/",
    "coverage/",
  ];
  if (blocked.some((part) => lower.includes(part))) return true;
  return /\.(env|keystore|jks|p12|pfx|png|jpg|jpeg|gif|webp|ico|zip|gz|7z|exe|dll|so|dylib)$/i.test(lower);
}

function looksBinary(content) {
  return String(content).includes("\u0000");
}

function chunkProjectFile(projectId, filePath, content) {
  const lines = String(content).split(/\r?\n/);
  const language = detectLanguage(filePath);
  const chunks = [];
  const chunkSize = 80;
  const overlap = 12;
  for (let start = 0; start < lines.length; start += chunkSize - overlap) {
    const slice = lines.slice(start, start + chunkSize);
    if (slice.join("").trim().length === 0) continue;
    chunks.push({
      id: crypto.randomUUID(),
      projectId,
      filePath,
      language,
      startLine: start + 1,
      endLine: start + slice.length,
      content: slice.join("\n").slice(0, 6000),
      tokens: contentTokens(slice.join(" ")).size,
    });
  }
  return chunks;
}

function detectLanguage(path) {
  const lower = String(path).toLowerCase();
  if (lower.endsWith(".dart")) return "Dart";
  if (lower.endsWith(".py")) return "Python";
  if (lower.endsWith(".js")) return "JavaScript";
  if (lower.endsWith(".ts")) return "TypeScript";
  if (lower.endsWith(".html")) return "HTML";
  if (lower.endsWith(".css")) return "CSS";
  if (lower.endsWith(".java")) return "Java";
  if (lower.endsWith(".kt")) return "Kotlin";
  if (lower.endsWith(".c")) return "C";
  if (lower.endsWith(".cpp") || lower.endsWith(".cc") || lower.endsWith(".h")) return "C++";
  if (lower.endsWith(".cs")) return "C#";
  if (lower.endsWith(".sql")) return "SQL";
  if (lower.endsWith(".json")) return "JSON";
  return "Text";
}

function detectProjectFramework(paths) {
  const joined = paths.join("\n").toLowerCase();
  if (joined.includes("pubspec.yaml") || joined.includes(".dart")) return "Flutter/Dart";
  if (joined.includes("package.json")) return "JavaScript/Node";
  if (joined.includes("pyproject.toml") || joined.includes("requirements.txt")) return "Python";
  if (joined.includes("build.gradle") || joined.includes(".kt")) return "Android/Kotlin";
  return "Unknown";
}

async function searchProjectChunks(env, userId, projectId, query) {
  if (!env.BRIE_DB) {
    return [];
  }
  const result = await env.BRIE_DB.prepare(
    `SELECT file_path, language, start_line, end_line, content
     FROM project_chunks
     WHERE user_id = ? AND project_id = ?
     ORDER BY created_at DESC
     LIMIT 200`,
  )
    .bind(userId, projectId)
    .all();
  const queryTokens = contentTokens(normalize(query));
  return (result.results ?? [])
    .map((row) => ({
      filePath: row.file_path,
      language: row.language,
      startLine: row.start_line,
      endLine: row.end_line,
      content: row.content,
      score: similarityScore([...queryTokens].join(" "), normalize(row.content)),
    }))
    .filter((row) => row.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8);
}

function splitForStream(text) {
  const words = String(text).split(/(\s+)/);
  const chunks = [];
  let current = "";
  for (const word of words) {
    current += word;
    if (current.length >= 24) {
      chunks.push(current);
      current = "";
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function logError(event, error) {
  console.error(
    JSON.stringify({
      level: "error",
      event,
      message: error?.message ?? String(error),
    }),
  );
}

function generateText(prompt, maxTokens, temperature) {
  const contextSize = MODEL_DATA.config.contextSize;
  const visibleIds = encode(prompt);
  const contextIds = [...visibleIds];

  while (contextIds.length < contextSize) {
    contextIds.unshift(newlineId);
  }

  for (let i = 0; i < maxTokens; i += 1) {
    const context = contextIds.slice(-contextSize);
    const logits = forward(context);
    const probs = softmax(logits, temperature);
    const nextId = sample(probs);
    contextIds.push(nextId);
    visibleIds.push(nextId);

    const decoded = decode(visibleIds);
    if (decoded.includes("\n\nUser:")) {
      break;
    }
  }

  return decode(visibleIds).trimStart();
}

function forward(context) {
  const { contextSize, embedSize, hiddenSize, vocabSize } = MODEL_DATA.config;
  const flatSize = contextSize * embedSize;
  const flat = new Float32Array(flatSize);

  for (let pos = 0; pos < contextSize; pos += 1) {
    const token = context[pos] ?? newlineId;
    const sourceOffset = token * embedSize;
    const targetOffset = pos * embedSize;

    for (let i = 0; i < embedSize; i += 1) {
      flat[targetOffset + i] = tensors.embedding[sourceOffset + i];
    }
  }

  const hidden = new Float32Array(hiddenSize);
  for (let h = 0; h < hiddenSize; h += 1) {
    let sum = tensors.b1[h];
    for (let i = 0; i < flatSize; i += 1) {
      sum += flat[i] * tensors.w1[i * hiddenSize + h];
    }
    hidden[h] = Math.tanh(sum);
  }

  const logits = new Float32Array(vocabSize);
  for (let v = 0; v < vocabSize; v += 1) {
    let sum = tensors.b2[v];
    for (let h = 0; h < hiddenSize; h += 1) {
      sum += hidden[h] * tensors.w2[h * vocabSize + v];
    }
    logits[v] = sum;
  }

  return logits;
}

function softmax(logits, temperature) {
  let max = -Infinity;
  for (const value of logits) {
    const scaled = value / temperature;
    if (scaled > max) max = scaled;
  }

  const probs = new Float32Array(logits.length);
  let total = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const value = Math.exp(logits[i] / temperature - max);
    probs[i] = value;
    total += value;
  }

  for (let i = 0; i < probs.length; i += 1) {
    probs[i] /= total;
  }

  return probs;
}

function sample(probs) {
  const target = randomFloat();
  let running = 0;

  for (let i = 0; i < probs.length; i += 1) {
    running += probs[i];
    if (target <= running) {
      return i;
    }
  }

  return probs.length - 1;
}

function randomFloat() {
  const bytes = new Uint32Array(1);
  crypto.getRandomValues(bytes);
  return bytes[0] / 4294967296;
}

function encode(text) {
  const ids = [];
  for (const char of text) {
    ids.push(stoi.get(char) ?? (char === "\r" ? newlineId : spaceId));
  }
  return ids;
}

function decode(ids) {
  return ids.map((id) => chars[id] ?? "").join("");
}

function extractReply(raw) {
  const marker = "BRIE:";
  const start = raw.lastIndexOf(marker);
  let reply = start >= 0 ? raw.slice(start + marker.length) : raw;
  const nextUser = reply.indexOf("\n\nUser:");
  if (nextUser >= 0) {
    reply = reply.slice(0, nextUser);
  }

  return reply.trim() || "I am BRIE tiny. I need more training data for that.";
}

function decodeModelTensors(encodedTensors) {
  const decoded = {};
  for (const [name, tensor] of Object.entries(encodedTensors)) {
    decoded[name] = decodeFloat32(tensor.data);
  }
  return decoded;
}

function decodeFloat32(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

function clampNumber(value, min, max, fallback) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, value));
}

function errorResponse(code, message, status = 400, request = null, env = {}) {
  return jsonResponse(
    {
      error: {
        code,
        message,
      },
      requestId: crypto.randomUUID(),
    },
    status,
    request,
    env,
  );
}

function jsonResponse(data, status = 200, request = null, env = {}) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: {
      ...corsHeadersForRequest(request, env),
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "Referrer-Policy": "no-referrer",
    },
  });
}
