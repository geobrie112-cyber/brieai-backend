import {reasonLocally, metadata as brain} from './reasoning.js';
import { scopeAnswer, specialist } from "./scope.js";
import { conversation, preferences, personalAnswer, formatAnswer } from "./conversation.js";
import { MODEL_DATA } from "./model_data.js";
import { RESPONSE_MEMORY } from "./response_memory.js";

const DEFAULT_ALLOWED_ORIGINS = [
  "http://localhost",
  "http://127.0.0.1",
  "https://brieai-frontend.pages.dev",
];
const MAX_CHAT_BYTES = 128_000;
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
      assistantVersion: "5.0",
      reasoning: {name:brain.name,parameters:brain.parameters,words:brain.words},
      specialist,
      supports: ["local_inference", "local_generation", "scope_generated", "pentest-legal", "recent_history", "personal_rules", "study", "calculation"],
      storage: {
        d1: Boolean(env.BRIE_DB),
        r2: Boolean(env.BRIE_PROJECTS),
        cache: Boolean(env.BRIE_CACHE || env.BRIE_MEMORY),
      },
      search: {
        google: false, dictionary: true, compactReasoning: 3, catalogs: ["Crossref","Open Library","Hacker News"],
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

  const body = await readJson(request, false, MAX_CHAT_BYTES);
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

  if (/^\s*(learn|teach)\s*(?::|.*=>)/i.test(message)) {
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
  const mode = typeof body.mode === "string" ? body.mode.slice(0,40) : "general";
  const conversationId =
    typeof body.conversationId === "string" && body.conversationId.length < 80
      ? body.conversationId
      : crypto.randomUUID();
  const profile = preferences(body.preferences);
  const history = conversation(body.conversationHistory, message, profile);
  const command = message.match(/^\/(fast|deep|research|search|notes)\s+(.+)$/is);
  const strategy = command?.[1].toLowerCase() || mode.toLowerCase();
  const q = command?.[2].trim() || message;
  const projectContext = sanitizeProjectContext(body.projectContext);
  const explicitWeb = ["search","research"].includes(strategy) || shouldSearchFirst(q);
  const forceSearch = explicitWeb && strategy !== "fast";
  const topic = !profile.noWeb && strategy !== "fast" && !projectContext.chunks.length ? publicTopic(q) : "";
  const proof = !forceSearch && strategy !== "notes" && compactProof(q.replace(/^\/reason\s+/i,""),profile.brief && strategy !== "deep");
  const granularity = /^(?:what is|define|explain|what does) (?:data )?granu(?:a)?lity(?: mean)?[?.!]*$/i.test(q);
  const analysis = !forceSearch && strategy !== "notes" && analyze(q,profile.brief && strategy !== "deep");
  const local = analysis ? {reply:analysis,answerSource:"calculation_or_deduction"} : strategy === "notes" ? {reply:readNotes(q,projectContext.chunks),answerSource:"project_extract"} :
    forceSearch ? null : proof ? {reply:proof,answerSource:"verified_inference"} :
    granularity ? {reply:"Data granularity is the level of detail in a dataset. A meter reading every minute gives 1,440 readings per day. A daily total gives just one. The minute readings have finer granularity and can reveal short power spikes that the daily total hides.",answerSource:"built_in"} :
    reasonLocally(q,history,strategy==="deep"?{...profile,steps:true,brief:false}:profile,mode);
  if(local)return jsonResponse({
    ...local,model:brain.name,fromScratch:true,modelUsed:local.answerSource.startsWith("local_"),learned:false,sources:[],
    contextTurns:history.length,route:"reason",conversationId,language:"English",maxTokens,temperature,
  },200,request,env);
  const scoped = !forceSearch && scopeAnswer(q, mode, history, profile);
  if (scoped) {
    // Reuse the bounded client transcript without writing the case to the messages table.
    return jsonResponse({
      ...scoped, learned: false, model: specialist.name, fromScratch: true,
      contextTurns: history.length, route: "pentest-legal", conversationId,
      language: "English", maxTokens, temperature,
    }, 200, request, env);
  }
  const personal = !forceSearch && personalAnswer(q, history, profile);
  const simpleReply = personal || (!forceSearch && answerSimpleQuestion(q)) || null;
  const learnedReply = forceSearch || simpleReply ? null : await findLearnedReply(q, env, auth.user.userId);
  const match = forceSearch || simpleReply || learnedReply ? null : findEnglishReply(q);
  const memoryReply = match?.reply;
  const exact = simpleReply || learnedReply?.reply || memoryReply;
  const publicQuery = /^(?:explain|define|who (?:is|was)|what (?:is|are|was|does)|tell me about|where is|why (?:is|are)|how (?:does|do))\s/i.test(q);
  const webAnswer = topic && (forceSearch || (!exact && (publicQuery || strategy==="deep" && /^(?:discuss|describe|compare|summarize) /i.test(q))))
    ? await searchAndAnswer(topic, strategy === "research" || strategy === "deep") : null;
  if (forceSearch && !webAnswer) {
    const reply = profile.noWeb ? "Web lookup is off in My rules." :
      projectContext.chunks.length ? "Open a chat without project text to research a public topic." :
      !topic ? "Use a short public topic without personal details or special characters." :
      "I couldn't verify that topic with the available reference sources. Try a more specific term.";
    return jsonResponse({reply,sources:[],answerSource:"search_unavailable",model:brain.name,fromScratch:true,modelUsed:false,learned:false,conversationId,route:"search",contextTurns:history.length,language:"English",maxTokens,temperature},200,request,env);
  }
  const route = chooseResponseRoute({ message, mode, projectContext, forceSearch });
  const modelResult = exact || webAnswer ? null : await generateBrieDraft(q, {
    env, mode, projectContext, history, maxTokens, temperature,
  });
  // Short character-model drafts are unverified. A draft alone is not a factual answer.
  const modelReply = modelResult?.reply || null;
  const base = exact || webAnswer?.reply || modelReply || modeReply(message,mode) ||
    (profile.noWeb ? "I don’t have a confident local answer. Web lookup is off in My rules." : buildEnglishFallback(message, mode));
  const reply = formatAnswer(base,profile,message);
  const answerSource = personal ? "context" : simpleReply ? "built_in" : learnedReply ? "knowledge" :
    memoryReply ? (match.ranked ? "ranked_retrieval" : "retrieval") : webAnswer ? "search" : modelReply ? modelResult.source : "clarification";

  if (!webAnswer && !forceSearch) await saveConversationTurn(env, ctx, {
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
    modelUsed: Boolean(modelReply || match?.ranked),
    answerSource,
    contextTurns: history.length,
    route,
    conversationId,
    language: "English",
    maxTokens,
    temperature,
    ...(shouldExposeDebug(env) ? { debug: { modelReply, modelSource: modelResult?.source ?? answerSource } } : {}),
  }, 200, request, env);
}

async function handleChatStream(request, env, ctx) {
  const result = await handleChat(request, env, ctx);
  if (!result.ok) {
    return result;
  }
  const data = await result.json();
  const encoder = new TextEncoder();
  const links = data.sources.filter(s=>/^https?:\/\//i.test(s.url||"")).map(s=>s.url);
  const chunks = splitForStream(data.reply + (links.length ? "\n\nSources\n"+links.join("\n") : ""));
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(`event: meta\ndata: ${JSON.stringify({ conversationId: data.conversationId, answerSource: data.answerSource, contextTurns:data.contextTurns })}\n\n`));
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

  if (/\bwho\s+are\s+you\b/.test(query)) {
    return "I am BRIE, a small assistant we are building from scratch. I can use my tiny training data and public web lookup to answer more useful questions.";
  }

  if (/\bwhy\s+is\s+the\s+sky\s+blue\b/.test(query) || /\bsky\s+blue\b/.test(query)) {
    return "The sky looks blue because air molecules scatter sunlight. Blue light has shorter wavelengths, so it scatters more than red light. This scattering sends blue light in many directions, which makes the daytime sky look blue.";
  }

  if (/\bwhat\s+is\s+the\s+internet\b/.test(query)) {
    return "The internet is a global network of connected computers and servers. It lets people send data, open websites, use apps, stream media, and communicate across the world.";
  }

  return null;
}

function shouldSearchFirst(message) {
  return /^(search|look up|find|latest|current|today|news)\b/i.test(String(message).trim());
}


// Bounded expression grammar. No eval, implicit units or executable input.
function analyze(q, brief) {
  if(q.length>900)return;
  const fmt=x=>String(+x.toPrecision(10));
  const explain=(value,why)=>brief?value:value+"\n"+why;
  const expr=q.toLowerCase().replace(/^(?:calculate|evaluate|what is|solve)\s+/,"").replace(/\?$/,"").replace(/×/g,"*").replace(/÷/g,"/");
  if(expr.length<=200 && /[0-9]/.test(expr) && /[+*/^()-]/.test(expr)) {
    const parts=expr.match(/\d+(?:\.\d+)?|[a-z]+|[^\s]/g)||[];
    let i=0;
    const take=x=>parts[i]===x && ++i;
    function parse(min=0){
      let n;
      if(take("-"))n=-parse(3);
      else if(take("+"))n=parse(3);
      else if(take("(")){n=parse();if(!take(")"))throw Error()}
      else if(take("pi"))n=Math.PI;
      else if(["sqrt","abs","sin","cos","tan","log","ln","exp"].includes(parts[i])){
        const f=parts[i++];if(!take("("))throw Error();
        const a=parse();if(!take(")"))throw Error();
        n=Math[f==="log"?"log10":f==="ln"?"log":f](a);
      }else {if(!/^\d/.test(parts[i]))throw Error();n=+parts[i++]}
      while(true){
        const op=parts[i], prec="+-".includes(op)?1:"*/".includes(op)?2:op==="^"?4:0;
        if(!prec||prec<min)break;
        i++; const b=parse(prec+(op==="^"?0:1));
        n=op==="+"?n+b:op==="-"?n-b:op==="*"?n*b:op==="/"?n/b:n**b;
        if(!Number.isFinite(n))throw RangeError();
      }
      return n;
    }
    try {const n=parse();if(i===parts.length && Number.isFinite(n))return explain(fmt(n),expr+" = "+fmt(n)+(/sin|cos|tan/.test(expr)?" (radians)":""))}catch{}
  }
  const pair=expr.match(/^([+-]?\d{0,5})x\s*([+-])\s*(\d{0,5})y\s*=\s*(-?\d{1,6})\s*[,;]\s*([+-]?\d{0,5})x\s*([+-])\s*(\d{0,5})y\s*=\s*(-?\d{1,6})$/);
  if(pair){
    const coef=s=>s===""||s==="+"?1:s==="-"?-1:+s;
    const a=coef(pair[1]),b=coef(pair[2]+pair[3]),c=+pair[4],d=coef(pair[5]),e=coef(pair[6]+pair[7]),f=+pair[8];
    const D=a*e-b*d,X=c*e-b*f,Y=a*f-c*d;
    if(!D)return X||Y||(!a&&!b&&c)||(!d&&!e&&f)?"Inconsistent equations. No solution.":"Dependent equations. There is no unique solution.";
    return explain("x ≈ "+fmt(X/D)+", y ≈ "+fmt(Y/D),"Determinant = "+D+". By elimination, x = "+X+"/"+D+" and y = "+Y+"/"+D+".");
  }
  const units=expr.replace(/\s+/g," ").replace(/,/g,"").trim();
  const motor=units.match(/^(?:induction )?motor (?:at )?(\d+(?:\.\d+)?)\s*hz (\d+) poles? (\d+(?:\.\d+)?)\s*rpm$/);
  if(motor){
    const [,f,p,r]=motor;if(!+f||!+p||p%2)return "Use a positive frequency and a positive even pole count.";
    const ns=120*f/p,s=(ns-r)/ns;
    return explain("Synchronous speed "+fmt(ns)+" rpm · Slip "+fmt(100*s)+"% · Rotor frequency "+fmt(Math.abs(s*f))+" Hz","Ns = 120f/P. Slip = (Ns − N)/Ns. Rotor frequency = |slip| × f.");
  }
  const rc=units.match(/^rc (\d+(?:\.\d+)?)\s*(k?)(?:ohms?|ω) (\d+(?:\.\d+)?)\s*([unmµ]?)f$/);
  if(rc){
    const t=rc[1]*(rc[2]?1000:1)*rc[3]*({"":1,m:.001,u:1e-6,"µ":1e-6,n:1e-9}[rc[4]]);
    if(!t)return "Use positive resistance and capacitance.";
    return explain("Time constant "+fmt(t)+" s · Cutoff "+fmt(1/(2*Math.PI*t))+" Hz","For a first-order RC filter, τ = RC and fc = 1/(2πτ).");
  }
  const phase=units.match(/^(?:three|3)[ -]phase (\d+(?:\.\d+)?)\s*v (\d+(?:\.\d+)?)\s*a (?:pf )?(\d+(?:\.\d+)?)$/);
  if(phase){
    const S=Math.sqrt(3)*phase[1]*phase[2],pf=+phase[3];
    if(pf>1)return "Power factor must be between 0 and 1.";
    return explain("Real power "+fmt(S*pf)+" W · Apparent power "+fmt(S)+" VA · Reactive magnitude "+fmt(S*Math.sqrt(1-pf*pf))+" var","Balanced sinusoidal load with line voltage and current. S = √3 VI, P = S × PF, |Q| = √(S² − P²).");
  }
  // Transitive class membership. Never assume the converse or a closed world.
  const clauses=expr.split(/[.;]\s*/).map(t=>t.trim()).filter(Boolean);
  const goal=clauses.pop()?.match(/^are all ([a-z -]+) ([a-z-]+)$/);
  if(!goal||!clauses.length||clauses.length>24)return;
  const edges=[],neg=[];
  for(const item of clauses){
    const m=item.match(/^(all|no) ([a-z -]+) are ([a-z -]+)$/);if(!m)return;
    (m[1]==="all"?edges:neg).push([m[2],m[3]]);
  }
  const paths=new Map([[goal[1],[goal[1]]]]);
  for(const [k,path] of paths)for(const [a,b] of edges)if(k===a&&!paths.has(b))paths.set(b,[...path,b]);
  const excluded=neg.find(([a,b])=>paths.has(a)&&paths.has(b));
  if(excluded)return "The premises exclude any member of "+goal[1]+". Check the conflicting classifications.";
  if(paths.has(goal[2]))return explain("Yes.",paths.get(goal[2]).join(" → "));
  if(neg.some(([a,b])=>paths.has(a)&&b===goal[2]||paths.has(b)&&a===goal[2]))return "The classes are disjoint according to the premises.";
  return "Insufficient evidence. The given relationships do not establish that classification.";
}

// BRIE compact reasoning. Only accept complete grammars, never evaluate user code.
function compactProof(input, brief) {
  if (!input || input.length > 1400) return;
  const q = input.trim().replace(/[?.!]$/, "").trim();
  const show = n => String(+n.toPrecision(11));
  const result = (value, proof) => brief ? value : value + "\n" + proof;
  const eq = q.replace(/\s+/g," ").match(/^(?:solve )?([+-]?\d{0,6})x(?:\s*([+-])\s*(\d{1,6}))?\s*=\s*(?:([+-]?\d{0,6})x(?:\s*([+-])\s*(\d{1,6}))?|([+-]?\d{1,6}))$/i);
  if (eq) {
    const coef = s => s == null ? 0 : s === "-" ? -1 : s === "+" || !s ? 1 : Number(s);
    const a = coef(eq[1]), b = Number((eq[2] || "") + (eq[3] || "0"));
    const c = coef(eq[4]), d = Number(eq[7] || (eq[5] || "") + (eq[6] || "0"));
    const k = a-c, v = d-b;
    if (!k) return v ? "No solution. The equation reduces to 0 = "+v+"." : "Every real x works. Both sides are identical.";
    const x = v/k;
    if (a*v+b*k !== c*v+d*k) return;
    return result("x "+(v%k ? "≈ " : "= ")+show(x), "Collect like terms to get "+k+"x = "+v+". Check using x = ("+v+")/("+k+") gives "+show(a*x+b)+" on both sides.");
  }
  const pct = q.match(/^(?:what is )?(\d{1,9}(?:\.\d{1,4})?)\s*%\s+of\s+(\d{1,9}(?:\.\d{1,4})?)$/i);
  if (pct) return result(show(pct[1]*pct[2]/100),pct[1]+" ÷ 100 × "+pct[2]);
  // Forward chaining with explicit negation. Absence of evidence is unknown.
  const lines = q.toLowerCase().split(/[.;\n]+/).map(x=>x.trim()).filter(Boolean);
  const ask = lines.pop()?.match(/^(?:is it true that|can we conclude that|prove|check) (.+)$/);
  if (!ask || !lines.length || lines.length > 28) return;
  const norm = s => s.replace(/\s+/g," ").replace(/^not /,"!").replace(/^([a-z]+) is not (.+)$/,"!$1 is $2");
  const atom = s => /^!?[a-z][a-z0-9 -]{0,58}$/.test(s) && !/\b(?:if|or|and|unless|not|then|maybe)\b/.test(s);
  const goal = norm(ask[1]);
  if (!atom(goal)) return;
  const known = new Set(), rules = [], steps = [];
  const opposite = s => s.startsWith("!") ? s.slice(1) : "!"+s;
  const label = s => s.replace(/^!/,"not ");
  for (const line of lines) {
    const rule = line.match(/^if (.+?),? then (.+)$/);
    if (!rule) {
      const fact = norm(line);
      if (!atom(fact)) return;
      known.add(fact);
    } else {
      const needs = rule[1].split(" and ").map(norm), gives = norm(rule[2]);
      if (!needs.every(atom) || !atom(gives)) return;
      rules.push({needs,gives});
    }
  }
  let changed;
  do {
    changed = false;
    for (const {needs,gives} of rules) {
      if (!known.has(gives) && needs.every(s=>known.has(s))) {
        known.add(gives);
        steps.push(needs.map(label).join(" + ")+" → "+label(gives));
        changed = true;
      }
    }
  } while (changed);
  for (const s of known) if (known.has(opposite(s))) return "Contradiction. The premises support both “"+label(s)+"” and “"+label(opposite(s))+"”.";
  const outcome = known.has(goal) ? "Yes." : known.has(opposite(goal)) ? "No." : "Insufficient evidence to decide.";
  return result(outcome,steps.join("\n") || "Checked the stated facts and rules.");
}

function rankPassages(query, passages) {
  const words = s => s.toLowerCase().match(/[\p{L}\d]+/gu) || [];
  const keys = [...new Set(words(query).filter(w=>! /^(a|an|in|on|is|are|the|of|for|to|and|what|does|how|why|from|explain|define|mean)$/.test(w)))];
  if (!keys.length) return [];
  return passages.map(p=>{
    const set = new Set(words(p.text));
    const hits = keys.filter(w=>set.has(w)).length;
    return {...p,score:hits/keys.length};
  }).filter(p=>p.score>=0.5).sort((a,b)=>b.score-a.score);
}

function readNotes(topic, chunks) {
  const passages = chunks.flatMap(c=>c.content.split(/(?<=[.!?])\s+|\n+/).filter(t=>t.trim()).slice(0,60)
    .map(text=>({text:text.slice(0,440),file:c.filePath})));
  const best = rankPassages(topic,passages).slice(0,3);
  return best.map(p=>p.file+" — "+p.text).join("\n\n") || "No matching passage in the attached project text.";
}

function publicTopic(message) {
  const q = message.replace(/^(?:\/?research|\/?search|look up|find)\s+(?:for\s+)?/i,"")
    .replace(/^(?:tell me about|define|explain|what (?:is|are|was)|who (?:is|was)|where is|meaning of|what does)\s+/i,"")
    .replace(/(?: mean)?[?!.]*$/i,"").trim().replace(/\bgranuality\b/ig,"granularity");
  if (q.length<2 || q.length>120 || !/^[\p{L}\p{N} '’()-]+$/u.test(q) ||
      /\b(?:my|mine|our|us|me|your|you|his|her|him|i|this|that|it|they|previous|private|personal|password|token|secret|account|key|address|pin|phone|email|session|passport|card|login|bank|medical)\b|\d{5}|[\w-]{30}/i.test(q)) return "";
  return q;
}

async function dictionaryLookup(q) {
  const url = "https://api.dictionaryapi.dev/api/v2/entries/en/"+encodeURIComponent(q);
  const data = await fetchJson(url,{timeoutMs:2600});
  const meaning=data?.[0]?.meanings?.[0];
  const def=meaning?.definitions?.[0]?.definition;
  if(typeof def!=="string")return null;
  return {reply:cleanExtract(def),sources:[{provider:"Free Dictionary",title:q,url,
    snippet:def.slice(0,220),searchedAt:new Date().toISOString()}]};
}


async function catalog(query,kind) {
  const term=encodeURIComponent(query);
  const urls={
    papers:"https://api.crossref.org/works?rows=3&select=title,DOI,published&query.bibliographic="+term,
    books:"https://openlibrary.org/search.json?limit=3&fields=key,title,author_name,first_publish_year&q="+term,
    tech:"https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage=4&query="+term
  };
  const data=await fetchJson(urls[kind],{timeoutMs:3500});
  const hits=[];
  for(const item of data?.message?.items||data?.docs||data?.hits||[]){
    let title,url,provider,year;
    if(kind==="papers"&&/^10\.\d{4,9}\//.test(item.DOI)){
      title=item.title?.[0]; url="https://doi.org/"+encodeURI(item.DOI);provider="Crossref paper";year=item.published?.["date-parts"]?.[0]?.[0];
    }else if(kind==="books"&&/^\/works\/OL\d+W$/.test(item.key)){
      title=item.title;url="https://openlibrary.org"+item.key;provider="Open Library book";year=item.first_publish_year;
    }else if(kind==="tech"&&/^\d+$/.test(item.objectID)){
      title=item.title;url="https://news.ycombinator.com/item?id="+item.objectID;provider="Hacker News discussion";year=item.created_at?.slice(0,4);
    }else continue;
    if(!title)continue;
    title=String(title).replace(/<[^>]*>/g,"").replace(/[\r\n]/g," ").slice(0,180);
    hits.push({text:title,title,url,provider,year});
  }
  const best=rankPassages(query,hits)[0];
  if(!best)return null;
  const {title,url,provider,year}=best;
  return {reply:"Related reading — "+title+(year?" ("+year+")":""),sources:[{title,url,provider,snippet:title,searchedAt:new Date().toISOString()}]};
}

async function searchAndAnswer(query, multi) {
  const title = /^data granularity$/i.test(query) ? "Granularity" : query[0].toUpperCase()+query.slice(1).replace(/ /g,"_");
  const jobs = [wikiSummary(title),searchWikipedia(query),searchDuckDuckGo(query)];
  if (/^[a-z]{2,32}$/i.test(query)) jobs.unshift(dictionaryLookup(query));
  if(multi)for(const k of ["papers","books","tech"])jobs.push(catalog(query,k));
  const results = await Promise.allSettled(jobs);
  // Keep the original query for relevance scoring when broadening a term.
  if (/^data granularity$/i.test(query) && !results.some(r=>r.value?.sources?.length)) {
    results.push(...await Promise.allSettled([searchDuckDuckGo("granularity")]));
  }
  const candidates = [];
  for (const {value} of results) {
    const source=value?.sources?.[0];
    if (!source || !/^https:\/\/[a-z0-9.-]+\//i.test(source.url)) continue;
    const reply = value.reply.replace(/[<>]/g,"").replace(/\s+/g," ").trim();
    if (!reply || /may refer to[: ]/i.test(reply)) continue;
    candidates.push({source,reply,text:source.title+" "+reply});
  }
  const seen = new Set();
  const best = rankPassages(query,candidates).filter(p=>{
    const key=p.reply.toLowerCase().replace(/^.*?: /,"").slice(0,75);
    if(seen.has(key)||seen.has(p.source.url))return false;
    seen.add(key); seen.add(p.source.url); return true;
  }).slice(0,multi?5:1);
  if(!best.length)return null;
  return {reply:best.map(p=>p.source.provider+" — "+p.reply).join("\n\n"),
    sources:best.map(p=>p.source)};
}

async function searchWikipedia(query) {
  const searchUrl = new URL("https://en.wikipedia.org/w/api.php");
  searchUrl.searchParams.set("action", "query");
  searchUrl.searchParams.set("list", "search");
  searchUrl.searchParams.set("srsearch", query);
  searchUrl.searchParams.set("format", "json");
  searchUrl.searchParams.set("origin", "*");

  const searchResponse = await fetchJson(searchUrl.toString(), { timeoutMs: 2400, retries: 0 });
  const firstResult = searchResponse?.query?.search?.[0];
  if (!firstResult?.title) {
    return null;
  }

  return wikiSummary(firstResult.title);
}

async function wikiSummary(page) {
  const summaryUrl = "https://en.wikipedia.org/api/rest_v1/page/summary/"+encodeURIComponent(page);
  const summary = await fetchJson(summaryUrl, { timeoutMs: 2400, retries: 0 });
  if (!summary?.extract) {
    return null;
  }

  if (summary.type === "disambiguation") return null;
  const title = summary.title ?? page;
  const sourceUrl = summary.content_urls?.desktop?.page ?? `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;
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

  const data = await fetchJson(url.toString(), { timeoutMs: 2400, retries: 0 });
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

      return await response.json();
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

// Exact matches beat guesses. Only break close ties with BRIE's own trained weights.
// Score the first characters of each candidate conditioned on the user prompt.
function prefixScore(message, reply) {
  const size = MODEL_DATA.config.contextSize;
  const ids = encode(("User: " + message + "\nBRIE: ").slice(-size)).slice(-size);
  while (ids.length < size) ids.unshift(newlineId);
  const target = encode(reply.slice(0, 10));
  let total = 0;
  for (const id of target) {
    total += Math.log(Math.max(softmax(forward(ids), 1)[id], 1e-12));
    ids.shift();
    ids.push(id);
  }
  return total / Math.max(target.length, 1);
}

const knowledge = RESPONSE_MEMORY.map(item => ({...item, key:normalize(item.prompt)}));
function findEnglishReply(message) {
  const query = normalize(message).replace(/^(?:hi|hey|hello)(?: brie)? /, "");
  if (!query || query.length > 220) return null;
  const exact = knowledge.find(item => item.key === query);
  if (exact) return {reply:exact.reply};
  const candidates = knowledge.map(item => ({item, score:similarityScore(query,item.key)}))
    .filter(c=>c.score>=0.74).sort((a,b)=>b.score-a.score);
  if (!candidates.length) return null;
  const ties = candidates.filter(c=>c.score===candidates[0].score).slice(0,3);
  if (ties.length === 1) return {reply:ties[0].item.reply};
  for(const c of ties) c.fit = prefixScore(message,c.item.reply);
  ties.sort((a,b)=>b.fit-a.fit);
  return {reply:ties[0].item.reply,ranked:true};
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
  return "I don’t have a confident answer yet. Add a specific topic or start with “search” to request a public lookup.";
}

function similarityScore(query, candidate) {
  if (query === candidate) {
    return 1;
  }

  const subject = value => value.replace(/^(?:hi |hey |hello )?(?:please )?(?:can you )?(?:what is |what are |who is |give me a definition of |explain |define |tell me about |teach me )?(?:an? |the )?/, "").trim();
  if(subject(query).length>1 && subject(query)===subject(candidate)) return 0.97;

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

async function readJson(request, allowEmpty = false, limit = 0) {
  try {
    let text;
    if (limit && request.body) {
      const reader = request.body.getReader();
      const decoder = new TextDecoder();
      const chunks = [];
      let bytes = 0;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        bytes += value.byteLength;
        if (bytes > limit) {
          await reader.cancel();
          return { error: "Chat payload too large." };
        }
        chunks.push(decoder.decode(value, {stream:true}));
      }
      text = chunks.join("") + decoder.decode();
    } else {
      text = await request.text();
    }
    if (!text.trim()) {
      return allowEmpty ? {} : { error: "Request body must be JSON." };
    }
    const data = JSON.parse(text);
    return data && typeof data === "object" && !Array.isArray(data) ? data : {error:"Expected a JSON object."};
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
    const owned = await env.BRIE_DB.prepare(
      "UPDATE conversations SET updated_at = ?, mode = ? WHERE id = ? AND user_id = ?",
    )
      .bind(now, turn.mode, turn.conversationId, turn.userId)
      .run();
    if (!owned.meta?.changes) return;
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
  const historyPrefix = options.history.map(t => (t.role==="user"?"User: ":"BRIE: ")+t.content).join("\n");
  const prompt = `${contextPrefix}${historyPrefix}\nMode: ${options.mode}\nUser: ${message}\nBRIE:`;
  // Constrain the very small character model to completing known responses only.
  // Do not echo hallucinations or send personal information to search providers.
  const raw = generateText(prompt.slice(-MODEL_DATA.config.contextSize * 4), Math.min(options.maxTokens, 28), options.temperature);
  const draft = normalize(extractReply(raw));
  if (draft.length < 16) return null;
  const key = normalize(message);
  const supported = knowledge.filter(x => normalize(x.reply).startsWith(draft) && similarityScore(key,x.key) >= 0.6);
  return supported.length === 1 ? {reply:supported[0].reply,source:"worker_tiny_model"} : null;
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
        conversationHistory: options.history,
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

function sanitizeProjectContext(value) {
  if (!value || !Array.isArray(value.chunks)) {
    return { chunks: [] };
  }
  return {
    chunks: value.chunks.filter(c=>c && typeof c==="object").slice(0, 8).map((chunk) => ({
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
