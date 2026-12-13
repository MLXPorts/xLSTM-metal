import { spawn } from "node:child_process";
import path from "node:path";

import {
  PACKAGE_NAME,
  PACKAGE_ROOT,
  VERSION,
  assertLocalExecutionReady,
  buildPythonEnv,
  doctor,
  getManagedPythonPath,
  getManagedVenvDir,
  isAppleSilicon,
  resolvePython,
  setupRuntime,
} from "./runtime.mjs";

export {
  PACKAGE_NAME,
  PACKAGE_ROOT,
  VERSION,
  doctor,
  getManagedPythonPath,
  getManagedVenvDir,
  isAppleSilicon,
  resolvePython,
  setupRuntime,
};

function buildHeaders(apiKey, extra = {}) {
  const headers = { "Content-Type": "application/json", ...extra };
  if (apiKey) {
    headers.Authorization = `Bearer ${apiKey}`;
  }
  return headers;
}

async function* parseSseJsonStream(response) {
  if (!response.body) {
    throw new Error("Server returned an empty response body for SSE stream");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let nlIdx;
      while ((nlIdx = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, nlIdx).replace(/\r$/, "");
        buffer = buffer.slice(nlIdx + 1);
        if (!line || !line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        if (payload === "[DONE]") return;
        yield JSON.parse(payload);
      }
    }
    const tail = buffer.trim();
    if (tail.startsWith("data:")) {
      const payload = tail.slice(5).trim();
      if (payload && payload !== "[DONE]") {
        yield JSON.parse(payload);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

async function fetchJsonOrThrow(url, init) {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = "";
    try {
      detail = await res.text();
    } catch {
      detail = res.statusText;
    }
    throw new Error(`HTTP ${res.status} from ${url}: ${detail}`);
  }
  return res.json();
}

/**
 * Create a zero-dependency OpenAI-compatible client targeting a running
 * xLSTM-Metal HTTP/SSE server (`serve.py` / `xlstm-metal serve`).
 */
export function createClient(options = {}) {
  const rawBase = (options.baseUrl || "http://127.0.0.1:8080").replace(/\/+$/, "");
  const rootUrl = rawBase.endsWith("/v1") ? rawBase.slice(0, -3) : rawBase;
  const apiBase = `${rootUrl}/v1`;
  const defaultModel = options.model;
  const apiKey = options.apiKey;

  return {
    baseUrl: rootUrl,
    apiBase,

    async health(signal) {
      return fetchJsonOrThrow(`${rootUrl}/health`, {
        method: "GET",
        headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
        signal,
      });
    },

    async listModels(signal) {
      return fetchJsonOrThrow(`${apiBase}/models`, {
        method: "GET",
        headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
        signal,
      });
    },

    async chatCompletion(params, signal) {
      const body = {
        ...params,
        model: params.model ?? defaultModel,
        stream: false,
      };
      return fetchJsonOrThrow(`${apiBase}/chat/completions`, {
        method: "POST",
        headers: buildHeaders(apiKey),
        body: JSON.stringify(body),
        signal,
      });
    },

    async *streamChatCompletion(params, signal) {
      const body = {
        ...params,
        model: params.model ?? defaultModel,
        stream: true,
      };
      const res = await fetch(`${apiBase}/chat/completions`, {
        method: "POST",
        headers: buildHeaders(apiKey, { Accept: "text/event-stream" }),
        body: JSON.stringify(body),
        signal,
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => res.statusText);
        throw new Error(`HTTP ${res.status} from ${apiBase}/chat/completions: ${detail}`);
      }
      yield* parseSseJsonStream(res);
    },

    async completion(params, signal) {
      const body = {
        ...params,
        model: params.model ?? defaultModel,
        stream: false,
      };
      return fetchJsonOrThrow(`${apiBase}/completions`, {
        method: "POST",
        headers: buildHeaders(apiKey),
        body: JSON.stringify(body),
        signal,
      });
    },

    async *streamCompletion(params, signal) {
      const body = {
        ...params,
        model: params.model ?? defaultModel,
        stream: true,
      };
      const res = await fetch(`${apiBase}/completions`, {
        method: "POST",
        headers: buildHeaders(apiKey, { Accept: "text/event-stream" }),
        body: JSON.stringify(body),
        signal,
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => res.statusText);
        throw new Error(`HTTP ${res.status} from ${apiBase}/completions: ${detail}`);
      }
      yield* parseSseJsonStream(res);
    },
  };
}

/**
 * Spawn the bundled `serve.py` OpenAI-compatible server on Apple Silicon and
 * resolve once it is listening and `/health` responds HTTP 200.
 */
export async function startServer(options) {
  if (!options || !options.model) {
    throw new Error("startServer(options) requires `options.model` (local checkpoint directory)");
  }

  const resolved = resolvePython({ python: options.python });
  assertLocalExecutionReady(resolved);

  const host = options.host ?? "127.0.0.1";
  const port = options.port ?? 0;
  const serveScript = path.join(PACKAGE_ROOT, "serve.py");
  const args = [serveScript, "--model", String(options.model), "--host", host, "--port", String(port)];

  if (options.modelId) args.push("--model-id", String(options.modelId));
  if (options.chatTemplate) args.push("--chat-template", String(options.chatTemplate));
  if (options.prefetch) args.push("--prefetch", String(options.prefetch));
  if (options.loadWorkers != null) args.push("--load-workers", String(options.loadWorkers));
  if (options.maxTokens != null) args.push("--max-tokens", String(options.maxTokens));
  if (options.maxTokensCap != null) args.push("--max-tokens-cap", String(options.maxTokensCap));
  if (options.repetitionPenalty != null) {
    args.push("--repetition-penalty", String(options.repetitionPenalty));
  }
  if (Array.isArray(options.stop)) {
    for (const s of options.stop) args.push("--stop", String(s));
  }
  if (Array.isArray(options.stopTokenIds) && options.stopTokenIds.length > 0) {
    args.push("--stop-token-ids", ...options.stopTokenIds.map(String));
  }
  if (options.cacheSessions != null) args.push("--cache-sessions", String(options.cacheSessions));
  if (options.corsOrigin) args.push("--cors-origin", String(options.corsOrigin));
  if (options.logLevel) args.push("--log-level", String(options.logLevel));

  const child = spawn(resolved.python, args, {
    env: buildPythonEnv(options.env),
    stdio: ["ignore", "pipe", "pipe"],
  });

  const timeoutMs = options.timeoutMs ?? 120000;
  let stdoutLog = "";
  let stderrLog = "";

  const baseUrl = await new Promise((resolveReady, rejectReady) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill("SIGTERM");
      rejectReady(
        new Error(
          `Timed out waiting ${timeoutMs}ms for xLSTM-Metal server to start.\nSTDOUT:\n${stdoutLog}\nSTDERR:\n${stderrLog}`,
        ),
      );
    }, timeoutMs);

    const onStdout = (chunk) => {
      const text = chunk.toString("utf8");
      stdoutLog += text;
      if (options.onLog) options.onLog(text);
      const match = stdoutLog.match(/listening on (http:\/\/[^\s]+)/);
      if (match && !settled) {
        settled = true;
        clearTimeout(timer);
        resolveReady(match[1]);
      }
    };

    const onStderr = (chunk) => {
      const text = chunk.toString("utf8");
      stderrLog += text;
      if (options.onLog) options.onLog(text);
    };

    child.stdout.on("data", onStdout);
    child.stderr.on("data", onStderr);
    child.once("error", (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      rejectReady(err);
    });
    child.once("exit", (code, sig) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      rejectReady(
        new Error(
          `xLSTM-Metal server exited early (code=${code}, signal=${sig}).\nSTDOUT:\n${stdoutLog}\nSTDERR:\n${stderrLog}`,
        ),
      );
    });
  });

  const client = createClient({
    baseUrl,
    model: options.modelId || path.basename(String(options.model)),
  });

  // Verify /health responds cleanly before handing handle to caller
  const deadline = Date.now() + 10000;
  while (Date.now() < deadline) {
    try {
      await client.health();
      break;
    } catch {
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  let closed = false;
  const close = () =>
    new Promise((resolveClose) => {
      if (closed || child.exitCode !== null || child.signalCode !== null) {
        closed = true;
        resolveClose();
        return;
      }
      closed = true;
      const forceKill = setTimeout(() => {
        try {
          child.kill("SIGKILL");
        } catch {
          // ignore
        }
      }, 5000);
      child.once("exit", () => {
        clearTimeout(forceKill);
        resolveClose();
      });
      try {
        child.kill("SIGTERM");
      } catch {
        clearTimeout(forceKill);
        resolveClose();
      }
    });

  return {
    baseUrl,
    apiBase: client.apiBase,
    process: child,
    client,
    close,
  };
}

/**
 * Run a one-shot generation through the bundled `generate.py` CLI and return stdout.
 */
export async function generate(options) {
  if (!options || !options.model) {
    throw new Error("generate(options) requires `options.model`");
  }
  const resolved = resolvePython({ python: options.python });
  assertLocalExecutionReady(resolved);

  const generateScript = path.join(PACKAGE_ROOT, "generate.py");
  const args = [generateScript, "--model", String(options.model)];
  if (options.info) {
    args.push("--info");
  } else {
    if (options.prompt == null) {
      throw new Error("generate(options) requires `options.prompt` unless `options.info` is true");
    }
    args.push("--prompt", String(options.prompt));
  }
  if (options.maxTokens != null) args.push("--max-tokens", String(options.maxTokens));
  if (options.temperature != null) args.push("--temperature", String(options.temperature));
  if (options.topK != null) args.push("--top-k", String(options.topK));
  if (options.topP != null) args.push("--top-p", String(options.topP));
  if (options.repetitionPenalty != null) {
    args.push("--repetition-penalty", String(options.repetitionPenalty));
  }
  if (Array.isArray(options.stopTokenIds) && options.stopTokenIds.length > 0) {
    args.push("--stop-token-ids", ...options.stopTokenIds.map(String));
  }
  if (options.prefetch) args.push("--prefetch", String(options.prefetch));
  if (options.loadWorkers != null) args.push("--load-workers", String(options.loadWorkers));
  if (options.stream) args.push("--stream");

  return new Promise((resolve, reject) => {
    const child = spawn(resolved.python, args, {
      env: buildPythonEnv(options.env),
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      const s = chunk.toString("utf8");
      stdout += s;
      if (options.onStdout) options.onStdout(s);
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve(stdout);
      else reject(new Error(`generate.py exited with code ${code}:\n${stderr || stdout}`));
    });
  });
}
