import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import test from "node:test";

import {
  PACKAGE_NAME,
  PACKAGE_ROOT,
  VERSION,
  createClient,
  doctor,
  generate,
  startServer,
} from "../js/index.mjs";

const CLI_PATH = path.join(PACKAGE_ROOT, "bin", "xlstm-metal.js");

test("package.json and pyproject.toml metadata and version match", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(PACKAGE_ROOT, "package.json"), "utf8"));
  const pyproject = fs.readFileSync(path.join(PACKAGE_ROOT, "pyproject.toml"), "utf8");
  const match = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
  assert.ok(match, "pyproject.toml must declare version");
  assert.equal(pkg.name, "@thesolaceproject/xlstm-metal");
  assert.equal(PACKAGE_NAME, pkg.name);
  assert.equal(VERSION, pkg.version);
  assert.equal(pkg.version, match[1]);
  assert.equal(pkg.publishConfig?.access, "public");
  assert.ok(fs.existsSync(CLI_PATH), "CLI entrypoint must exist");
});

test("npm pack --dry-run includes runtime files and excludes secrets/weights/caches", () => {
  const raw = execFileSync("npm", ["pack", "--dry-run", "--json"], {
    cwd: PACKAGE_ROOT,
    encoding: "utf8",
  });
  const [pack] = JSON.parse(raw);
  const paths = pack.files.map((f) => f.path);

  for (const required of [
    "bin/xlstm-metal.js",
    "js/index.mjs",
    "js/index.d.ts",
    "js/runtime.mjs",
    "generate.py",
    "serve.py",
    "pyproject.toml",
    "xlstm_metal/mlx_jit/server.py",
    "xlstm_metal/mlx_jit/blocks/rms_norm/rmsnorm.py",
    "xlstm_metal/mlx_jit/utils/safetensors_mmap.py",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
  ]) {
    assert.ok(paths.includes(required), `Missing required tarball file: ${required}`);
  }

  for (const filePath of paths) {
    assert.ok(!/(^|\/)\.env($|\.)/.test(filePath), `Secret file leaked: ${filePath}`);
    assert.ok(!filePath.includes("xlstm_7b_model"), `Weights leaked: ${filePath}`);
    assert.ok(!filePath.includes("__pycache__"), `Cache leaked: ${filePath}`);
    assert.ok(!filePath.endsWith(".pyc"), `Bytecode leaked: ${filePath}`);
    assert.ok(!/(^|\/)tests\//.test(filePath), `Tests leaked: ${filePath}`);
  }
});

test("CLI --help, --version, and doctor --json execute cleanly", () => {
  const help = execFileSync(process.execPath, [CLI_PATH, "--help"], {
    encoding: "utf8",
  });
  assert.match(help, /@thesolaceproject\/xlstm-metal/);
  assert.match(help, /serve \[args\.\.\.\]/);
  assert.match(help, /generate \[args\.\.\.\]/);

  const ver = execFileSync(process.execPath, [CLI_PATH, "--version"], {
    encoding: "utf8",
  }).trim();
  assert.equal(ver, `${PACKAGE_NAME} v${VERSION}`);

  const report = doctor();
  assert.equal(report.package, PACKAGE_NAME);
  assert.equal(report.version, VERSION);
  assert.equal(report.packageRoot, PACKAGE_ROOT);
});

test("createClient handles /health, /v1/models, chat/completions, and SSE streaming", async () => {
  const srv = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const bodyStr = Buffer.concat(chunks).toString("utf8");
      const body = bodyStr ? JSON.parse(bodyStr) : {};
      if (req.url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ status: "ok", model: "xlstm_test" }));
        return;
      }
      if (req.url === "/v1/models") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            object: "list",
            data: [{ id: "xlstm_test", object: "model", created: 1, owned_by: "xlstm-metal" }],
          }),
        );
        return;
      }
      if (req.url === "/v1/chat/completions" && body.stream) {
        res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8" });
        res.write(
          `data: ${JSON.stringify({
            id: "chatcmpl-1",
            object: "chat.completion.chunk",
            created: 1,
            model: body.model,
            choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
          })}\n\n`,
        );
        res.write(
          `data: ${JSON.stringify({
            id: "chatcmpl-1",
            object: "chat.completion.chunk",
            created: 1,
            model: body.model,
            choices: [{ index: 0, delta: { content: "Paris." }, finish_reason: null }],
          })}\n\n`,
        );
        res.write(
          `data: ${JSON.stringify({
            id: "chatcmpl-1",
            object: "chat.completion.chunk",
            created: 1,
            model: body.model,
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
          })}\n\n`,
        );
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }
      if (req.url === "/v1/chat/completions") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "chatcmpl-2",
            object: "chat.completion",
            created: 1,
            model: body.model,
            choices: [
              { index: 0, message: { role: "assistant", content: "Hello!" }, finish_reason: "stop" },
            ],
            usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
          }),
        );
        return;
      }
      if (req.url === "/v1/completions") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "cmpl-1",
            object: "text_completion",
            created: 1,
            model: body.model,
            choices: [{ index: 0, text: " world", finish_reason: "stop" }],
            usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end("not found");
    });
  });

  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const { port } = srv.address();
  const client = createClient({ baseUrl: `http://127.0.0.1:${port}`, model: "xlstm_test" });

  try {
    const h = await client.health();
    assert.equal(h.status, "ok");

    const models = await client.listModels();
    assert.equal(models.data[0].id, "xlstm_test");

    const chat = await client.chatCompletion({
      messages: [{ role: "user", content: "Hi" }],
    });
    assert.equal(chat.choices[0].message.content, "Hello!");

    const comp = await client.completion({ prompt: "Hello" });
    assert.equal(comp.choices[0].text, " world");

    let streamed = "";
    let finish = null;
    for await (const evt of client.streamChatCompletion({
      messages: [{ role: "user", content: "Capital of France?" }],
    })) {
      if (evt.choices[0]?.delta?.content) streamed += evt.choices[0].delta.content;
      if (evt.choices[0]?.finish_reason) finish = evt.choices[0].finish_reason;
    }
    assert.equal(streamed, "Paris.");
    assert.equal(finish, "stop");
  } finally {
    await new Promise((r) => srv.close(r));
  }
});

test("Apple Silicon live CLI info & startServer integration (skipped if MLX or model absent)", async (t) => {
  const rep = doctor();
  const modelDir = path.join(PACKAGE_ROOT, "xlstm_7b_model");
  if (!rep.ready || !fs.existsSync(path.join(modelDir, "config.json"))) {
    t.skip("Apple Silicon MLX runtime or local xlstm_7b_model checkpoint not present");
    return;
  }

  // Header-only --info through Node SDK wrapper
  const infoOut = await generate({ model: modelDir, info: true });
  assert.match(infoOut, /Stop tokens \(EOG\): \[0, 2\]/);

  // Real OpenAI server lifecycle via Node startServer() on ephemeral port 0
  const handle = await startServer({
    model: modelDir,
    port: 0,
    prefetch: "background",
    maxTokensCap: 32,
  });
  try {
    const models = await handle.client.listModels();
    assert.equal(models.data[0].id, "xlstm_7b_model");

    const comp = await handle.client.completion({
      prompt: "Congratulations on your graduation",
      max_tokens: 32,
      temperature: 0.0,
    });
    assert.equal(comp.choices[0].text, " from high school!");
    assert.equal(comp.choices[0].finish_reason, "stop");

    let streamed = "";
    for await (const chunk of handle.client.streamChatCompletion({
      messages: [{ role: "user", content: "What is the capital of France?" }],
      max_tokens: 24,
      temperature: 0.0,
    })) {
      if (chunk.choices[0]?.delta?.content) streamed += chunk.choices[0].delta.content;
    }
    assert.match(streamed, /Paris/);
    assert.ok(!streamed.startsWith(" "), `Unexpected leading space: ${JSON.stringify(streamed)}`);
  } finally {
    await handle.close();
  }
});
