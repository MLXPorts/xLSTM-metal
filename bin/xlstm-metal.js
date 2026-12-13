#!/usr/bin/env node
import { spawn } from "node:child_process";
import path from "node:path";

import {
  PACKAGE_NAME,
  PACKAGE_ROOT,
  VERSION,
  assertLocalExecutionReady,
  buildPythonEnv,
  doctor,
  resolvePython,
  setupRuntime,
} from "../js/runtime.mjs";

function printHelp() {
  console.log(`${PACKAGE_NAME} v${VERSION} — High-performance xLSTM for Apple Silicon (MLX + Metal)

Usage:
  xlstm-metal <command> [options]

Commands:
  serve [args...]      Start the OpenAI-compatible HTTP/SSE API server (wraps serve.py)
  generate [args...]   Run text generation or interactive CLI (wraps generate.py)
  info [args...]       Inspect checkpoint architecture & EOG tokens (wraps generate.py --info)
  setup [--with-torch] Install MLX/Python runtime dependencies into ~/.cache/xlstm-metal/venv
  doctor [--json]      Check Apple Silicon, Python, MLX, and tokenizer readiness

Examples:
  xlstm-metal setup
  xlstm-metal doctor
  xlstm-metal info --model ./xlstm_7b_model
  xlstm-metal generate --model ./xlstm_7b_model --prompt "The capital of France is" --stream
  xlstm-metal serve --model ./xlstm_7b_model --port 8080 --max-tokens-cap 512 --repetition-penalty 1.15

Environment:
  XLSTM_METAL_PYTHON   Explicit path to a Python interpreter with mlx/tokenizers installed
`);
}

function forwardToPython(scriptName, scriptArgs) {
  const wantsHelpOnly = scriptArgs.includes("--help") || scriptArgs.includes("-h");
  const resolved = resolvePython();
  if (!wantsHelpOnly) {
    assertLocalExecutionReady(resolved);
  }
  const scriptPath = path.join(PACKAGE_ROOT, scriptName);
  const child = spawn(resolved.python, [scriptPath, ...scriptArgs], {
    env: buildPythonEnv(),
    stdio: "inherit",
  });

  const forwardSignal = (sig) => {
    try {
      child.kill(sig);
    } catch {
      // ignore if already exited
    }
  };
  process.on("SIGINT", forwardSignal);
  process.on("SIGTERM", forwardSignal);

  child.on("error", (err) => {
    console.error(`Failed to launch ${scriptName}:`, err.message);
    process.exit(1);
  });
  child.on("close", (code, signal) => {
    process.off("SIGINT", forwardSignal);
    process.off("SIGTERM", forwardSignal);
    if (signal) {
      process.kill(process.pid, signal);
    } else {
      process.exit(code ?? 0);
    }
  });
}

async function main() {
  const argv = process.argv.slice(2);
  const cmd = argv[0];
  const rest = argv.slice(1);

  if (!cmd || cmd === "-h" || cmd === "--help" || cmd === "help") {
    printHelp();
    return;
  }
  if (cmd === "-v" || cmd === "--version" || cmd === "version") {
    console.log(`${PACKAGE_NAME} v${VERSION}`);
    return;
  }

  if (cmd === "doctor") {
    const report = doctor();
    if (rest.includes("--json")) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(`${report.package} v${report.version}`);
      console.log(`  Platform:      ${report.platform}/${report.arch} (Apple Silicon: ${report.appleSilicon ? "yes" : "no"})`);
      console.log(`  Package root:  ${report.packageRoot}`);
      console.log(`  Python:        ${report.python || "not found"}${report.pythonVersion ? ` (${report.pythonVersion})` : ""}`);
      console.log(`  MLX:           ${report.mlxVersion || "missing"}`);
      console.log(`  NumPy:         ${report.numpyAvailable ? "ok" : "missing"}`);
      console.log(`  Tokenizers:    ${report.tokenizersAvailable ? "ok" : "missing"}`);
      console.log(`  Jinja2:        ${report.jinja2Available ? "ok" : "missing (optional unless checkpoint uses chat_template)"}`);
      console.log(`  uv:            ${report.uvAvailable ? report.uvPath : "not found (will use python3 -m venv)"}`);
      console.log(`  Managed venv:  ${report.managedVenvPath} (${report.managedVenvExists ? "present" : "not created"})`);
      console.log(`  Ready:         ${report.ready ? "YES" : "NO — run `xlstm-metal setup`"}`);
      if (report.error) console.log(`  Error:         ${report.error}`);
    }
    process.exitCode = report.ready ? 0 : 1;
    return;
  }

  if (cmd === "setup") {
    const withTorch = rest.includes("--with-torch");
    const usePip = rest.includes("--pip");
    const report = await setupRuntime({ withTorch, usePip });
    console.log(`\nSetup complete: ${report.python} (MLX ${report.mlxVersion})`);
    if (!report.ready) {
      process.exitCode = 1;
    }
    return;
  }

  if (cmd === "serve") {
    forwardToPython("serve.py", rest);
    return;
  }

  if (cmd === "generate") {
    forwardToPython("generate.py", rest);
    return;
  }

  if (cmd === "info") {
    const args = rest.includes("--info") ? rest : ["--info", ...rest];
    forwardToPython("generate.py", args);
    return;
  }

  console.error(`Unknown command: ${cmd}\n`);
  printHelp();
  process.exit(2);
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
