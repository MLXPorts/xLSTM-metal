import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const PACKAGE_ROOT = path.resolve(__dirname, "..");

const pkgJson = JSON.parse(
  fs.readFileSync(path.join(PACKAGE_ROOT, "package.json"), "utf8"),
);
export const VERSION = pkgJson.version;
export const PACKAGE_NAME = pkgJson.name;

export const CORE_PYTHON_DEPS = [
  "mlx>=0.20.0",
  "numpy>=1.24.0",
  "tokenizers>=0.19.0",
  "jinja2>=3.1.0",
  "huggingface_hub>=0.24.0",
];

export const OPTIONAL_TORCH_DEPS = ["torch>=2.0.0", "transformers>=4.48.0"];

export function isAppleSilicon() {
  return process.platform === "darwin" && process.arch === "arm64";
}

export function getManagedVenvDir() {
  const baseCache =
    process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return path.join(baseCache, "xlstm-metal", "venv");
}

export function getManagedPythonPath() {
  return path.join(getManagedVenvDir(), "bin", "python");
}

function isExecutable(filePath) {
  try {
    fs.accessSync(filePath, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function whichBinary(name) {
  const res = spawnSync(process.platform === "win32" ? "where" : "which", [name], {
    encoding: "utf8",
  });
  if (res.status !== 0 || !res.stdout) return null;
  const first = res.stdout.trim().split(/\r?\n/)[0];
  return first || null;
}

function probePython(pythonPath) {
  const probeScript = [
    "import json, sys",
    "info = {'python': sys.executable, 'version': sys.version.split()[0], 'mlx': None, 'numpy': False, 'tokenizers': False, 'jinja2': False}",
    "try:",
    "  import mlx.core as mx",
    "  info['mlx'] = getattr(mx, '__version__', 'installed')",
    "except Exception:",
    "  pass",
    "for mod in ('numpy', 'tokenizers', 'jinja2'):",
    "  try:",
    "    __import__(mod)",
    "    info[mod] = True",
    "  except Exception:",
    "    pass",
    "print(json.dumps(info))",
  ].join("\n");

  const res = spawnSync(pythonPath, ["-c", probeScript], {
    encoding: "utf8",
    timeout: 15000,
  });
  if (res.status !== 0 || !res.stdout) return null;
  try {
    return JSON.parse(res.stdout.trim());
  } catch {
    return null;
  }
}

function hasCoreDeps(probe) {
  return Boolean(probe && probe.mlx && probe.numpy && probe.tokenizers);
}

/**
 * Resolve the best Python executable for running xLSTM-Metal.
 *
 * Resolution order:
 * 1. Explicit `options.python` or `XLSTM_METAL_PYTHON`
 * 2. Managed venv created by `xlstm-metal setup`
 * 3. Active `VIRTUAL_ENV` or `CONDA_PREFIX`
 * 4. `python3` / `python` on PATH
 *
 * Prefers the first candidate that already has `mlx`, `numpy`, and `tokenizers`
 * installed; otherwise returns the first runnable Python binary.
 */
export function resolvePython(options = {}) {
  const explicit = options.python || process.env.XLSTM_METAL_PYTHON;
  if (explicit) {
    const probe = probePython(explicit);
    if (!probe) {
      throw new Error(`Configured Python interpreter is not runnable: ${explicit}`);
    }
    return { python: explicit, probe, ready: hasCoreDeps(probe) };
  }

  const candidates = [];
  const managed = getManagedPythonPath();
  if (isExecutable(managed)) candidates.push(managed);

  if (process.env.VIRTUAL_ENV) {
    const venvPy = path.join(process.env.VIRTUAL_ENV, "bin", "python");
    if (isExecutable(venvPy)) candidates.push(venvPy);
  }
  if (process.env.CONDA_PREFIX) {
    const condaPy = path.join(process.env.CONDA_PREFIX, "bin", "python");
    if (isExecutable(condaPy)) candidates.push(condaPy);
  }

  for (const name of ["python3", "python"]) {
    const found = whichBinary(name);
    if (found && !candidates.includes(found)) candidates.push(found);
  }

  let firstRunnable = null;
  for (const candidate of candidates) {
    const probe = probePython(candidate);
    if (!probe) continue;
    if (hasCoreDeps(probe)) {
      return { python: candidate, probe, ready: true };
    }
    if (!firstRunnable) {
      firstRunnable = { python: candidate, probe, ready: false };
    }
  }

  if (firstRunnable) return firstRunnable;
  throw new Error(
    "No runnable python3 interpreter found on PATH. Install Python 3.9+ and run `xlstm-metal setup`.",
  );
}

export function buildPythonEnv(extraEnv = {}) {
  const existing = process.env.PYTHONPATH || "";
  const pyPath = existing
    ? `${PACKAGE_ROOT}${path.delimiter}${existing}`
    : PACKAGE_ROOT;
  return {
    ...process.env,
    PYTHONPATH: pyPath,
    PYTHONUNBUFFERED: "1",
    ...extraEnv,
  };
}

export function assertLocalExecutionReady(resolved) {
  if (!isAppleSilicon()) {
    throw new Error(
      `Local MLX/Metal execution requires Apple Silicon (macOS arm64); detected ${process.platform}/${process.arch}. ` +
        `Use createClient({ baseUrl }) to connect to a remote Apple Silicon xlstm-metal server.`,
    );
  }
  if (!resolved.ready) {
    const missing = [];
    if (!resolved.probe?.mlx) missing.push("mlx");
    if (!resolved.probe?.numpy) missing.push("numpy");
    if (!resolved.probe?.tokenizers) missing.push("tokenizers");
    throw new Error(
      `Python interpreter (${resolved.python}) is missing required packages: ${missing.join(", ")}. ` +
        `Run \`xlstm-metal setup\` or set XLSTM_METAL_PYTHON to an environment with MLX installed.`,
    );
  }
}

export function doctor(options = {}) {
  let resolved = null;
  let error = null;
  try {
    resolved = resolvePython(options);
  } catch (err) {
    error = err instanceof Error ? err.message : String(err);
  }
  const uvPath = whichBinary("uv");
  const managedVenvPath = getManagedVenvDir();
  return {
    package: PACKAGE_NAME,
    version: VERSION,
    packageRoot: PACKAGE_ROOT,
    platform: process.platform,
    arch: process.arch,
    appleSilicon: isAppleSilicon(),
    uvAvailable: Boolean(uvPath),
    uvPath,
    managedVenvPath,
    managedVenvExists: isExecutable(getManagedPythonPath()),
    python: resolved?.python || null,
    pythonVersion: resolved?.probe?.version || null,
    mlxVersion: resolved?.probe?.mlx || null,
    numpyAvailable: Boolean(resolved?.probe?.numpy),
    tokenizersAvailable: Boolean(resolved?.probe?.tokenizers),
    jinja2Available: Boolean(resolved?.probe?.jinja2),
    ready: Boolean(isAppleSilicon() && resolved?.ready),
    error,
  };
}

function runCommand(cmd, args, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      stdio: options.stdio ?? "inherit",
      env: options.env ?? process.env,
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`Command failed (${code}): ${cmd} ${args.join(" ")}`));
    });
  });
}

/**
 * Create/update the managed Python virtual environment for xLSTM-Metal under
 * `~/.cache/xlstm-metal/venv` using `uv` when available or `python3 -m venv`.
 */
export async function setupRuntime(options = {}) {
  if (!isAppleSilicon() && !options.force) {
    throw new Error(
      `xlstm-metal setup installs Apple Silicon MLX wheels and requires macOS arm64 (detected ${process.platform}/${process.arch}).`,
    );
  }

  const venvDir = options.venvDir || getManagedVenvDir();
  const venvPython = path.join(venvDir, "bin", "python");
  const deps = [...CORE_PYTHON_DEPS];
  if (options.withTorch) {
    deps.push(...OPTIONAL_TORCH_DEPS);
  }

  fs.mkdirSync(path.dirname(venvDir), { recursive: true });
  const uvPath = options.usePip ? null : whichBinary("uv");

  if (uvPath) {
    const venvArgs = ["venv", venvDir];
    if (options.python) venvArgs.push("--python", options.python);
    await runCommand(uvPath, venvArgs, { stdio: options.stdio ?? "inherit" });
    await runCommand(
      uvPath,
      ["pip", "install", "--python", venvPython, ...deps],
      { stdio: options.stdio ?? "inherit" },
    );
  } else {
    const basePython = options.python || whichBinary("python3") || whichBinary("python");
    if (!basePython) {
      throw new Error("No python3 interpreter found on PATH to create virtual environment.");
    }
    await runCommand(basePython, ["-m", "venv", venvDir], {
      stdio: options.stdio ?? "inherit",
    });
    await runCommand(
      venvPython,
      ["-m", "pip", "install", "--upgrade", "pip", ...deps],
      { stdio: options.stdio ?? "inherit" },
    );
  }

  return doctor({ python: venvPython });
}
