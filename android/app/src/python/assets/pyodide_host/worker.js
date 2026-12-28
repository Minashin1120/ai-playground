import { loadPyodide } from "https://pyodide.app.local/pyodide/pyodide.mjs";

const PYODIDE_BASE = "https://pyodide.app.local/pyodide/";
const MAX_OUTPUT_IMAGES = 8;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_TOTAL_IMAGE_BYTES = 16 * 1024 * 1024;

let pyodidePromise = null;

async function getPyodide() {
  if (!pyodidePromise) {
    pyodidePromise = loadPyodide({
      indexURL: PYODIDE_BASE,
      fullStdLib: false,
      env: {
        HOME: "/work",
        MPLBACKEND: "Agg",
        MPLCONFIGDIR: "/tmp/mpl",
        PYTHONIOENCODING: "utf-8",
        PYTHONDONTWRITEBYTECODE: "1",
      },
    }).then((py) => {
      try { py.FS.mkdirTree("/work"); } catch (_) {}
      try { py.FS.mkdirTree("/tmp/mpl"); } catch (_) {}
      return py;
    });
  }
  return pyodidePromise;
}

function base64ToBytes(b64) {
  const binary = atob(b64);
  const len = binary.length;
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = binary.charCodeAt(i);
  return out;
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function clearDirectory(FS, dir) {
  let entries = [];
  try { entries = FS.readdir(dir); } catch (_) { return; }
  for (const name of entries) {
    if (name === "." || name === "..") continue;
    const full = dir + "/" + name;
    try {
      const stat = FS.lstat(full);
      if (FS.isDir(stat.mode)) {
        clearDirectory(FS, full);
        FS.rmdir(full);
      } else {
        FS.unlink(full);
      }
    } catch (_) {}
  }
}

function isExportableImage(name) {
  const lower = name.toLowerCase();
  if (lower.startsWith("input_")) return false;
  return (
    lower.endsWith(".png") ||
    lower.endsWith(".jpg") ||
    lower.endsWith(".jpeg") ||
    lower.endsWith(".webp") ||
    lower.endsWith(".svg")
  );
}

const RUNNER_PY = `
import io
import os
import sys
import traceback

def _ai_playground_run(user_code):
    os.makedirs('/work', exist_ok=True)
    os.chdir('/work')
    buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = buf
    sys.stderr = buf
    ns = {'__name__': '__main__', '__file__': '/work/code.py'}
    try:
        compiled = compile(user_code, '/work/code.py', 'exec')
        exec(compiled, ns, ns)
    except SystemExit as exc:
        code = exc.code
        if code not in (None, 0):
            print(f'SystemExit: {code}')
    except BaseException:
        traceback.print_exc()
    finally:
        # Flush any open matplotlib figures that the model showed without calling savefig.
        if 'matplotlib.pyplot' in sys.modules:
            try:
                plt = sys.modules['matplotlib.pyplot']
                fignums = list(plt.get_fignums())
                existing = {
                    f for f in os.listdir('/work')
                    if not f.startswith('input_') and f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.svg'))
                }
                if fignums and not existing:
                    for idx, num in enumerate(fignums[:8], 1):
                        fig = plt.figure(num)
                        fig.savefig(f'/work/figure_{idx}.png', dpi=150, bbox_inches='tight')
                plt.close('all')
            except Exception:
                pass
        sys.stdout = old_out
        sys.stderr = old_err
    return buf.getvalue()
`;

let runnerInitialized = false;

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type !== "run") return;
  const id = msg.id;
  const code = String(msg.code || "");
  const images = Array.isArray(msg.images) ? msg.images : [];

  try {
    const py = await getPyodide();
    const FS = py.FS;
    try { FS.mkdirTree("/work"); } catch (_) {}
    clearDirectory(FS, "/work");

    for (const img of images) {
      if (!img || !img.name || !img.base64) continue;
      const safeName = String(img.name).replace(/[^A-Za-z0-9._-]/g, "_");
      if (!safeName) continue;
      FS.writeFile("/work/" + safeName, base64ToBytes(img.base64));
    }

    // Load only bundled offline packages referenced by imports; never fetch over the network.
    try {
      await py.loadPackagesFromImports(code, {
        messageCallback: () => {},
        errorCallback: () => {},
      });
    } catch (_) {
      // Missing/unbundled imports will surface normally as ModuleNotFoundError in Python.
    }

    if (!runnerInitialized) {
      py.runPython(RUNNER_PY);
      runnerInitialized = true;
    }

    py.globals.set("_ai_playground_user_code", code);
    let output = "";
    try {
      output = String(py.runPython("_ai_playground_run(_ai_playground_user_code)") || "");
    } finally {
      py.globals.delete("_ai_playground_user_code");
    }

    const exported = [];
    let totalBytes = 0;
    let names = [];
    try { names = FS.readdir("/work").sort(); } catch (_) {}
    for (const name of names) {
      if (exported.length >= MAX_OUTPUT_IMAGES || totalBytes >= MAX_TOTAL_IMAGE_BYTES) break;
      if (!isExportableImage(name)) continue;
      const full = "/work/" + name;
      try {
        const stat = FS.lstat(full);
        if (!FS.isFile(stat.mode)) continue;
        if (stat.size <= 0 || stat.size > Math.min(MAX_IMAGE_BYTES, MAX_TOTAL_IMAGE_BYTES - totalBytes)) continue;
        const data = FS.readFile(full);
        exported.push({ name, base64: bytesToBase64(data) });
        totalBytes += data.length;
      } catch (_) {}
    }

    clearDirectory(FS, "/work");
    self.postMessage({
      type: "result",
      id,
      payload: {
        output: output.trim() ? output : "Success (No output)",
        images: exported,
      },
    });
  } catch (err) {
    self.postMessage({
      type: "result",
      id,
      payload: {
        output: "Error: " + (err && err.message ? err.message : String(err)),
        images: [],
      },
    });
  }
};
