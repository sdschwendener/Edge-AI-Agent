
import subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen

models_dir = Path(__file__).resolve().parent / "models"
cmd_4b = [sys.executable, "-m", "llama_cpp.server", "--model", "Qwen35-4BQ5.gguf", "--model_alias", "qwen3.5-4b", "--port", "1234", "--n_gpu_layers", "-1", "--n_ctx", "8192"]
cmd_9b = [sys.executable, "-m", "llama_cpp.server", "--model", "Qwen35-9BQ6.gguf", "--model_alias", "qwen3.5-9b", "--port", "1235", "--n_gpu_layers", "-1", "--n_ctx", "8192"]

procs = []
try:
    procs.append(subprocess.Popen(cmd_4b, cwd=models_dir))
    procs.append(subprocess.Popen(cmd_9b, cwd=models_dir))

    deadline = time.monotonic() + 120
    for port in (1234, 1235):
        while all(p.poll() is None for p in procs):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Server on port {port} did not become ready within 120s")
            try:
                with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1):
                    break
            except OSError:
                time.sleep(0.5)

    if all(p.poll() is None for p in procs):
        print("Both servers ready on ports 1234 and 1235. Press Ctrl+C to stop.")
    while True:
        for i, p in enumerate(procs):
            code = p.poll()
            if code is not None:
                raise RuntimeError(f"Server #{i + 1} exited early with code {code}")
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping servers...")
finally:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
