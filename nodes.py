"""ComfyUI node managing a local llama.cpp server for text + image prompts."""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

import torch
import numpy as np
from PIL import Image

if os.name == "nt":
    os.system("")  # enables ANSI colour codes in the Windows console

_USE_COLOR = "NO_COLOR" not in os.environ
GREEN = "\033[92m" if _USE_COLOR else ""
TEAL = "\033[38;5;37m" if _USE_COLOR else ""
RESET = "\033[0m" if _USE_COLOR else ""


def _sec(value):
    return f"{GREEN}{value:.1f}s{RESET}"


def _tps(value):
    return f"{TEAL}{value:.1f} t/s{RESET}"


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
LOG_DIR = ROOT / "logs"
MAX_LOG_BYTES = 5 * 1024 * 1024  # the server log is rotated once it grows past this size
# <ComfyUI>/custom_nodes/<this node>/nodes.py  ->  <ComfyUI>/models/LLM
DEFAULT_CONFIG = {
    "model_directories": [
        {"label": "ComfyUI", "path": str(ROOT.parent.parent / "models" / "LLM")},
    ],
    "llama_server_exe": "",
    "host": "127.0.0.1", "port": 17690, "startup_timeout": 600,
}

_WARNED = set()


def _warn_once(message):
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"[llama.cpp node] {message}")


def _config():
    cfg = dict(DEFAULT_CONFIG)
    if not CONFIG_PATH.is_file():
        _warn_once(
            f"config.json not found at {CONFIG_PATH}. Copy config.example.json to config.json and edit it. "
            "Using built-in defaults."
        )
        return cfg
    try:
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, dict):
            raise ValueError("the top level must be a JSON object")
        cfg.update(loaded)
    except Exception as exc:
        _warn_once(f"Could not read {CONFIG_PATH}: {exc}. Using built-in defaults.")
    return cfg


def _model_roots(cfg):
    roots = cfg.get("model_directories") or []
    if not roots and cfg.get("model_directory"):
        roots = [{"label": "Models", "path": cfg["model_directory"]}]
    result = []
    for item in roots:
        if isinstance(item, str):
            label, path = Path(item).name or "Models", item
        else:
            label, path = str(item.get("label", "Models")), str(item.get("path", ""))
        if path and Path(path).is_dir():
            result.append((label, Path(path)))
    return result


def _scan_models(cfg):
    found = []
    for label, root in _model_roots(cfg):
        for f in root.rglob("*.gguf"):
            try:
                if f.is_file():
                    found.append(f"{label}::{f.relative_to(root)}")
            except Exception:
                pass
    return sorted(found, key=str.lower)


def _resolve_model(cfg, entry):
    if "::" in entry:
        label, relative = entry.split("::", 1)
        for root_label, root in _model_roots(cfg):
            if root_label == label:
                return (root / relative).resolve()
    roots = _model_roots(cfg)
    if roots:
        return (roots[0][1] / entry).resolve()
    raise FileNotFoundError("No valid model directories are configured.")


def _find_server_exe(cfg):
    """Return the llama-server path from config.json, or from PATH when none is configured."""
    configured = str(cfg.get("llama_server_exe") or "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(
            f"llama-server not found at the configured path: {path}. Fix \"llama_server_exe\" in config.json."
        )
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "llama-server was not found. Set \"llama_server_exe\" in config.json to the full path of "
        "llama-server (llama-server.exe on Windows), or add it to your PATH."
    )


def _is_mmproj(name: str) -> bool:
    return "mmproj" in Path(name).name.lower()


def _http_json(url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _stream_chat(url: str, payload: dict, timeout: int):
    """Return (text, time_to_first_content, total_request_seconds, final_chunk)."""
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    first_content = None
    chunks = []
    final_chunk = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        while True:
            line = response.readline()
            if not line:
                break
            line = line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                packet = json.loads(data)
            except json.JSONDecodeError:
                continue
            final_chunk = packet
            choices = packet.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content", "")
            if isinstance(piece, list):
                piece = "".join(x.get("text", "") for x in piece if isinstance(x, dict))
            if piece:
                if first_content is None:
                    first_content = time.perf_counter() - started
                chunks.append(str(piece))
    elapsed = time.perf_counter() - started
    return "".join(chunks), first_content, elapsed, final_chunk


def _gpu_memory_text():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            rows = []
            for line in result.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    rows.append(f"{parts[0]}: {parts[1]} / {parts[2]} MiB used")
            return "; ".join(rows) if rows else result.stdout.strip()
    except Exception:
        pass
    return "unavailable (nvidia-smi not found or failed)"


def _free_comfyui_vram():
    """Unload ComfyUI's cached models so llama.cpp sees as much free VRAM as possible at launch."""
    try:
        import comfy.model_management as model_management
        model_management.unload_all_models()
        gc.collect()
        model_management.soft_empty_cache()
    except Exception as exc:
        _warn_once(f"Could not free ComfyUI VRAM before launching llama-server: {exc}")


class _ServerManager:
    def __init__(self):
        self.process = None
        self.key = None
        self.log_handle = None
        self.log_path = None
        self.launch_offset = 0
        self.idle_timer = None
        self.lock = threading.RLock()

    def _cancel_idle_timer(self):
        if self.idle_timer is not None:
            self.idle_timer.cancel()
            self.idle_timer = None

    def stop(self):
        with self.lock:
            self._cancel_idle_timer()
            process, self.process = self.process, None
            self.key = None
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=12)
                except Exception:
                    try:
                        process.kill()
                        process.wait(timeout=5)
                    except Exception:
                        pass
            if self.log_handle is not None:
                try:
                    self.log_handle.flush()
                    self.log_handle.close()
                except Exception:
                    pass
                self.log_handle = None

    def schedule_idle_stop(self, minutes):
        with self.lock:
            self._cancel_idle_timer()
            minutes = float(minutes)
            if minutes <= 0 or self.process is None or self.process.poll() is not None:
                return
            self.idle_timer = threading.Timer(minutes * 60, self._idle_stop)
            self.idle_timer.daemon = True
            self.idle_timer.start()

    def _idle_stop(self):
        print("[llama.cpp node] Idle timeout reached; stopping managed llama-server.")
        self.stop()

    def _read_log_from(self, offset):
        """Read only the part of the (appended) log file written after `offset` bytes."""
        if not self.log_path or not self.log_path.exists():
            return []
        try:
            with self.log_path.open("rb") as fh:
                fh.seek(max(0, int(offset)))
                return fh.read().decode("utf-8", errors="replace").splitlines()
        except Exception:
            return []

    def log_mark(self):
        try:
            return self.log_path.stat().st_size if self.log_path and self.log_path.exists() else 0
        except Exception:
            return 0

    def _recent_model_log_lines(self):
        # Only lines from the current server launch (the log file keeps every past launch).
        lines = self._read_log_from(self.launch_offset)
        patterns = re.compile(r"offloaded|model buffer|KV buffer|compute buffer|load time|error", re.I)
        return [line.strip() for line in lines if patterns.search(line)][-8:]

    def request_stats(self, offset):
        """Parse llama.cpp's final per-request summary written after `offset`."""
        text = "\n".join(self._read_log_from(offset))
        pe = re.findall(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", text)
        ev = re.findall(r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", text)
        return (pe[-1] if pe else None, ev[-1] if ev else None)

    def start(self, cmd, key, host, port, timeout):
        with self.lock:
            self._cancel_idle_timer()
            if self.process is not None and self.process.poll() is None and self.key == key:
                return {"reused": True, "startup_seconds": 0.0, "log_lines": self._recent_model_log_lines()}
            self.stop()
            sock = socket.socket()
            try:
                sock.settimeout(0.4)
                occupied = sock.connect_ex((host, port)) == 0
            finally:
                sock.close()
            if occupied:
                raise RuntimeError(
                    f"Port {port} is already in use. Close the other server or change the node's Server port."
                )
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_path = LOG_DIR / f"llama-server-{port}.log"
            try:
                if self.log_path.exists() and self.log_path.stat().st_size > MAX_LOG_BYTES:
                    os.replace(self.log_path, self.log_path.with_name(self.log_path.name + ".old"))
            except OSError:
                pass
            self.log_handle = self.log_path.open("a", encoding="utf-8", errors="replace")
            self.log_handle.flush()
            self.launch_offset = self.log_path.stat().st_size
            self.log_handle.write("\n\n===== llama-server launch =====\n")
            self.log_handle.flush()
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            started = time.perf_counter()
            try:
                self.process = subprocess.Popen(
                    cmd, stdout=self.log_handle, stderr=subprocess.STDOUT,
                    cwd=str(Path(cmd[0]).resolve().parent), creationflags=creationflags,
                )
            except Exception:
                self.log_handle.close()
                self.log_handle = None
                raise
            self.key = key
            deadline = time.time() + timeout
            while time.time() < deadline:
                if self.process.poll() is not None:
                    code = self.process.returncode
                    lines = self._recent_model_log_lines()
                    self.stop()
                    detail = "\n".join(lines[-5:])
                    raise RuntimeError(
                        f"llama-server exited during startup (code {code}). "
                        f"See {self.log_path}. {detail}"
                    )
                try:
                    _http_json(f"http://{host}:{port}/health", timeout=2)
                    elapsed = time.perf_counter() - started
                    return {"reused": False, "startup_seconds": elapsed,
                            "log_lines": self._recent_model_log_lines()}
                except Exception:
                    time.sleep(1)
            self.stop()
            raise TimeoutError(f"llama-server did not become ready within {timeout} seconds. See {self.log_path}.")


_MANAGER = _ServerManager()


def _image_to_data_url(tensor: torch.Tensor) -> str:
    arr = tensor.detach().float().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr)
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class LlamaCppVisionNode:
    @classmethod
    def INPUT_TYPES(cls):
        cfg = _config()
        models = _scan_models(cfg)
        language = [m for m in models if not _is_mmproj(m)]
        mmprojs = ["None"] + [m for m in models if _is_mmproj(m)]
        return {
            "required": {
                "model": (language or ["No GGUF files found - set model_directories in config.json"],),
                "mmproj": (mmprojs,),
                "system_prompt": ("STRING", {"default": "You are a helpful assistant. Follow the user's instructions precisely.", "multiline": True}),
                "user_prompt": ("STRING", {"default": "Look at the supplied image(s) and describe what you see.", "multiline": True}),
                "context_size": ("INT", {"default": 4096, "min": 512, "max": 1048576, "step": 256}),
                "max_output_tokens": ("INT", {"default": 2048, "min": 1, "max": 131072, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 5.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 1000, "step": 1}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.01}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647, "step": 1}),
                "batch_size": ("INT", {"default": 2048, "min": 32, "max": 65536, "step": 32}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999, "step": 1}),
                "n_cpu_moe": ("INT", {"default": 0, "min": 0, "max": 999, "step": 1}),
                "reasoning": ("BOOLEAN", {"default": False}),
                "unload_after_run": ("BOOLEAN", {"default": True}),
                "unload_after_idle_minutes": ("INT", {"default": 15, "min": 0, "max": 1440, "step": 1}),
                "server_port": ("INT", {"default": int(cfg.get("port", 17690)), "min": 1024, "max": 65535}),
                "startup_timeout": ("INT", {"default": int(cfg.get("startup_timeout", 600)), "min": 30, "max": 3600}),
            },
            "optional": {
                "image_1": ("IMAGE",), "image_2": ("IMAGE",), "image_3": ("IMAGE",), "image_4": ("IMAGE",),
                "typical_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "frequency_penalty": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "stop_sequences": ("STRING", {"default": "", "multiline": True}),
                "free_comfyui_vram": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "run_llm"
    CATEGORY = "LLM/llama.cpp"

    def run_llm(self, model, mmproj, system_prompt, user_prompt, context_size, max_output_tokens,
                temperature, top_p, top_k, min_p, repeat_penalty, seed, batch_size,
                flash_attention, gpu_layers, n_cpu_moe, reasoning, unload_after_run, unload_after_idle_minutes,
                server_port, startup_timeout,
                image_1=None, image_2=None, image_3=None, image_4=None,
                typical_p=1.0, frequency_penalty=0.0, presence_penalty=0.0, stop_sequences="",
                free_comfyui_vram=False):
        cfg = _config()
        model_path = _resolve_model(cfg, model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}. Check config.json and restart ComfyUI.")
        mm_path = None if mmproj == "None" else _resolve_model(cfg, mmproj)
        if mm_path is not None and not mm_path.is_file():
            raise FileNotFoundError(f"mmproj file not found: {mm_path}")
        if mm_path is None and any(img is not None for img in (image_1, image_2, image_3, image_4)):
            raise ValueError(
                "An image input is connected but no mmproj is selected. "
                "Select the mmproj file that matches this model."
            )
        exe = _find_server_exe(cfg)

        host = str(cfg.get("host", "127.0.0.1"))
        port = int(server_port)
        requested_gpu_layers = int(gpu_layers)  # -1 = auto: do NOT pass -ngl so --fit can size the offload
        cmd = [str(exe), "-m", str(model_path), "--host", host, "--port", str(port),
               "-c", str(context_size), "-b", str(batch_size), "-ub", str(min(batch_size, 1024)),
               "--jinja", "--fit", "on", "--reasoning-format", "auto"]
        # Passing -ngl explicitly makes llama.cpp's --fit back off, so 999 on a model bigger than VRAM
        # spills into shared system memory over PCIe (very slow). Only pass it when the user sets it.
        if requested_gpu_layers >= 0:
            cmd += ["-ngl", str(requested_gpu_layers)]
        if int(n_cpu_moe) > 0:
            cmd += ["--n-cpu-moe", str(int(n_cpu_moe))]
        if mm_path:
            cmd += ["--mmproj", str(mm_path)]
        cmd += ["--flash-attn", "on" if flash_attention else "off"]
        if not reasoning:
            cmd += ["--reasoning-budget", "0"]
        # llama.cpp naturally leaves layers/buffers in system RAM when they cannot be offloaded.
        key = (str(model_path), str(mm_path), int(context_size), int(batch_size), int(requested_gpu_layers), int(n_cpu_moe),
               bool(flash_attention), bool(reasoning), "fit-on", "reasoning-format-auto", port)

        actual_seed = random.SystemRandom().randint(0, 2147483647) if int(seed) == -1 else int(seed)
        run_started = time.perf_counter()
        startup_info = {"reused": False, "startup_seconds": 0.0, "log_lines": []}
        try:
            server_running = _MANAGER.process is not None and _MANAGER.process.poll() is None
            if free_comfyui_vram and not server_running:
                _free_comfyui_vram()
            gpu_before = None if server_running else _gpu_memory_text()
            startup_info = _MANAGER.start(cmd, key, host, port, int(startup_timeout))
            if not startup_info["reused"]:
                print(f"[llama.cpp] GPU memory before launch: {gpu_before}")
                print(f"[llama.cpp] Server command: {subprocess.list2cmdline(cmd)}")
                print(f"[llama.cpp] GPU memory after model load: {_gpu_memory_text()}")
            content = []
            for index, img in enumerate((image_1, image_2, image_3, image_4), start=1):
                if img is not None:
                    content.append({"type": "text", "text": f"Image {index}:"})
                    content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(img)}})
            if user_prompt.strip():
                content.insert(0, {"type": "text", "text": user_prompt})
            if not content:
                content = [{"type": "text", "text": user_prompt}]
            messages = []
            if system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content})
            payload = {
                "messages": messages, "max_tokens": int(max_output_tokens),
                "temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k),
                "min_p": float(min_p), "repeat_penalty": float(repeat_penalty), "seed": actual_seed,
                "frequency_penalty": float(frequency_penalty), "presence_penalty": float(presence_penalty),
            }
            if typical_p < 1:
                payload["typical_p"] = float(typical_p)
            stops = [s.strip() for s in stop_sequences.splitlines() if s.strip()]
            if stops:
                payload["stop"] = stops
            if not reasoning:
                payload["chat_template_kwargs"] = {"enable_thinking": False}

            request_started = time.perf_counter()
            log_offset = _MANAGER.log_mark()
            response_text, ttft, request_elapsed, final_packet = _stream_chat(
                f"http://{host}:{port}/v1/chat/completions", payload,
                timeout=max(120, int(startup_timeout)),
            )
            request_elapsed = max(request_elapsed, time.perf_counter() - request_started)
            generation_elapsed = (request_elapsed - ttft) if ttft is not None else None
            total_elapsed = time.perf_counter() - run_started
            time.sleep(0.3)  # let llama-server flush its final summary line
            pe, ev = _MANAGER.request_stats(log_offset)
            parts = [f"Load {_sec(startup_info['startup_seconds'])}"]
            if pe:
                parts.append(f"Prompt {pe[1]} tok @ {_tps(float(pe[2]))}")
            if ev:
                parts.append(f"Generation {ev[1]} tok @ {_tps(float(ev[2]))}")
            parts.append(f"Response {_sec(request_elapsed)}")
            print("[llama.cpp] " + " | ".join(parts))
            if not response_text:
                raise RuntimeError(f"llama.cpp returned an empty response. Last stream packet: {final_packet}")
            return (response_text.strip(),)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            hint = " If you sent images, check that the mmproj file matches the model." if mm_path else ""
            raise RuntimeError(f"llama.cpp API error {error.code}: {detail}{hint}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not reach llama-server at http://{host}:{port}: {error.reason}. See {_MANAGER.log_path}"
            ) from error
        finally:
            if unload_after_run:
                _MANAGER.stop()
            else:
                _MANAGER.schedule_idle_stop(int(unload_after_idle_minutes))


NODE_CLASS_MAPPINGS = {"LlamaCppVisionNode": LlamaCppVisionNode}
NODE_DISPLAY_NAME_MAPPINGS = {"LlamaCppVisionNode": "llama.cpp Vision / Chat (Managed)"}
