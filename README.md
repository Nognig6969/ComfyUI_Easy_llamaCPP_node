# ComfyUI Easy llamacpp Node

Fully vibe coded.
A ComfyUI custom node that starts a local [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` on demand, sends it a text and/or image prompt, returns the reply as a `STRING`, and (by default) shuts the server down again so downstream image-generation nodes can reclaim the VRAM.

- Text chat and vision (multimodal) prompts with up to 4 image inputs
- Works with any GGUF model; vision needs a matching `mmproj` GGUF
- Models are picked from dropdowns that list the `.gguf` files in your configured folders
- The server is started, reused when settings are unchanged, and stopped automatically
- Prints llama.cpp's own prompt / generation speed after every run

![llama.cpp node](Node.jpg)

## Requirements

- ComfyUI
- A recent llama.cpp build that includes `llama-server` and supports the `--fit` and `--reasoning-budget` options. If the server exits at startup, update llama.cpp and check the log (see Troubleshooting).
- One or more `.gguf` models (plus an `mmproj` file for image input)

The node needs nothing beyond what ComfyUI already installs (`torch`, `numpy`, `Pillow`).

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/Nognig6969/ComfyUI_Easy_llamaCPP_node.git
```

The folder must end up at `ComfyUI/custom_nodes/ComfyUI_LlamaCpp_Node/`. Then set up the config below and restart ComfyUI.

## Configure

Copy `config.example.json` to `config.json` in the node folder and edit it:

```json
{
  "model_directories": [
    { "label": "ComfyUI", "path": "C:/path/to/ComfyUI/models/LLM" },
    { "label": "Extra Models", "path": "D:/path/to/other/gguf/models" }
  ],
  "llama_server_exe": "C:/path/to/llama.cpp/llama-server.exe",
  "host": "127.0.0.1",
  "port": 17690,
  "startup_timeout": 600
}
```

| Key | Meaning |
| --- | --- |
| `model_directories` | List of `{label, path}` folders. They are searched recursively for `*.gguf`. Files with `mmproj` in the name appear in the `mmproj` dropdown; all others appear in `model`. |
| `llama_server_exe` | Full path to `llama-server` (`llama-server.exe` on Windows). If empty, the node looks for `llama-server` on your `PATH`. |
| `host` | Address the managed server binds to. Keep `127.0.0.1` unless you know you need otherwise. |
| `port` | Default server port, also editable on the node. |
| `startup_timeout` | Default seconds to wait for the server to load the model, also editable on the node. |

Use forward slashes (`C:/...`) or doubled backslashes (`C:\\...`) in paths. `config.json` is machine-specific and is ignored by git. If it is missing or invalid, the node prints a warning to the ComfyUI console and falls back to defaults (`ComfyUI/models/LLM` and `llama-server` from `PATH`).

Config and model lists are read when ComfyUI starts or when the node is refreshed, so restart ComfyUI after editing `config.json`.

## Node: `llama.cpp Vision / Chat (Managed)`

Category: `LLM/llama.cpp`. Output: `response` (`STRING`).

| Input | Default | Notes |
| --- | --- | --- |
| `model`, `mmproj` | - / None | `mmproj` is required when any image is connected. |
| `system_prompt`, `user_prompt` | | |
| `context_size` | 4096 | Passed as `-c`. |
| `max_output_tokens` | 2048 | |
| `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty` | 0.7, 0.8, 20, 0.0, 1.0 | Sampling settings. |
| `seed` | -1 | -1 picks a new random seed on every run. |
| `batch_size` | 2048 | Passed as `-b`; micro-batch (`-ub`) is `min(batch_size, 1024)`. |
| `flash_attention` | on | |
| `gpu_layers` | -1 | -1 = auto: `-ngl` is not passed, so `--fit` chooses the offload. Setting a number passes `-ngl` explicitly, which turns automatic fitting off. |
| `n_cpu_moe` | 0 | Keeps that many MoE layers on the CPU (`--n-cpu-moe`). |
| `reasoning` | off | Off passes `--reasoning-budget 0` and `enable_thinking: false` (used by Qwen-style templates). Turn on to allow thinking. |
| `unload_after_run` | on | Stops the server before the node returns, freeing VRAM. |
| `unload_after_idle_minutes` | 15 | When unloading after each run is off, stop the server after this many idle minutes (0 = never). |
| `server_port`, `startup_timeout` | from config | |
| `image_1` .. `image_4` | optional | Images are downscaled to at most 2048 px and sent as JPEG. |
| `typical_p`, `frequency_penalty`, `presence_penalty`, `stop_sequences` | optional | One stop sequence per line. |

The server is always launched with `--jinja --fit on --reasoning-format auto` plus the settings above.

## Performance diagnostics

After each generation the node prints load time, llama.cpp's own prompt and generation token counts with tokens-per-second (when the server logs them), and total response time. Use these numbers to compare against a separately launched `llama-server`. Server logs are written to the node's `logs/` folder; a log larger than 5 MB is rotated to `*.log.old` at the next launch.

## Troubleshooting

- **No models in the dropdown:** check `model_directories` in `config.json` and restart ComfyUI.
- **`llama-server was not found`:** set `llama_server_exe` or add `llama-server` to `PATH`.
- **`Port ... is already in use`:** another server is on that port. Close it or change `server_port`.
- **Server exits during startup:** open `logs/llama-server-<port>.log`. Common causes are a llama.cpp build that is too old for `--fit` / `--reasoning-budget`, or not enough memory for the chosen `context_size`.
- **Image errors:** select the `mmproj` that matches the model.

## License

Public domain under [The Unlicense](LICENSE). Use, modify, and redistribute it however you like.
