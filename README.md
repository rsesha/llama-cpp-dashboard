# LLAMA-CPP Dashboard

Real-time browser monitoring for **llama.cpp** inference servers.

![LLAMA-CPP Dashboard Full](screenshot_full.png)

## Overview

**LLAMA-CPP Dashboard** is a premium, dark-themed monitoring tool designed for `llama.cpp` servers. It provides real-time visibility into slot activity, token throughput, and performance metrics.

This project is deeply inspired by and based on the [vllm-dashboard](https://github.com/modifiededition/vllm-dashboard) by [modifiededition](https://github.com/modifiededition). We would like to give **generous credit** to the original authors for their excellent UI design and metrics collection patterns, which we have adapted for the `llama.cpp` ecosystem.

## Features

- **Live Activity Monitoring**: Real-time charts for active slots and request throughput.
- **Hardware Integration**: Optional GPU metrics (Utilization, Memory, Temp, Power) via the included `gpu_metrics_server.py`.
- **Flexible Modes**: Automatically fails back to "Basic JSON Mode" if Prometheus metrics are not available.
- **Export Capabilities**: Download collected metrics as CSV for post-inference analysis.

## Metrics Support (Important)

The dashboard operates in two modes depending on how your `llama-server` was built:

### 1. Advanced Mode (Prometheus Enabled)
When `llama.cpp` is built with `LLAMA_SERVER_METRICS=ON`, the dashboard can access high-resolution token counters and latency histograms.
- **Includes**: Evaluated Tok/s, Predicted Tok/s, p50/p95/p99 Latencies, and cumulative stats.

### 2. Basic JSON Mode (Default/Fallback)
If your server does not expose `/metrics`, the dashboard will fall back to polling `/slots` and `/props`.
- **Includes**: Active Slot counts, Model information, Server status.
- **Note**: Values like **Token Throughput** and **Latency** will appear as 0.00 in this mode because they are not currently provided by the standard JSON endpoints in `llama.cpp`.

![LLAMA-CPP Dashboard Basic Mode](screenshot_basic_mode.png)
*Above: Dashboard running in Basic JSON Mode.*

## Usage

### 1. Start llama-server
```bash
./llama-server -m models/your-model.gguf --port 8080
```

### 2. Start Dashboard
```bash
python main.py --llama-url http://localhost:8080
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

## Requirements
- `fastapi`
- `uvicorn`
- `httpx`

Install via:
```bash
pip install -r requirements.txt
```

## Attribution
This implementation is based on the following original work:
- **Original Project**: [vllm-dashboard](https://github.com/modifiededition/vllm-dashboard)
- **Author**: [modifiededition](https://github.com/modifiededition)
- **License**: Refer to original project for licensing details.
