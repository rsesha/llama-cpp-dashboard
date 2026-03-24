"""llama.cpp Metrics Collector - Fetches and parses Prometheus metrics from a llama.cpp server."""

import asyncio
import csv
import io
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import httpx


def _split_labels(label_str: str) -> list[str]:
    """Split Prometheus label string, handling quoted values with commas."""
    result = []
    current = ""
    in_quotes = False
    for ch in label_str:
        if ch == '"':
            in_quotes = not in_quotes
            current += ch
        elif ch == ',' and not in_quotes:
            if current.strip():
                result.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        result.append(current.strip())
    return result


def parse_prometheus_text(text: str) -> dict:
    """Parse Prometheus text exposition format into {metric_name: [{labels, value}]}."""
    metrics: dict[str, list[dict]] = {}

    for line in text.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue

        # Parse: name{labels} value  OR  name value
        if '{' in line:
            parts = line.split('{', 1)
            name_part = parts[0]
            rest = parts[1]
            labels_part, value_part = rest.rsplit('}', 1)
            value = float(value_part.strip())
            labels = {}
            for item in _split_labels(labels_part):
                if '=' in item:
                    k, v = item.split('=', 1)
                    labels[k.strip()] = v.strip().strip('"')
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            name_part = parts[0]
            try:
                value = float(parts[1])
            except ValueError:
                continue
            labels = {}

        name = name_part.strip()
        metrics.setdefault(name, []).append({'labels': labels, 'value': value})

    return metrics


def calculate_percentile(buckets: list[tuple[float, float]], percentile: float) -> float:
    """Calculate percentile from histogram buckets via linear interpolation."""
    if not buckets:
        return 0.0

    total = buckets[-1][1]
    if total == 0:
        return 0.0

    target = percentile / 100.0 * total
    prev_bound = 0.0
    prev_count = 0.0

    for bound, count in buckets:
        if math.isinf(bound):
            return prev_bound
        if count >= target:
            denom = count - prev_count
            if denom <= 0:
                return bound
            fraction = (target - prev_count) / denom
            return prev_bound + fraction * (bound - prev_bound)
        prev_bound = bound
        prev_count = count

    return prev_bound


@dataclass
class MetricSnapshot:
    timestamp: float
    # Gauges
    requests_running: float = 0
    requests_waiting: float = 0
    kv_cache_usage: float = 0
    # Counter totals
    prompt_tokens_total: float = 0
    generation_tokens_total: float = 0
    request_success_total: float = 0
    num_preemptions_total: float = 0
    prefix_cache_hits_total: float = 0
    prefix_cache_queries_total: float = 0
    # Rates
    prompt_tokens_per_sec: float = 0
    generation_tokens_per_sec: float = 0
    requests_per_sec: float = 0
    # Histogram percentiles
    ttft_p50: float = 0
    ttft_p95: float = 0
    ttft_p99: float = 0
    tpot_p50: float = 0
    tpot_p95: float = 0
    tpot_p99: float = 0
    e2e_p50: float = 0
    e2e_p95: float = 0
    e2e_p99: float = 0
    itl_p50: float = 0
    itl_p95: float = 0
    itl_p99: float = 0
    # Derived
    prefix_cache_hit_rate: float = 0
    # GPU (nvidia-smi)
    gpu_utilization: float = 0
    gpu_memory_utilization: float = 0
    gpu_memory_used_mb: float = 0
    gpu_memory_total_mb: float = 0
    gpu_temperature_c: float = 0
    gpu_power_draw_w: float = 0
    gpu_power_limit_w: float = 0
    gpu_sm_clock_mhz: float = 0
    gpu_sm_clock_max_mhz: float = 0


# All snapshot fields we track for history / CSV export
SNAPSHOT_FIELDS = [
    'requests_running', 'requests_waiting', 'kv_cache_usage',
    'prompt_tokens_total', 'generation_tokens_total', 'request_success_total',
    'prompt_tokens_per_sec', 'generation_tokens_per_sec', 'requests_per_sec',
    'ttft_p50', 'ttft_p95', 'ttft_p99',
    'tpot_p50', 'tpot_p95', 'tpot_p99',
    'e2e_p50', 'e2e_p95', 'e2e_p99',
    'itl_p50', 'itl_p95', 'itl_p99',
    'prefix_cache_hit_rate', 'num_preemptions_total',
    'gpu_utilization', 'gpu_memory_utilization',
    'gpu_memory_used_mb', 'gpu_memory_total_mb',
    'gpu_temperature_c', 'gpu_power_draw_w', 'gpu_power_limit_w',
    'gpu_sm_clock_mhz', 'gpu_sm_clock_max_mhz',
]

# Fields that make sense as history chart series
HISTORY_FIELDS = [
    'requests_running', 'requests_waiting', 'kv_cache_usage',
    'prompt_tokens_per_sec', 'generation_tokens_per_sec', 'requests_per_sec',
    'ttft_p50', 'ttft_p95', 'tpot_p50', 'tpot_p95',
    'e2e_p50', 'e2e_p95', 'itl_p50', 'itl_p95',
    'prefix_cache_hit_rate',
    'gpu_utilization', 'gpu_memory_utilization',
    'gpu_temperature_c', 'gpu_power_draw_w',
    'gpu_sm_clock_mhz',
]


class LlamaCollector:
    """Async collector that polls a llama.cpp /metrics endpoint and stores history."""

    def __init__(self, base_url: str, gpu_metrics_url: Optional[str] = None,
                 poll_interval: float = 1.0, max_history: int = 1800):
        self.base_url = base_url.rstrip('/')
        self.metrics_url = f"{self.base_url}/metrics"
        self.gpu_metrics_url = gpu_metrics_url
        self.poll_interval = poll_interval
        self.history: deque[MetricSnapshot] = deque(maxlen=max_history)
        self.running = False
        self.connected = False
        self.metrics_enabled = True # Assume enabled until we get 501/404
        self.model_name: Optional[str] = None
        self.gpu_name: Optional[str] = None
        self.error_message: Optional[str] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._prev_snapshot: Optional[MetricSnapshot] = None

    async def start(self):
        """Start the collection loop."""
        self.running = True
        self._client = httpx.AsyncClient(timeout=10.0, trust_env=False)
        await self._fetch_model_info()
        while self.running:
            await self._poll()
            await asyncio.sleep(self.poll_interval)

    async def stop(self):
        self.running = False
        if self._client:
            await self._client.aclose()

    async def _fetch_model_info(self):
        try:
            # llama.cpp server props endpoint
            resp = await self._client.get(f"{self.base_url}/props")
            if resp.status_code == 200:
                data = resp.json()
                self.model_name = data.get("model", "llama.cpp model")
        except Exception:
            # Fallback for older llama.cpp versions or OpenAI compatibility
            try:
                resp = await self._client.get(f"{self.base_url}/v1/models")
                data = resp.json()
                if data.get("data"):
                    self.model_name = data["data"][0]["id"]
            except Exception:
                pass

    async def _poll(self):
        now = time.time()
        snap = MetricSnapshot(timestamp=now)
        
        try:
            # Try getting Metrics (Prometheus format)
            if self.metrics_enabled:
                resp = await self._client.get(self.metrics_url)
                if resp.status_code == 200:
                    snap = self._parse_snapshot(resp.text)
                    self.connected = True
                elif resp.status_code in (404, 501):
                    self.metrics_enabled = False
                    self.error_message = "Metrics disabled (Build without LLAMA_SERVER_METRICS=ON)"
                else:
                    self.connected = False
                    self.error_message = f"HTTP {resp.status_code} on /metrics"
            
            # If metrics disabled or failed, fall back to /slots for at least active slot counts
            if not self.metrics_enabled or not self.connected:
                slots_resp = await self._client.get(f"{self.base_url}/slots")
                if slots_resp.status_code == 200:
                    slots = slots_resp.json()
                    # llama.cpp 1.7.0+ JSON format
                    snap.requests_running = sum(1 for s in slots if s.get('is_processing'))
                    self.connected = True
                    if self.metrics_enabled: # If we are here and metrics_enabled is True, it was a transient error
                         self.error_message = None
                else:
                    if not self.metrics_enabled:
                         self.connected = False # Truly disconnected if slots also fail
                         self.error_message = f"HTTP {slots_resp.status_code} on /slots"

            # Fetch GPU metrics in parallel
            await self._fetch_gpu_metrics(snap)
            
            if self.connected:
                self.history.append(snap)
                self._prev_snapshot = snap
                if not self.model_name:
                    await self._fetch_model_info()

        except httpx.ConnectError:
            self.connected = False
            self.error_message = "Connection refused"
        except httpx.ConnectTimeout:
            self.connected = False
            self.error_message = "Connection timeout"
        except Exception as exc:
            self.connected = False
            self.error_message = str(exc)[:120]

    async def _fetch_gpu_metrics(self, snap: MetricSnapshot):
        """Fetch nvidia-smi metrics from the GPU metrics server."""
        if not self.gpu_metrics_url:
            return
        try:
            resp = await self._client.get(self.gpu_metrics_url, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                if 'error' not in data:
                    snap.gpu_utilization = data.get('gpu_utilization', 0)
                    snap.gpu_memory_utilization = data.get('memory_utilization', 0)
                    snap.gpu_memory_used_mb = data.get('memory_used_mb', 0)
                    snap.gpu_memory_total_mb = data.get('memory_total_mb', 0)
                    snap.gpu_temperature_c = data.get('temperature_c', 0)
                    snap.gpu_power_draw_w = data.get('power_draw_w', 0)
                    snap.gpu_power_limit_w = data.get('power_limit_w', 0)
                    snap.gpu_sm_clock_mhz = data.get('sm_clock_mhz', 0)
                    snap.gpu_sm_clock_max_mhz = data.get('sm_clock_max_mhz', 0)
                    if not self.gpu_name:
                        self.gpu_name = data.get('gpu_name')
        except Exception:
            pass

    # ── Prometheus parsing ──────────────────────────────────────────

    def _parse_snapshot(self, text: str) -> MetricSnapshot:
        metrics = parse_prometheus_text(text)
        now = time.time()
        snap = MetricSnapshot(timestamp=now)

        # llama.cpp Gauges
        snap.kv_cache_usage = self._val(metrics, 'llama_kv_cache_usage_ratio') * 100
        
        # Count active slots
        active_slots = 0
        entries = metrics.get('llama_slot_state', [])
        for e in entries:
            if e['value'] == 1:
                active_slots += 1
        snap.requests_running = active_slots

        # llama.cpp Counters
        snap.prompt_tokens_total = self._counter_val(metrics, 'llama_tokens_evaluated')
        snap.generation_tokens_total = self._counter_val(metrics, 'llama_tokens_predicted')
        snap.request_success_total = self._counter_val(metrics, 'llama_requests_success')
        
        # Rates
        if self._prev_snapshot:
            dt = now - self._prev_snapshot.timestamp
            if dt > 0:
                raw_prompt = max(0, (snap.prompt_tokens_total - self._prev_snapshot.prompt_tokens_total) / dt)
                raw_gen    = max(0, (snap.generation_tokens_total - self._prev_snapshot.generation_tokens_total) / dt)
                raw_rps    = max(0, (snap.request_success_total - self._prev_snapshot.request_success_total) / dt)

                a = 0.3
                prev = self._prev_snapshot
                snap.prompt_tokens_per_sec     = a * raw_prompt + (1 - a) * prev.prompt_tokens_per_sec
                snap.generation_tokens_per_sec = a * raw_gen    + (1 - a) * prev.generation_tokens_per_sec
                snap.requests_per_sec          = a * raw_rps    + (1 - a) * prev.requests_per_sec

        # Histogram percentiles
        for base, prefix in [
            ('llama_prompt_processing_latency_seconds', 'ttft'),
            ('llama_token_generation_latency_seconds', 'tpot'),
            ('llama_request_latency_seconds', 'e2e'),
            ('llama_inter_token_latency_seconds', 'itl'),
        ]:
            buckets = self._histogram_buckets(metrics, base)
            if buckets:
                setattr(snap, f'{prefix}_p50', calculate_percentile(buckets, 50))
                setattr(snap, f'{prefix}_p95', calculate_percentile(buckets, 95))
                setattr(snap, f'{prefix}_p99', calculate_percentile(buckets, 99))

        return snap

    def _val(self, metrics: dict, name: str) -> float:
        for n in (name, f'{name}_total'):
            entries = metrics.get(n, [])
            if entries:
                return entries[0]['value']
        return 0.0

    def _counter_val(self, metrics: dict, name: str) -> float:
        for n in (f'{name}_total', name):
            entries = metrics.get(n, [])
            if entries:
                return sum(e['value'] for e in entries)
        return 0.0

    def _histogram_buckets(self, metrics: dict, base_name: str) -> list[tuple[float, float]]:
        entries = metrics.get(f'{base_name}_bucket', [])
        if not entries:
            return []
        buckets = []
        for entry in entries:
            le = entry['labels'].get('le', '')
            try:
                bound = float('inf') if le == '+Inf' else float(le)
            except ValueError:
                continue
            buckets.append((bound, entry['value']))
        buckets.sort(key=lambda x: x[0])
        return buckets

    # ── Public data access ──────────────────────────────────────────

    def get_current_data(self) -> dict:
        """Return current snapshot + full history for the dashboard API."""
        base = {
            'connected': self.connected,
            'model_name': self.model_name,
            'gpu_name': self.gpu_name,
            'server_url': self.base_url,
            'error': self.error_message,
            'poll_interval': self.poll_interval,
            'metrics_enabled': self.metrics_enabled,
        }

        if not self.history:
            base['current'] = None
            base['history'] = None
            return base

        latest = self.history[-1]
        base['current'] = {f: getattr(latest, f) for f in SNAPSHOT_FIELDS}
        base['current']['uptime_points'] = len(self.history)

        timestamps = []
        hist: dict[str, list] = {f: [] for f in HISTORY_FIELDS}
        for snap in self.history:
            timestamps.append(snap.timestamp)
            for f in HISTORY_FIELDS:
                hist[f].append(getattr(snap, f))

        base['history'] = {'timestamps': timestamps, **hist}
        return base

    def export_csv(self, start_ts: float | None = None, end_ts: float | None = None) -> str:
        """Export collected snapshots as CSV, optionally filtered by time range."""
        output = io.StringIO()
        fields = ['timestamp', 'datetime'] + SNAPSHOT_FIELDS
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for snap in self.history:
            if start_ts is not None and snap.timestamp < start_ts:
                continue
            if end_ts is not None and snap.timestamp > end_ts:
                continue
            row = {f: getattr(snap, f, '') for f in SNAPSHOT_FIELDS}
            row['timestamp'] = snap.timestamp
            row['datetime'] = datetime.fromtimestamp(snap.timestamp).isoformat()
            writer.writerow(row)
        return output.getvalue()
