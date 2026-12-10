import asyncio
from typing import List

VALID_STRATEGIES = frozenset({"round_robin", "least_connections", "weighted"})


class WorkerNode:
    def __init__(self, url: str):
        """Initializes worker node metadata, health flag, active connection counter, and EMA latency estimate."""
        self.url = url
        self.is_healthy = True
        self.active_connections = 0
        self.avg_latency_ms = 100.0
        self.total_processed = 0


class LoadBalancer:
    def __init__(self, worker_urls: List[str]):
        """Initializes the worker pool, round-robin index, and asyncio.Lock for thread-safe state access."""
        if not worker_urls:
            raise ValueError("worker_urls cannot be empty.")
        self.workers = [WorkerNode(url) for url in worker_urls]
        self.lock = asyncio.Lock()
        self.cur_index = 0

    async def get_worker(self, strategy: str, exclude: set[WorkerNode] | None = None) -> WorkerNode:
        """Selects a healthy worker (optionally excluding overloaded nodes) using round_robin, least_connections, or weighted EMA routing."""

        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unknown routing strategy: {strategy}")

        excluded = exclude or set()
        async with self.lock:
            healthy_workers = [w for w in self.workers if w.is_healthy]
            if not healthy_workers:
                raise RuntimeError("Cluster failure: No healthy workers available")

            candidates = [w for w in healthy_workers if w not in excluded]
            if not candidates:
                candidates = healthy_workers

            if strategy == "round_robin":
                worker = candidates[self.cur_index % len(candidates)]
                self.cur_index += 1
            elif strategy == "least_connections":
                worker = min(candidates, key=lambda w: (w.active_connections, w.total_processed))
            else:
                worker = min(candidates, key=lambda w:
                (0 if (w.total_processed == 0 and w.active_connections == 0) else 1,
                 (w.active_connections + 1) * w.avg_latency_ms, w.total_processed))

            worker.active_connections += 1
            return worker

    async def acquire_worker(self, worker: WorkerNode) -> None:
        """Increments a specific worker's active connection count for sticky-routed MapReduce phases."""
        async with self.lock:
            worker.active_connections += 1

    async def release_worker(
            self,
            worker: WorkerNode,
            measured_latency_ms: float,
            succeeded: bool = True,
            work_units: float = 1.0,
    ) -> None:
        """Decrements active connections and updates the worker's work-normalized EMA latency on successful requests."""
        async with self.lock:
            worker.active_connections = max(0, worker.active_connections - 1)
            if succeeded:
                normalized_latency = max(0.1, measured_latency_ms / max(0.01, work_units))
                if worker.total_processed == 0:
                    worker.avg_latency_ms = normalized_latency
                else:
                    worker.avg_latency_ms = (0.8 * worker.avg_latency_ms) + (0.2 * normalized_latency)
                worker.total_processed += 1

    async def mark_unhealthy(self, worker: WorkerNode) -> None:
        """Marks a failed worker as unhealthy so new requests are temporarily routed around it."""
        async with self.lock:
            worker.is_healthy = False

    async def mark_healthy(self, worker: WorkerNode) -> None:
        """Restores a recovered worker back into the active routing pool."""
        async with self.lock:
            worker.is_healthy = True

    async def get_unhealthy_workers(self) -> List[WorkerNode]:
        """Returns a snapshot list of currently unhealthy workers for background heartbeat probing."""
        async with self.lock:
            return [w for w in self.workers if not w.is_healthy]

    async def get_cluster_status(self) -> list[dict]:
        """Returns a serialized health and load metrics snapshot for all workers in the cluster."""
        async with self.lock:
            return [
                {
                    "url": w.url,
                    "is_healthy": w.is_healthy,
                    "active_connections": w.active_connections,
                    "avg_latency_ms": round(w.avg_latency_ms, 2),
                    "total_processed": w.total_processed,
                }
                for w in self.workers
            ]