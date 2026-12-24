# Notes

## Distributed setup (router + workers)

Run several copies of the inference server as workers, with a small Odin router in front.

```
client
  ↓
router      :8080
  ↓
worker A    :8081
worker B    :8082
worker C    :8083
```

What exists:
- One binary with 2 modes: `worker <port>` and `router <port> <worker ports...>` (no model). Ports are fixed at startup, all on 127.0.0.1.
- The router forwards raw bytes, so SSE streams pass through unchanged.
- It counts active requests per worker (under a mutex) and picks the least active one. Ties go to the first.
- A request with `x-conversation-id` is sticky: the id is hashed to one worker (prompt cache).
- The worker answers `GET /health`, but the router never calls it.

What's missing: a dead worker gives 502 and stays in rotation, and its sticky chats keep going to it.

Next, in order:
1. Health checks: stop picking dead workers.
2. Retries and timeouts: if the dial fails, try another worker. Never retry after bytes have reached the client. A hung worker should not hang the client.
3. Backpressure: the worker's queue has no limit. Cap it, return 503 when full, and let the router try another worker.
4. Metrics: expose queue depth and timings on each worker, and collect them in one place.
5. Registration: workers announce themselves to the router. Matters most with more than one machine.

First exercise: the router checks `GET /health` on each worker every second and skips the ones that fail. A sticky chat whose worker is down goes to another one (it loses the cache, not the chat). No healthy worker means 503. Done when you can kill worker A, still get answers (sticky chats too), restart it and see it take requests again.

Warning for this machine (RTX 3090, 24 GB):
- Each worker loads its own model copy: an estimated 2.5 GB (1.7 GB weights + 448 MiB KV + 300 MiB compute). 3 workers fit.
- All workers share 1 GPU and its memory bandwidth. Each worker reads the weights on its own, so 2 workers with 4 slots each should give **less** total tok/s than 1 worker with 8 slots (estimate). Measure this. `src/bench` has no `main` yet, and 8 slots means changing `N_SEQ` (4 today).
- So on 1 GPU this is a learning exercise for the distributed parts, not a speed-up. Real gains need more GPUs or more machines.
