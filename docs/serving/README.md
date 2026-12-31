# Online serving

<a id="api-server"></a>
<a id="choose-an-endpoint"></a>

Serve OneRec with [HTTP Beam completions](completions.md) via
`POST /v1/completions` or [experimental gRPC](grpc.md) for tokenized requests.

## Start and verify the server

To launch OneRec HTTP, follow the
[OneRec server example](../../examples/online_serving/beam_search/README.md#prepare-a-persistent-service)
for catalog and startup setup. Check readiness and retrieve the model name
after startup.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
```

## Deployment and monitoring

- [Inspect serving metrics](#read-prometheus-metrics).
- [Update model weights or the catalog](../user_guide/weight_update.md#serving-prerequisites)
  through a gRPC service with an HTTP management listener. The HTTP
  inference entrypoint does not enable these update endpoints.

### Read Prometheus metrics

After the HTTP server is ready, inspect its native vLLM metrics:

```bash
curl --fail http://127.0.0.1:8000/metrics
```

For end-to-end Beam latency and HTTP throughput, use the
[benchmark guide](../benchmarking/throughput.md). Historical phase counters
are covered under [benchmark compatibility](../benchmarking/throughput.md#benchmark-compatibility-with-older-servers).

### Independent HTTP replicas

Start one server per replica on a separate port with a disjoint set of devices.
Use the same model revision, tokenizer and catalog on each server. Keep
`data_parallel_size=1` inside each engine. Each replica owns its KV cache.
For four devices, compare four TP1 endpoints, two TP2 endpoints or one TP4
endpoint where the model and backend support the chosen TP size. Route to the
endpoint for the entire TP group. All prompts in one
[`POST /v1/completions` request](completions.md#request) stay together.

Use `ReplicaRouter` from `vllm_gr.entrypoints.serve.replica_routing` as in
the [asyncio proxy example](../../examples/online_serving/beam_search/replica_routing.py).
Share one instance per event loop. It tracks outstanding requests per endpoint
and breaks ties by the supplied cached token counts. Give each request
a unique ID and pass the current healthy endpoints to `router.forward`. The
`send` coroutine must keep the upstream HTTP exchange open until the last
response byte and close it on cancellation. A downstream disconnect can cancel
the forwarding task or call `router.cancel(request_id)`. Both reach the original
exchange even after a health change. Propagate upstream failures to the caller.
Replaying a partially completed request elsewhere could duplicate results.

By default the proxy chooses the shortest queue, counting both waiting and
running requests seen by this proxy. If the proxy has reliable prefix cache
information for this prompt, pass `cached_tokens` keyed by endpoint. The longest
reusable prefix wins among equally loaded replicas. Omit stale hints after
eviction, restart or model changes. To compare the policies, replay the same
arrival trace with and without hints and count correct responses delivered
within the deadline, including queue time.
