# ragkit/metrics.py
try:
    from prometheus_client import Counter, Histogram, start_http_server
except Exception:  # metrics optional
    Counter = Histogram = None
    def start_http_server(*args, **kwargs): pass  # no-op

QUERIES = Counter("rag_queries_total", "Total RAG questions handled") if Counter else None
QA_LAT  = Histogram("rag_qa_latency_seconds", "QA latency in seconds") if Histogram else None

def start_metrics(port: int | None):
    if port and QA_LAT is not None:
        start_http_server(int(port))
