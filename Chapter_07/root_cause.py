# root_cause.py
from dowhy import gcm

def root_causes(scm, target: str,
                anomalous_rows) -> list[tuple[str, float]]:
    """Rank nodes by their contribution to the anomaly in
    `target` for the given rows (e.g. the incident window)."""
    scores = gcm.attribute_anomalies(
        scm, target_node=target, anomaly_samples=anomalous_rows)
    mean = {node: float(v.mean()) for node, v in scores.items()}
    return sorted(mean.items(), key=lambda kv: -kv[1])

# e.g. root_causes(service_scm, "api_latency", incident_df)
# -> [("db_latency", 2.9), ("request_rate", 0.4), ...]
