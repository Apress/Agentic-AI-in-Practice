# Chapter 11: Real-World Applications

| Listing | File | Description |
|---|---|---|
| Listing 11.1 | `scholar_tools.py` | Scholarly search tools with stable identifiers: Semantic Scholar and arXiv |
| Listing 11.2 | `screening.py` | Dual-agent screening against explicit criteria, with disagreement routing and Cohen's kappa |
| Listing 11.3 | `evidence.py` | Evidence table extraction and row-grounded synthesis with mechanical citation checking |
| Listing 11.4 | `citation_verifier.py` | Citation verifier: resolve each reference by DOI or arXiv id and compare metadata |
| Listing 11.5 | `causal_features.py` | Causal feature selection with the PC algorithm: keep features adjacent to the attack label |
| Listing 11.6 | `ddos_triage.py` | DDoS triage agent: read-only investigation tools and a typed incident report with a proposed plan |
| Listing 11.8 | `mitigation_gate.py` | Mitigation gate: blast-radius policy, human approval, automatic expiry, and audit |
| Listing 11.9 | `ap_pipeline.py` | Invoice extraction schema and deterministic validation and three-way matching |
| Listing 11.10 | `ap_exceptions.py` | Exception agent and idempotent ERP posting: the agent explains and drafts; code posts; humans approve |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `security` (prompt-injection detection and sanitisation, Listing 2.9 in Chapter 2)
