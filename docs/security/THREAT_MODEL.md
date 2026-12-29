# Security Threat Model

Structured threat review covering ingestion, ML artifacts, API serving, dashboard, and container deployment.

| Threat / Category | Attack Vector | Mitigation Implemented | Residual Risk |
|---|---|---|---|
| **T1. Unsafe Deserialization** | Tampered/malicious `pickle` or `joblib` model files achieving RCE on load | Gibberish detector migrated to pure JSON. All model bundle files validated against `manifest.json` SHA-256 checksums before `joblib.load` runs (`RANKER_API_VERIFY_CHECKSUMS=true`). Artifacts mounted read-only (`:ro`) in Docker. | Low if artifact directory is controlled; `joblib.load` still uses pickle internally for sklearn/LightGBM objects (acceptable for signed/checksummed first-party bundles). |
| **T2. Information Disclosure** | Raw exception stack traces, filesystem paths, or internal library versions leaked via HTTP 500 responses | Global exception handlers emit safe generic `ErrorResponse` with `correlation_id`. Detailed stack traces go only to structured JSON logs. `--no-server-header` disables uvicorn banner. | Minimal. |
| **T3. Resource Exhaustion / DoS** | Huge JSON payloads, massive batches, or extreme review strings causing OOM or quadratic CPU stalls | Middleware rejects payloads > `RANKER_API_MAX_REQUEST_BYTES` (2 MB) with HTTP 413; Pydantic enforces `max_length=200` reviews and `max_length=10,000` chars; O(N) scoring removes O(N²) CPU blowup. | No built-in rate limiter (delegate to API gateway / reverse proxy in production). |
| **T4. Input Injection / Schema Tampering** | Supplying `helpful_votes` or extra fields at inference to game rankings; negative ratings; duplicate IDs | Pydantic `ConfigDict(extra="forbid")` rejects unknown/vote fields (HTTP 422). Strict bounds on `rating` `[1,5]`, ISO dates, and `(product_id, review_id)` uniqueness. | Minimal. |
| **T5. Cross-Product Ranking Integrity** | Mixing reviews from distinct products to manipulate relative scores | `InferenceService` rejects mixed-product batches with `MixedProductError` (HTTP 400) unless caller explicitly opts into `group_by_product: true`. | None within API contract. |
| **T6. Container Privilege Escalation** | Running web server as `root` with writable rootfs | Multi-stage Python 3.12-slim Dockerfile runs as non-root `appuser` (UID 10001). `docker-compose.yml` enables `read_only: true`, bounded `/tmp` tmpfs, and `no-new-privileges:true`. | Minimal. |
| **T7. Supply-Chain / Secrets Leakage** | Unpinned vulnerable deps, committed `.env` or tokens | `.gitignore` and `.dockerignore` exclude `.env*`, caches, and raw data. CI runs `bandit -r src app pipelines -ll`. `pip-audit` executed during audit phase. | Dependency ranges should be locked via lockfile in enterprise deployments. |
| **T8. CORS & Security Headers** | Permissive wildcard CORS or clickjacking/MIME sniffing | Explicit allowlist via `RANKER_API_CORS_ORIGINS` (`allow_credentials=False`). Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-Correlation-ID`. | Standard reverse-proxy TLS/HSTS required for internet exposure. |
| **T9. SSRF / External Download** | Non-HTTPS or unsafe ingestion URLs | `download_dataset()` enforces `https://` scheme only; runtime API/dashboard make zero outbound calls except optional user-configured health probe. | Low. |

## Dependency Vulnerability Audit (`pip-audit`, 98 packages)

Executed on 2026-12-29 against the installed `.venv`:

| Package | Version | Advisory ID | Scope | Remediation |
|---|---|---|---|---|
| `lightgbm` | `4.7.0` | `CVE-2026-92786` | Runtime | Upgrade when patched release is published / evaluate fallback `logistic_pairwise` |
| `pillow` | `13.0.0` | `CVE-2026-137940` | Dashboard transitive (via `streamlit`) | Keep API image lean without dashboard extra if not needed; track upstream patch |
| `pyarrow` | `19.0.1` | `PYSEC-2026-113` | Data/training runtime | Upgrade `pyarrow` floor when patched |
| `pytest` | `8.4.2` | `PYSEC-2026-1845` | Dev/CI only (not in Docker runtime) | Upgrade `pytest` in dev extra |

> Note: `bandit -r src app pipelines -ll` reported **0 Medium and 0 High** issues.
