# Threat model: MindRouter
<!-- threat-model-format: 1 -->

## System
MindRouter is a self-hosted AI inference gateway that load-balances chat, image, video, 3D-mesh, voice, OCR, and search traffic across a cluster of vLLM/Ollama GPU nodes, exposing OpenAI/Anthropic/Ollama-compatible APIs plus a web dashboard (backend/app, FastAPI). It ships as a docker-compose stack behind nginx (app + mariadb x2 + redis); GPU-node sidecar, mesh-worker, video-worker, dlp_service, clairic_service, clef_service, and matting_service are separate deployed services that talk to the backend over shared-secret HTTP. Operated by institutional operators (University of Idaho RCDS (assumed from SECURITY.md/README) for campus users). Does not ship: tests/, bench scripts (chat_bench.py, stress.py, production_test.py, imgbench.py), dlp_harness (local eval tooling), agentic_ai/ (client-side integrations), docs/.

## Principals
- P1 Anonymous internet user: unauthenticated visitors. Controls: public endpoints (/login, /, /blog, /api/cluster/*), login credentials, SSO/OAuth callback params. Trusted for: nothing.
- P2 Authenticated user (API key): institutional users calling inference APIs. Controls: request bodies, prompts, uploads, model selection. Trusted for: their own key's group/quota identity.
- P3 Authenticated dashboard user (session cookie): same people via web chat/gallery/admin-request UI. Controls: form posts, uploads, session cookies. Trusted for: session identity.
- P4 Administrator: user whose group has is_admin. Controls: everything P3 plus node/backend registration, DLP config, user/key/quota management, paid-key approval, masquerade. Trusted for: full platform control.
- P5 Registered application (scoped key + Entra id_token): third-party apps (apps_api). Controls: app slug, user identity tokens for session provisioning. Trusted for: provisioning keys only for users of their own app (assumed: apps are trusted with limited blast radius).
- P6 MindRouter backend as sidecar client: calls sidecar on GPU nodes. Controls: model pull/delete requests (model name, ollama_url). Trusted for: holding SIDECAR_SECRET_KEY (assumed).
- P7 GPU-node operator/host: runs the sidecar, vLLM/Ollama, mesh/video workers on cluster nodes. Controls: node responses, backend URLs registered with the gateway, worker software. Trusted for: node hardware and local services (assumed).
- P8 Internal service callers: backend as client to dlp/clairic/clef/matting/mesh/video workers. Controls: scan payloads, generation jobs, artifacts fetched back. Trusted for: shared worker keys.
- P9 SSO identity provider (Azure AD/Entra, OIDC, SAML): authenticates users. Controls: id_tokens/assertions. Trusted for: user identity and group/role mapping (assumed).
- P10 Central billing department: receives the monthly paid-usage email report (docs/billing.md). Trusted for: receiving billing data (assumed).

## Assets
- A1 User prompts, responses, uploads, conversations, and audit logs: exposure or tampering reveals research/PII and breaks institutional privacy.
- A2 API keys and session cookies: forgeable credentials grant unauthorized inference, quota drain, or admin access.
- A3 Platform availability: a gateway outage or GPU-worker exhaustion denies the institution's AI service.
- A4 Database, Redis, MariaDB archives: full user/usage/key disclosure if reached without credentials.
- A5 Paid-usage ledger and billing report: falsified costs or misdirected billing data cause financial error.
- A6 DLP enforcement path: bypassed screening lets sensitive data leave the platform undetected.
- A7 GPU nodes and backends: hijacked or malicious nodes serve tampered inference or pivot into the cluster network.
- A8 Operator configuration (SECRET_KEY, worker keys, SSO secrets): compromise defeats all authentication.

## Wanted
- W1 Authentication/authorization bypass or privilege escalation (user->admin, key-scope escape). Where: S1, S2, S3. Why: keys and sessions are the only identity on every surface. (assumed)
- W2 Prompt/audit/exfiltration disclosure across users (IDOR on conversations, attachments, images, videos, meshes, audit search). Where: S1, S2, S3, S9. Why: prompts are sensitive institutional data. (assumed)
- W3 Injection into admin-controlled rendering or scanning (admin DLP regex rules, blog HTML, email templates, template XSS). Where: S3, S9. Why: admins and all readers render these. (assumed)
- W4 SSRF / internal-network pivoting via attacker-influenced URLs (image URLs, ollama_url, worker URLs). Where: S1, S6, S8. Why: nodes reach HPC-adjacent networks (docs/ip-forwarding-security.md). (assumed)
- W5 Quota/billing abuse: burning other users' budgets, calling paid models without an approved paid key, ledger tampering. Where: S1, S3. Why: paid models cost real money (docs/billing.md). (assumed)
- W6 DLP bypass on the scan path. Where: S8. Why: A6. (assumed)
- W7 Denial of service through authed paths (argon2 verify flood, queue exhaustion, unbounded uploads) despite rate limits not being enforced (SECURITY.md Known Limitations). Where: S1, S2, S3. Why: shared institutional capacity. (assumed)

## Not wanted
(no document states an explicit out-of-scope list; SECURITY.md's "Known Limitations" — unenforced RPM limits, no CSRF tokens, no app-level security headers, static session salt — are acknowledged gaps rather than stated non-goals)

## Validation
- V1 A finding must show a concrete request (method, path, headers/body) that crosses the stated invariant, with the enforcing symbol identified and the bypass demonstrated, not just a missing header.
- V2 For authn/z findings: show a key/session/token accepted that should be rejected (revoked, expired, wrong scope, wrong app namespace, deactivated user).
- V3 For injection findings: show the payload reaching a sink (template render, regex compile, SQL, subprocess, filesystem path) in the code path, not merely unescaped in a template source.
- V4 For SSRF findings: show an attacker-controlled URL field reaching an outbound fetch with no effective guard (url_guard.py, image_matting.validate_server_url).
- V5 Findings in known limitations (rate limiting, CSRF tokens, security headers) are reported only when the gap has a demonstrated impact beyond what SECURITY.md documents.

## Surfaces
### S1 Public API (OpenAI/Anthropic/Ollama dialects + media + search)
- paths: `backend/app/api/v1_openai.py`, `backend/app/api/anthropic_api.py`, `backend/app/api/ollama_api.py`, `backend/app/api/responses_api.py`, `backend/app/api/video_api.py`, `backend/app/api/mesh_api.py`, `backend/app/api/voice_api.py`, `backend/app/api/extract_api.py`, `backend/app/api/decisions_api.py`, `backend/app/api/search_api.py`, `backend/app/api/conversations_api.py`, `backend/app/api/models_api.py`, `backend/app/api/me_api.py`
- reached by: P2, P5
- input: chat/completion/embedding/rerank/OCR bodies, prompts, image uploads and URLs, video/mesh job params, audio files, search queries
- invariants:
  - I1 Every inference route requires a valid, active, non-expired key with inference scope. Enforced: `backend/app/api/auth.py` `authenticate_request` / `require_scope`.
  - I2 Token quota and RPM are enforced before enqueue. Enforced: `backend/app/core/quota_budget.py` `is_over_budget`; `backend/app/core/redis_client.py` `check_rpm` (fallback `backend/app/security/rate_limits.py` `check_rpm_local`).
  - I3 Billable models are callable only by admin-approved paid keys. Enforced: `backend/app/services/inference.py` paid-key gate (Model.is_billable / api_key.is_paid check).
  - I4 Fetched image URLs must pass the SSRF guard. Enforced: `backend/app/core/url_guard.py` `image_url_reason`.
  - I5 App-provisioned keys cannot provision for other apps. Enforced: `backend/app/api/apps_api.py` `create_app_session` namespace check (caller_key.app_id == app.id).
- sinks: proxy to vLLM/Ollama backends, scheduler enqueue, file writes (artifacts), outbound fetch (image URLs, search providers), DLP scan calls, email send.
### S2 Admin API (node/backend/queue/audit/users/quota)
- paths: `backend/app/api/admin_api.py`
- reached by: P4, P6
- input: backend/node registration payloads, model pull/delete targets, audit search filters, user/quota edits
- invariants:
  - I6 Mutating admin routes require the admin role; read routes accept admin or auditor. Enforced: `backend/app/api/auth.py` `require_admin`, `require_admin_read` (used as Depends in admin_api.py).
  - I7 Sidecar model operations are key-gated. Enforced: `sidecar/gpu_agent.py` `verify_sidecar_key` (X-Sidecar-Key, secrets.compare_digest).
- sinks: ollama pull/delete on nodes, backend DB rows, audit log queries, email notifications.
### S3 Dashboard (session-cookie web UI)
- paths: `backend/app/dashboard/routes.py`, `backend/app/dashboard/chat.py`, `backend/app/dashboard/images.py`, `backend/app/dashboard/video.py`, `backend/app/dashboard/mesh.py`, `backend/app/dashboard/dlp_routes.py`, `backend/app/dashboard/email_routes.py`, `backend/app/dashboard/apps_routes.py`, `backend/app/dashboard/blog.py`, `backend/app/dashboard/azure_auth.py`
- reached by: P1, P3, P4
- input: login form, SSO callbacks, chat messages/uploads, image/video/mesh gallery actions, DLP config forms, blog posts, email campaigns, paid-key/quota requests
- invariants:
  - I8 Session cookies are HMAC-signed and revalidated against active users. Enforced: `backend/app/core/session_guard.py` `SessionDeactivationMiddleware` / `_cookie_user_id` (itsdangerous URLSafeTimedSerializer with SECRET_KEY).
  - I9 Cross-origin form posts are rejected (except SAML ACS). Enforced: `backend/app/core/csrf.py` `CSRFOriginMiddleware`.
  - I10 Dashboard mutations require an active session user; admin pages require admin/auditor. Enforced: `backend/app/dashboard/chat.py` `get_session_user_id`; `backend/app/dashboard/dlp_routes.py` `_require_admin` / `_require_admin_read`.
  - I11 Uploaded chat files are size- and extension-checked. Enforced: `backend/app/dashboard/chat.py` `chat_upload` (chat_upload_max_size_mb, chat_upload_allowed_extensions).
  - I12 DLP regex rules are compiled/validated before any config write. Enforced: `backend/app/dashboard/dlp_routes.py` `parse_regex_rules`.
- sinks: Jinja2 templates (XSS), attachment/artifact files on disk, bulk email send, paid_usage ledger writes, masquerade context.
### S4 SSO (Azure AD / OIDC / SAML)
- paths: `backend/app/dashboard/azure_auth.py`, `backend/app/dashboard/sso/oidc.py`, `backend/app/dashboard/sso/saml.py`, `backend/app/dashboard/sso/registry.py`, `backend/app/security/entra_tokens.py`
- reached by: P1, P9
- input: OAuth state/redirect params, authorization codes, id_tokens, SAML assertions
- invariants:
  - I13 OAuth state is cookie-bound and validated on callback; redirects are pinned to configured issuer origins. Enforced: `backend/app/dashboard/sso/oidc.py` `begin_login` / `validate_state`; `backend/app/dashboard/azure_auth.py` `azure_callback` cookie-state check.
  - I14 Group/role mapping is applied to provisioned users (JIT). Enforced: `backend/app/dashboard/azure_auth.py` `find_or_create_azure_user` (assumed: mapping table reviewed).
- sinks: local user/session creation, group assignment, admin-role assignment.
### S5 Public status & telemetry endpoints
- paths: `backend/app/api/health.py`, `backend/app/api/telemetry_api.py`
- reached by: P1
- input: time-range params, backend/gpu ids
- invariants:
  - I15 /healthz, /readyz, /status, /api/cluster/* are intentionally unauthenticated and publish only aggregate catalog/token data. Enforced: `backend/app/api/health.py` `cluster_status` / `cluster_total_tokens`.
- sinks: Redis/DB reads, JSON responses.
### S6 GPU sidecar agent
- paths: `sidecar/gpu_agent.py`, `sidecar/mindrouter-sidecar-nginx.conf`
- reached by: P6, P7
- input: X-Sidecar-Key header, ollama model names, ollama_url, GPU telemetry reads
- invariants:
  - I16 Startup fails without SIDECAR_SECRET_KEY; every mutating route compares the key in constant time. Enforced: `sidecar/gpu_agent.py` `verify_sidecar_key`, module-level fail-fast.
- sinks: NVML reads, httpx calls to local Ollama (/api/pull, /api/delete), background pull tasks.
### S7 GPU inference workers (mesh-worker, video-worker)
- paths: `mesh-worker/app.py`, `mesh-worker/worker.py`, `video-worker/app.py`, `video-worker/worker.py`
- reached by: P8, P7
- input: X-Worker-Key header, generation job payloads, prompt/keyframe inputs, artifact fetches
- invariants:
  - I17 Job submit/status/content routes require the worker key (constant-time); empty configured key disables auth only in the documented rollout window. Enforced: `mesh-worker/app.py` `require_worker_key`; `video-worker/app.py` `require_worker_key`.
- sinks: GPU engine execution, artifact files on worker disk, GLB/preview video responses.
### S8 Auxiliary ML services (dlp, clairic, clef, matting)
- paths: `dlp_service/server.py`, `clairic_service/server.py`, `clef_service/server.py`, `matting_service/server.py`, `backend/app/services/dlp_scanner.py`, `backend/app/services/image_matting.py`
- reached by: P8
- input: X-Worker-Key or Bearer key, text to scan, documents/images to extract/matte
- invariants:
  - I18 Services fail closed when no key is configured; requests compare the shared key in constant time. Enforced: `dlp_service/server.py` `_authorized`; `clairic_service/server.py`, `clef_service/server.py`, `matting_service/server.py` api_key check (`allow_no_auth` must be explicit).
  - I19 Backend-side matting server URLs are validated before use. Enforced: `backend/app/services/image_matting.py` `validate_server_url`.
- sinks: GLiNER/torch model inference, file reads of uploaded media, response payloads returned to the gateway.
### S9 Background jobs & scheduled tasks
- paths: `backend/app/core/scheduler/policy.py`, `backend/app/services/dlp_worker.py`, `backend/app/services/billing_report.py`, `backend/app/services/api_key_reminders.py`, `backend/app/services/retention.py`
- reached by: P4 (config), P10 (billing report recipient)
- input: scheduler config, DLP config rows, retention settings, SMTP config from DB
- invariants:
  - I20 Post-hoc DLP queue is bounded and drops are counted. Enforced: `backend/app/services/dlp_worker.py` `_dlp_queue` (maxsize=10_000), `_queue_dropped_total`.
  - I21 Monthly billing report is claimed once per period before send. Enforced: `backend/app/services/billing_report.py` `_claim_period`.
  - I22 Retention dumps are permission-restricted and exclude the paid_usage ledger. Enforced: `backend/app/services/retention.py` (dump chmod handling; docs/billing.md "never touched by retention").
- sinks: SMTP send (aiosmtplib), DB deletes, JSONL dump files.
### S10 MCP servers (streamable HTTP + legacy SSE)
- paths: `backend/app/api/mcp_server.py`, `backend/app/api/mcp_proxy.py`, `backend/app/mcp_entrypoint.py`
- reached by: P2
- input: MCP protocol messages over SSE/HTTP, API key in headers
- invariants:
  - I23 Both transports resolve identity through the same key verifier and post-verify gate. Enforced: `backend/app/api/mcp_server.py` `_resolve_auth` (verify_api_key + api_key_rejection_reason).
- sinks: web_search tool (outbound search provider calls), inference under the caller's identity.
### S11 Deploy & edge (nginx, compose, Dockerfile, systemd units)
- paths: `nginx/nginx.conf`, `docker-compose.yml`, `docker-compose.prod.yml`, `Dockerfile`, `deploy/apache-mindrouter.conf`, `sidecar/deploy_sidecars.sh`, `*/deploy/*.service`, `scripts/init_db.sql`
- reached by: P1 (edge traffic), P4/P7 (operators)
- input: TLS certs, env files (.env.prod), published ports, volume mounts
- invariants:
  - I24 In production only nginx publishes 80/443; app, mariadb, redis have no host ports, and redis requires a password. Enforced: `docker-compose.prod.yml` (no ports on app/mariadb/redis; `--requirepass ${REDIS_PASSWORD:?}`).
  - I25 Edge caps request bodies at 50m. Enforced: `nginx/nginx.conf` `client_max_body_size`.
- sinks: TLS termination, proxying to app, volume-backed data dirs (/data/artifacts, /data/chat_files).

## Global invariants
- G1 Raw API keys are never stored; only SHA-256-normalized Argon2 hashes. Enforced: `backend/app/security/api_keys.py` `generate_api_key` / `verify_api_key`.
- G2 Passwords are Argon2-hashed. Enforced: `backend/app/security/password_hash.py` `hash_password` / `verify_password`.
- G3 All filesystem artifact paths are resolved under a root before write/serve. Enforced: `backend/app/core/pathsafe.py` `resolve_under`.
- G4 CORS origins are restricted by configuration. Enforced: `backend/app/main.py` CORSMiddleware setup (CORS_ORIGINS setting).