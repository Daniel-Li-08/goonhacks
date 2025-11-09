# Feature Suggestions and Prioritization

This document lists concrete features you can add to the project, grouped by priority and estimated effort. Use it as a checklist for next work.

High Priority (quick wins, low risk)
- README.md (added)
- requirements.txt (added)
- .gitignore (added)
- Basic logging and /health endpoint (added)
- TTS module and ENABLE_TTS env var (added)
- Example test script to POST images (added)

Immediate next (worth implementing now)
- Annotated image endpoint option: return the annotated image or a JSON with a URL and confidence summary. Add `?annotate=true` or a separate `/annotated` route.
- Save detections to a small SQLite DB (timestamp, filename, detections JSON, model, latency).
- Add model selection/config via `.env` or `config.yaml` (select yolov8n/m/l or custom path).
- Add basic unit/integration tests for Flask endpoints and TTS wrapper.

Short-term (nice to have)
- Simple web UI improvements: allow selecting model, toggle TTS, choose annotate on/off.
- Add an explicit endpoint to speak a custom message or to repeat the last detection (e.g., `POST /speak`).
- Add rate limiting (Flask-Limiter) and request size checks.
- Add OpenAPI/Swagger docs (Flasgger or switch to FastAPI for automatic docs).

Medium-term (some effort)
- Background job queue (RQ/Celery) for heavy detections and resilience.
- Add a Dockerfile and docker-compose for local dev.
- Add GitHub Actions for lint/tests and Docker image build.
- Add unit tests with pytest and integration tests that run the Flask app in test mode.

Advanced / ML ops
- Model optimization: convert to ONNX and provide quantized models or TensorRT variants.
- Hot-swap model weights without restarting server; provide model-upload endpoint.
- Add metrics with Prometheus (latency, FPS, detections per class) and Grafana dashboard.
- Add authentication for API endpoints (API key or JWT) and secure endpoints for model upload.

Edge & Raspberry Pi-specific
- Pi client improvements: reconnection/backoff, adaptive resolution, battery-aware behavior.
- Add hardware accelerator support (Coral, NCS) with adapter hooks and fallback.
- Provide lightweight model (yolov8n) as default on Pi, heavier models on servers.

Privacy & governance
- Add face-blur option or automatic redaction before storing or sharing images.
- Add retention policy: delete images older than N days and purge DB entries.

Suggested immediate implementation plan
1. Add SQLite persistence for detections + small schema and a simple `/detections/history` endpoint.
2. Add an `/annotated` route or `?annotate=true` query to `/processed` to return annotated images (already saved to `processed_images`).
3. Add pytest tests that at minimum check `/health`, `/detections`, `/upload` (uploads a small dummy image), and TTS wrapper behavior.
4. Add a Dockerfile and GH Actions workflow (lint + tests) as follow-ups.

If you want, I can implement items 1–3 now (SQLite persistence, annotated route, and tests). Which would you like to start with?