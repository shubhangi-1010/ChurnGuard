#!/bin/bash
echo ""
echo "  🛡  ChurnGuard — Retention Intelligence Platform"
echo "  ─────────────────────────────────────────────────"
echo ""
echo "  Starting FastAPI backend on http://127.0.0.1:8000"
echo "  Swagger docs → http://127.0.0.1:8000/docs"
echo ""
echo "  Open frontend/index.html in your browser."
echo "  ─────────────────────────────────────────────────"
echo ""
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
