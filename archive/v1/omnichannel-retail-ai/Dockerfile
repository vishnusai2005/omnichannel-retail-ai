FROM node:22-alpine AS web
WORKDIR /ui
COPY frontend/ .
RUN npm ci && npm run build
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir 'numpy<2.3' fastapi uvicorn captum sqlalchemy 'psycopg[binary]'
COPY . .
COPY --from=web /ui/dist frontend/dist
EXPOSE 8765
CMD ["sh","-c","python -m database.store && exec uvicorn backend.main:app --host 0.0.0.0 --port 8765"]
