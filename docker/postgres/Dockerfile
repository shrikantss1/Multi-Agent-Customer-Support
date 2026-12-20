# Postgres for the assistant's persistence: LangGraph checkpoints (conversation
# snapshots) and the long-term memory store. The tables are created by the app
# on startup (PostgresSaver.setup / PostgresStore.setup), so no schema is baked in.
FROM postgres:17-alpine

# Connection defaults. Override them at run time (see docker-compose.yml / .env).
ENV POSTGRES_DB=music_assistant \
    POSTGRES_USER=assistant

# POSTGRES_PASSWORD is deliberately not set here: the image refuses to start
# without one, so a default password is never baked in.

HEALTHCHECK --interval=5s --timeout=3s --retries=10 \
  CMD pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB" || exit 1
