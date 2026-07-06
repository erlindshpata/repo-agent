# Lightweight sandbox image for running the test bed's pytest suite in
# isolation. pytest is baked in so test runs need no network access
# (the sandbox tool runs containers with network_mode="none").
#
# Build once before running the agent:
#   docker build -t repo-agent-sandbox -f sandbox.Dockerfile .
FROM python:3.11-slim

RUN pip install --no-cache-dir pytest

# The test_bed directory is bind-mounted at runtime to /app.
WORKDIR /app

CMD ["pytest", "-q", "--tb=short"]
