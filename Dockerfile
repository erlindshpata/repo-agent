# Optional image for containerizing the RepoAgent app itself.
#
# NOTE: This is provided for convenience but is NOT wired into
# docker-compose.yml by default. Running the agent inside a container requires
# mounting the host Docker socket (/var/run/docker.sock) so the sandbox tool
# can launch sibling test containers — a real security trade-off. The
# recommended workflow is to run `python main.py` directly on the host (see
# README), where it already has access to the local Docker daemon.
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
