"""gunicorn's settings. Where it listens comes from the environment, the same variables server.py reads
for its access rules (auth.py): STT_HOST beyond loopback only with a token."""
import os

bind = f"{os.environ['STT_HOST']}:{os.environ['STT_PORT']}"
# A long recording takes as long as it takes.
timeout = 0
# One worker with four threads: a single model per device, and the health check answers during a transcription.
# A POST /warm holds its thread for the whole load (seconds, a first Parakeet download minutes), and meanwhile the
# other machine's /health probes (300 ms limit) and a transcription must still get through.
workers = 1
threads = 4
