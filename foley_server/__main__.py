"""Start the server: `python3 -m foley_server --port 8080 [--host 127.0.0.1]`.

The weights are fetched and loaded in the background; /health answers at once (README, "Readiness").
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(prog="foley_server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("FOLEY_PORT", "8080")))
    # 0.0.0.0 inside the container, so Docker can publish the port (GPM's agent binds it to the
    # machine's loopback). On a rented machine GPM reaches the port over its SSH forward, so the
    # build's `start` can say --host 127.0.0.1 and nothing listens on the machine's network.
    parser.add_argument("--host", default=os.environ.get("FOLEY_HOST", "0.0.0.0"))
    # Hold /health at 503 until the model is loaded. The image's CMD says it, for GPM's owned
    # machines, whose agent takes /health 200 as the build loaded; a rented machine's `start` leaves
    # it out, since GPM gives a rented server 10 minutes to first answer /health (README, "Readiness").
    parser.add_argument("--health-after-load", action="store_true")
    args = parser.parse_args()

    import uvicorn

    from .app import Settings, create_app
    from .model import HunyuanFoley

    settings = Settings.from_env()
    if args.health_after_load:
        settings.health_after_load = True
    uvicorn.run(create_app(HunyuanFoley(), settings), host=args.host, port=args.port, log_level="info",
                access_log=False, timeout_keep_alive=75)


if __name__ == "__main__":
    main()
