from __future__ import annotations

import threading


def create_app(checkpoint, device=None):
    from fastapi import Body, FastAPI, HTTPException

    from .infer import Decider

    decider, lock = Decider(checkpoint, device), threading.Lock()
    app = FastAPI(title="gemma-decide")

    @app.post("/decide")
    def decide(body: dict = Body(...)):
        """{"state": ..., "questions": {name: {"type", "instructions", "criteria"}}}"""
        try:
            with lock:
                return decider(body["state"], body["questions"])
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            raise HTTPException(422, f"{type(e).__name__}: {e}")

    @app.get("/health")
    def health():
        return {"ok": True, "device": str(decider.device), **decider.meta}

    return app
