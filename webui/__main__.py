"""Start the web UI: ``python -m webui [--host 127.0.0.1] [--port 7860]``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:  # so longcat_video imports work from any cwd
    sys.path.insert(0, str(REPO))


def build(args) -> "tuple":
    from .jobs import JobStore, Worker
    from .server import create_app
    from .spec import build_modes

    modes = build_modes()
    out = Path(args.output_dir)
    store = JobStore(out)

    if args.fake:
        from .backend import FakeBackend

        backend = FakeBackend(step_delay=0.2, steps=12)
    else:
        from .backend import GpuBackend
        from .models import avatar_checkpoint_problem, base_checkpoint_problem

        avatar_ckpts = {"avatar-v1.0": Path(args.avatar_ckpt_v1_0), "avatar-v1.5": Path(args.avatar_ckpt_v1_5),
                        "avatar-v1.6": Path(args.avatar_ckpt_v1_6)}
        base_problem = base_checkpoint_problem(Path(args.base_ckpt))
        avatar_problems = {v: avatar_checkpoint_problem(v, ck) for v, ck in avatar_ckpts.items()}
        for m in modes:
            if base_problem:  # every mode needs the base text encoder and VAE
                m.enabled, m.disabled_reason = False, base_problem
            elif m.model == "avatar":
                version_field = next(f for f in m.fields if f.name == "model_version")
                for o in version_field.options:
                    if avatar_problems[o["value"]]:
                        o["disabled"], o["reason"] = True, avatar_problems[o["value"]]
                usable = [o["value"] for o in version_field.options if not o.get("disabled")]
                if not usable:
                    m.enabled, m.disabled_reason = False, "no avatar checkpoints found"
                elif version_field.default not in usable:
                    version_field.default = usable[0]
        for v, why in avatar_problems.items():
            if why:
                logging.getLogger("webui").info("%s unavailable: %s", v, why)
        backend = GpuBackend(Path(args.base_ckpt), avatar_ckpts, out / "_tmp")

    if args.unload_after is not None:  # an explicit flag wins over the value saved from the UI
        store.save_settings(unload_after_min=args.unload_after)
    unload_min = store.settings().get("unload_after_min", 10)
    worker = Worker(store, backend, unload_after=unload_min * 60)
    worker.start()
    return create_app(store, worker, modes), store, worker


def main() -> None:
    w = REPO / "weights"
    ap = argparse.ArgumentParser(prog="python -m webui", description="LongCat-Video web UI")
    ap.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to allow other machines (no authentication!)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--output-dir", default=str(REPO / "outputs_webui"), help="Where jobs and videos are stored")
    ap.add_argument("--base-ckpt", default=str(w / "LongCat-Video"))
    ap.add_argument("--avatar-ckpt-v1.0", dest="avatar_ckpt_v1_0", default=str(w / "LongCat-Video-Avatar"))
    ap.add_argument("--avatar-ckpt-v1.5", dest="avatar_ckpt_v1_5", default=str(w / "LongCat-Video-Avatar-1.5"))
    ap.add_argument("--avatar-ckpt-v1.6", dest="avatar_ckpt_v1_6", default=str(w / "LongCat-Video-Avatar-1.6"))
    ap.add_argument("--unload-after", type=float, default=None, metavar="MINUTES",
                    help="Free GPU memory after the queue has been empty this long (default 10; 0 keeps the model "
                         "loaded). Also settable in the UI; the last value is remembered.")
    ap.add_argument("--fake", action="store_true", help="Simulate generation without a GPU (for UI development)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    app, _, _ = build(args)
    print(f"\n  LongCat-Video web UI: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
