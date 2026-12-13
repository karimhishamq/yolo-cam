"""Teaching a new object inside the detector ("Teach a new object" in the Detect UI).

Record (train + val session) -> select the best frames -> outline (SAM2 seed + propagation) -> review -> SEND the labelled
frames to the company through the update server. Ported from the trainer's data pipeline (store, selection, geom, SAM
worker, propagation, job runner). The company trains the model; the detector receives it later as a normal update.

Rule: nothing in this package imports torch/ultralytics at import time. SAM2 runs ONLY in subprocesses
(app.teach.sam_server for interactive clicks, app.teach.worker for select/propagate jobs), never in the detector's
inference process or thread pool. A test enforces that importing app.server keeps torch out of sys.modules.
"""
