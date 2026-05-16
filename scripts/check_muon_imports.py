#!/usr/bin/env python
import importlib
import inspect
import sys

modules = [
    "megatron.bridge.recipes.utils.optimizer_utils",
    "megatron.bridge.training.optim",
    "megatron.core.optimizer.muon",
    "bionemo.evo2.run.train",
    "bionemo.evo2.recipes.evo2",
]
print("PY", sys.executable)
for name in modules:
    try:
        mod = importlib.import_module(name)
        print(f"OK {name} file={getattr(mod, '__file__', None)}")
        if name.endswith("optimizer_utils"):
            print("  has distributed_muon_with_cosine_annealing", hasattr(mod, "distributed_muon_with_cosine_annealing"))
        if name.endswith("training.optim"):
            src = inspect.getsource(mod.setup_optimizer)
            print("  setup_optimizer mentions muon", "muon" in src)
        if name.endswith("optimizer.muon"):
            print("  has get_megatron_muon_optimizer", hasattr(mod, "get_megatron_muon_optimizer"))
    except Exception as exc:
        print(f"ERR {name} {type(exc).__name__}: {exc}")
