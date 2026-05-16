#!/usr/bin/env python
import importlib
m = importlib.import_module("megatron.core.optimizer.muon")
print("HAVE_EMERGING_OPTIMIZERS", getattr(m, "HAVE_EMERGING_OPTIMIZERS", None))
