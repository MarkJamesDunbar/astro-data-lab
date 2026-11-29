"""Pretraining objectives: learn from curves without labels.

A pretraining objective is an nn.Module that holds `self.encoder` and has:
    forward(values, observed, labels)   -> (loss, baseline_loss). `labels` is ignored.

baseline_loss is the loss of a trivial prediction, so that
skill = 1 - loss / baseline_loss means the same for every objective:
0 = learned nothing, 1 = perfect.

To add one (WavLM-style, JEPA-style, ...): write a file in this folder, then add it to
PRETRAINING_OBJECTIVES in models/model_assembly_from_recipes.py.
"""
