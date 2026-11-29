"""Finetuning heads: turn an encoder into a classifier.

A finetuning head is an nn.Module that holds `self.encoder` and has:
    class_scores(values, observed)      -> one score per class (batch, classes)
    forward(values, observed, labels)   -> (loss, baseline_loss)

To add one: write a file in this folder, then add it to FINETUNING_HEADS in
models/model_assembly_from_recipes.py.
"""
