"""Backbones: turn tokens into encoded tokens.

A backbone is an nn.Module with:
    forward(tokens, present)   tokens (batch, token_count, width); present (batch, token_count) bool
                               -> encoded tokens of the same shape, zero where `present` is False

Tokens that are not present must not influence the others: that is what lets a
pretraining objective hide part of a curve.

To add one: write a file in this folder, then add it to BACKBONES in
models/model_assembly_from_recipes.py.
"""
