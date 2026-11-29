"""Frontends: turn the model input into tokens.

A frontend is an nn.Module with:
    token_count, width, numbers_per_token      attributes
    forward(values, observed)                  -> tokens (batch, token_count, width),
                                                  has_data (batch, token_count) bool
    reconstruction_targets(values, observed)   -> what a pretraining objective should rebuild per
                                                  token (batch, token_count, numbers_per_token),
                                                  and which of those numbers are real measurements

To add one: write a file in this folder, then add it to FRONTENDS in
models/model_assembly_from_recipes.py.
"""
