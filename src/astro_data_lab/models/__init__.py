"""Model components, one folder per kind. model_assembly_from_recipes.py lists them all by name.

    frontends/                 model input -> tokens
    backbones/                 tokens -> encoded tokens
    pretraining_objectives/    wrap an encoder (frontend + backbone) and return a pretraining loss
    finetuning_heads/          wrap an encoder and return a classification loss
    architecture_recipes/      YAML: which frontend and backbone make up an encoder
"""
