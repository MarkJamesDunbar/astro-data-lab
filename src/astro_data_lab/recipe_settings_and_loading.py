"""Recipes: every setting that exists, and how an experiment is put together.

A recipe is a small YAML file that sits beside the code it configures:

    data/curve_selection_recipes/         which curves to use, and what counts as a positive
    data/input_representation_recipes/    the preprocessing steps that turn a curve into model input
    models/architecture_recipes/          the encoder: one frontend and one backbone
    training/experiment_recipes/          one training run: it names one recipe from each
                                          folder above and holds its own objective,
                                          training and evaluation settings

A recipe is referred to by its file name without `.yaml`:

    experiment = load_experiment("pretrain_masked_autoencoder", ["training.epochs=1"])

Each class below lists the settings one kind of recipe may contain. A setting that is
not listed is an error, so a typo never silently does nothing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

PACKAGE_FOLDER = Path(__file__).parent
CURVE_SELECTIONS_FOLDER = PACKAGE_FOLDER / "data" / "curve_selection_recipes"
INPUT_REPRESENTATIONS_FOLDER = PACKAGE_FOLDER / "data" / "input_representation_recipes"
ARCHITECTURES_FOLDER = PACKAGE_FOLDER / "models" / "architecture_recipes"
EXPERIMENTS_FOLDER = PACKAGE_FOLDER / "training" / "experiment_recipes"


# ---------------------------------------------------------------- the settings

@dataclass(frozen=True)
class CurveSelection:
    """Which curves a run uses, and what counts as a positive. Used by data/curve_selection_and_labelling.py."""
    sectors: list                        # [first, last], inclusive
    stars: str = "all"                   # all | catalogued (stars in a TOI, planet or eclipsing-binary catalogue)
    fraction: float = 1.0                # a fixed share of the stars: 0.05 is the same 5% every time
    task: str = "none"                   # none (no labels, for pretraining) | transit
    # Used when task is none:
    curves_per_epoch: int = 0            # 0 = every training curve on disk
    validation_curves: int = 1000
    # Used when task is transit. A curve is positive when a catalogued signal passes all of these:
    dispositions: list = field(default_factory=lambda: ["PC", "CP", "KP"])
    min_transits_seen: int = 1           # transits that fall on real readings in this sector
    min_predicted_snr: float = 7.1       # catalogue depth against this curve's noise
    min_measured_snr: float = 3.0        # dip measured at the catalogued times
    max_period_days: float | None = None # longest orbit a positive may have; null = no limit
    negatives_per_positive: float = 3.0  # training negatives, redrawn every epoch
    validation_negatives_per_positive: float = 10.0


@dataclass(frozen=True)
class InputRepresentation:
    """What the model sees: preprocessing steps in order. Used by data/preprocessing_steps_and_batching.py."""
    readings: dict                       # {flux: pdcsap | sap, drop_flagged: true | false}
    steps: list                          # each item is a step name, or {step name: {its settings}}


@dataclass(frozen=True)
class Architecture:
    """The encoder: a frontend makes tokens, a backbone encodes them. Used by models/model_assembly_from_recipes.py."""
    width: int                           # size of each token vector, shared by frontend and backbone
    frontend: dict                       # {name: patch_embedding, ...its settings}
    backbone: dict                       # {name: transformer, ...its settings}


@dataclass(frozen=True)
class Training:
    """The optimisation settings. Used by training/training_loop_and_run_records.py."""
    epochs: int = 1
    batch_size: int = 64
    workers: int = 10                    # processes reading and preprocessing curves
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    warmup_steps: int = 200
    seed: int = 0


@dataclass(frozen=True)
class Evaluation:
    """What is measured. Used by training/evaluation_metrics_and_baselines.py."""
    linear_probe_on: str | None = None   # pretraining: a labelled curve selection to probe the frozen encoder on
    false_positive_rates: list = field(default_factory=lambda: [0.01, 0.05])
    bootstrap_resamples: int = 1000      # resamples behind every 95% interval


@dataclass(frozen=True)
class Experiment:
    """One training run. An experiment file sets exactly one of pretraining_objective and finetuning_head."""
    name: str
    start_from: str | None               # a finished run whose encoder weights are loaded first
    recipe_names: dict                   # which recipe file each part came from
    curve_selection: CurveSelection
    input_representation: InputRepresentation
    architecture: Architecture
    pretraining_objective: dict | None   # {name: masked_autoencoder, ...its settings}
    finetuning_head: dict | None         # {name: attention_pooling_classifier, ...its settings}
    training: Training
    evaluation: Evaluation
    linear_probe_curves: CurveSelection | None   # the selection named by evaluation.linear_probe_on

    @property
    def stage(self) -> str:
        return "pretrain" if self.pretraining_objective else "finetune"


# ---------------------------------------------------------------- loading

def load_curve_selection(name: str, changes: list | None = None) -> CurveSelection:
    return load_recipe(CURVE_SELECTIONS_FOLDER, name, CurveSelection, changes)


def load_input_representation(name: str, changes: list | None = None) -> InputRepresentation:
    return load_recipe(INPUT_REPRESENTATIONS_FOLDER, name, InputRepresentation, changes)


def load_architecture(name: str, changes: list | None = None) -> Architecture:
    return load_recipe(ARCHITECTURES_FOLDER, name, Architecture, changes)


def load_experiment(name: str, overrides: list[str] | tuple = ()) -> Experiment:
    """An experiment file, the three recipes it names, and any changes for this one run.

    An override is `path.to.setting=value`, for example:
        training.epochs=1                      a setting in the experiment file
        architecture=transformer_64_wide...    use a different architecture recipe
        architecture.backbone.depth=6          change a setting inside the named recipe
    """
    path = find_recipe(EXPERIMENTS_FOLDER, name)
    settings = read_yaml(path)

    # Overrides aimed inside a named recipe are kept for when that recipe is loaded;
    # all others change the experiment file's own settings.
    changes_inside = {"curve_selection": [], "input_representation": [], "architecture": []}
    for override in overrides:
        keys, value = parse_override(override)
        if keys[0] in changes_inside and len(keys) > 1:
            changes_inside[keys[0]].append((keys[1:], value))
        else:
            set_nested(settings, keys, value, source=override)

    allowed = {"name", "start_from", "curve_selection", "input_representation", "architecture",
               "pretraining_objective", "finetuning_head", "training", "evaluation"}
    required = {"curve_selection", "input_representation", "architecture", "training"}
    if unknown := set(settings) - allowed:
        raise ValueError(f"{path.name}: unknown setting {sorted(unknown)}; known: {sorted(allowed)}")
    if missing := required - set(settings):
        raise ValueError(f"{path.name}: missing {sorted(missing)}")

    evaluation = make(Evaluation, settings.get("evaluation"), source=f"{path.name}, evaluation")
    linear_probe_curves = None
    if evaluation.linear_probe_on:
        linear_probe_curves = load_curve_selection(evaluation.linear_probe_on)

    experiment = Experiment(
        name=settings.get("name", path.stem),
        start_from=settings.get("start_from"),
        recipe_names={kind: str(settings[kind]) for kind in changes_inside},
        curve_selection=load_curve_selection(settings["curve_selection"], changes_inside["curve_selection"]),
        input_representation=load_input_representation(settings["input_representation"],
                                                       changes_inside["input_representation"]),
        architecture=load_architecture(settings["architecture"], changes_inside["architecture"]),
        pretraining_objective=settings.get("pretraining_objective"),
        finetuning_head=settings.get("finetuning_head"),
        training=make(Training, settings["training"], source=f"{path.name}, training"),
        evaluation=evaluation,
        linear_probe_curves=linear_probe_curves,
    )
    check_experiment(experiment, path.name)
    return experiment


def check_experiment(experiment: Experiment, source: str) -> None:
    """Catch combinations that cannot work before any data is read."""
    if bool(experiment.pretraining_objective) == bool(experiment.finetuning_head):
        raise ValueError(f"{source}: set exactly one of pretraining_objective and finetuning_head")
    labelled = experiment.curve_selection.task != "none"
    if experiment.stage == "pretrain" and labelled:
        raise ValueError(f"{source}: pretraining needs an unlabelled curve selection (task: none)")
    if experiment.stage == "finetune" and not labelled:
        raise ValueError(f"{source}: a finetuning head needs a labelled curve selection (task: transit)")
    if experiment.linear_probe_curves and experiment.stage == "finetune":
        raise ValueError(f"{source}: evaluation.linear_probe_on is only for pretraining")
    if experiment.linear_probe_curves and experiment.linear_probe_curves.task == "none":
        raise ValueError(f"{source}: evaluation.linear_probe_on must name a labelled curve selection")


def check_curve_selection(selection: CurveSelection, source: str) -> None:
    if selection.task not in ("none", "transit"):
        raise ValueError(f"{source}: task must be none or transit")
    if selection.stars not in ("all", "catalogued"):
        raise ValueError(f"{source}: stars must be all or catalogued")
    if not 0 < selection.fraction <= 1:
        raise ValueError(f"{source}: fraction must be above 0 and at most 1")
    if len(selection.sectors) != 2 or selection.sectors[0] > selection.sectors[1]:
        raise ValueError(f"{source}: sectors must be [first, last]")


# ---------------------------------------------------------------- saved runs

def as_plain_data(experiment: Experiment) -> dict:
    """Everything that defines a run, as plain data. Saved as run.yaml and logged to MLflow."""
    return {"stage": experiment.stage, **asdict(experiment)}


def load_saved_experiment(path: str | Path) -> Experiment:
    """A finished run's run.yaml -> the Experiment exactly as it was trained."""
    saved = read_yaml(Path(path))
    probe_curves = saved["linear_probe_curves"]
    return Experiment(
        name=saved["name"],
        start_from=saved["start_from"],
        recipe_names=saved["recipe_names"],
        curve_selection=CurveSelection(**saved["curve_selection"]),
        input_representation=InputRepresentation(**saved["input_representation"]),
        architecture=Architecture(**saved["architecture"]),
        pretraining_objective=saved["pretraining_objective"],
        finetuning_head=saved["finetuning_head"],
        training=Training(**saved["training"]),
        evaluation=Evaluation(**saved["evaluation"]),
        linear_probe_curves=CurveSelection(**probe_curves) if probe_curves else None,
    )


# ---------------------------------------------------------------- helpers

def find_recipe(folder: Path, name: str) -> Path:
    path = folder / f"{name}.yaml"
    if not path.exists():
        available = "\n  ".join(sorted(recipe.stem for recipe in folder.glob("*.yaml")))
        raise ValueError(f"no recipe named '{name}' in {folder}. Available:\n  {available}")
    return path


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def load_recipe(folder: Path, name: str, recipe_class, changes: list | None):
    path = find_recipe(folder, name)
    settings = read_yaml(path)
    for keys, value in changes or []:
        set_nested(settings, keys, value, source=path.name)
    recipe = make(recipe_class, settings, source=path.name)
    if recipe_class is CurveSelection:
        check_curve_selection(recipe, path.name)
    return recipe


def make(recipe_class, settings: dict | None, source: str):
    """Settings -> recipe object. Unknown or missing settings raise ValueError naming the file."""
    settings = settings or {}
    known = {setting.name for setting in fields(recipe_class)}
    if unknown := set(settings) - known:
        raise ValueError(f"{source}: unknown setting {sorted(unknown)}; known: {sorted(known)}")
    try:
        return recipe_class(**settings)
    except TypeError as error:
        raise ValueError(f"{source}: {error}") from error


def parse_override(override: str) -> tuple[list[str], object]:
    """'training.epochs=1' -> (['training', 'epochs'], 1)"""
    path, equals, value = override.partition("=")
    if not equals or not path:
        raise ValueError(f"override '{override}' must look like path.to.setting=value")
    return path.split("."), yaml.safe_load(value)


def set_nested(settings: dict, keys: list[str], value, source: str) -> None:
    """set_nested(settings, ['training', 'epochs'], 1) does settings['training']['epochs'] = 1."""
    for key in keys[:-1]:
        settings = settings.setdefault(key, {})
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: '{key}' is a single value, not a group of settings")
    settings[keys[-1]] = value
