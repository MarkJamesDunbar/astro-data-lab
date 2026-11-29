"""The `lab` command. Each subcommand is a few lines that call one module.

    lab index                                     list every light curve MAST holds
    lab download <curve selection>                download the curves a selection names
    lab labels                                    check catalogued signals against the curves
    lab audit                                     write evidence reports on the data
    lab run <experiment> [setting=value ...]      pretrain or finetune
    lab evaluate <run name>                       score a finished run (validation, or test on request)
    lab recipes                                   list every recipe by name

Recipes are named by file name without `.yaml`. They sit beside the code they configure;
`lab recipes` lists them all.

Data lives under ASTRO_DATA_DIR (default /data/astro-data-lab/store). Runs are recorded
by the MLflow server at MLFLOW_TRACKING_URI (default http://127.0.0.1:5000).
"""
from __future__ import annotations

import argparse


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    index = commands.add_parser("index", help="list every light curve MAST holds")
    index.add_argument("--sectors", default="1-32", help="first-last, inclusive (default 1-32)")

    download = commands.add_parser("download", help="download the curves a curve selection names")
    download.add_argument("curve_selection", help="a recipe in data/curve_selection_recipes/")
    download.add_argument("--simultaneous", type=int, default=8, help="downloads at once (default 8)")

    labels = commands.add_parser("labels", help="check catalogued signals against the curves on disk")
    labels.add_argument("--refresh-catalogues", action="store_true", help="download the catalogues again first")
    labels.add_argument("--workers", type=int, default=10)

    audit = commands.add_parser("audit", help="write evidence reports on the data to docs/evidence/")
    audit.add_argument("reports", nargs="*", help="report names (default: all)")
    audit.add_argument("--sample", type=int, default=400, help="curves sampled per report (default 400)")

    run = commands.add_parser("run", help="pretrain or finetune from an experiment recipe")
    run.add_argument("experiment", help="a recipe in training/experiment_recipes/")
    run.add_argument("overrides", nargs="*", help="changes for this run, e.g. training.epochs=1")
    run.add_argument("--resume", action="store_true", help="continue a run that was interrupted")

    evaluate = commands.add_parser("evaluate", help="score a finished run")
    evaluate.add_argument("run_name")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--with-bls-baseline", action="store_true",
                          help="also score the classical Box Least Squares transit search")

    commands.add_parser("recipes", help="list every recipe by name")

    chosen = parser.parse_args(arguments)
    try:
        run_command(chosen)
    except (ValueError, FileNotFoundError, FileExistsError, ConnectionError) as error:
        raise SystemExit(f"lab {chosen.command}: {error}") from error


def run_command(chosen: argparse.Namespace) -> None:
    if chosen.command == "index":
        from astro_data_lab.data.light_curve_download_and_storage import build_index, data_folder

        first, _, last = chosen.sectors.partition("-")
        index = build_index(int(first), int(last or first))
        print(f"{len(index):,} light curves of {index.tic_id.nunique():,} stars "
              f"-> {data_folder() / 'index.parquet'}")

    elif chosen.command == "download":
        from astro_data_lab.data.curve_selection_and_labelling import select_curves
        from astro_data_lab.data.light_curve_download_and_storage import download
        from astro_data_lab.recipe_settings_and_loading import load_curve_selection

        selection = load_curve_selection(chosen.curve_selection)
        summary = download(select_curves(selection), chosen.simultaneous)
        print(summary)

    elif chosen.command == "labels":
        from astro_data_lab.data.catalogue_signal_labels import build_labels

        build_labels(chosen.refresh_catalogues, chosen.workers)

    elif chosen.command == "audit":
        from astro_data_lab.data.data_evidence_reports import write_reports

        write_reports(chosen.reports, chosen.sample)

    elif chosen.command == "run":
        from astro_data_lab.recipe_settings_and_loading import load_experiment
        from astro_data_lab.training.training_loop_and_run_records import run_experiment

        run_experiment(load_experiment(chosen.experiment, chosen.overrides), chosen.resume)

    elif chosen.command == "evaluate":
        from astro_data_lab.training.evaluation_metrics_and_baselines import evaluate_finished_run

        evaluate_finished_run(chosen.run_name, chosen.split, chosen.with_bls_baseline)

    elif chosen.command == "recipes":
        from astro_data_lab import recipe_settings_and_loading as recipes

        folders = {"curve selections": recipes.CURVE_SELECTIONS_FOLDER,
                   "input representations": recipes.INPUT_REPRESENTATIONS_FOLDER,
                   "architectures": recipes.ARCHITECTURES_FOLDER,
                   "experiments": recipes.EXPERIMENTS_FOLDER}
        for kind, folder in folders.items():
            print(f"\n{kind}  ({folder.relative_to(recipes.PACKAGE_FOLDER)}/)")
            for recipe in sorted(folder.glob("*.yaml")):
                print(f"  {recipe.stem}")


if __name__ == "__main__":
    main()
