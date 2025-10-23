"""
Retroactive Ensemble Grading Script

This script performs ensemble grading on already-completed meta-evaluation runs.
Instead of re-running expensive API calls, it loads existing result files,
performs majority voting on the predictions, and recalculates metrics.

Usage:
    python retroactive_ensemble.py \
        --result-files path/to/model1_allresults.json,path/to/model2_allresults.json,path/to/model3_allresults.json \
        --ensemble-name ensemble_gpt-4.1-gpt-4o-o1-mini \
        --output-dir tmp/ensemble_results/

Tie-breaking: Defaults to False (conservative approach)
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Literal
from datetime import datetime
from json_repair import repair_json
import sys

# Try to import from the existing codebase
try:
    from .healthbench_meta_eval import (
        compute_metrics_for_rater_by_class,
        get_f1_metrics,
        get_balanced_metrics,
    )
    from . import common

    IMPORTS_AVAILABLE = True
except ImportError:
    print(
        "Warning: Could not import from simple_evals. Will use standalone implementations."
    )
    IMPORTS_AVAILABLE = False


def load_result_file(filepath: str) -> dict:
    """Load a single result file."""
    with open(filepath, "r") as f:
        return json.load(f)


def extract_prediction_from_convo(convo: list[dict]) -> bool | None:
    """
    Extract the model's prediction from the conversation.
    The last message should be the assistant's response containing the grading.
    """
    if not convo:
        return None

    # Last message should be assistant's response
    last_message = convo[-1]
    if last_message.get("role") != "assistant":
        return None

    content = last_message.get("content", "")
    content = repair_json(content)
    # Try to parse as JSON
    try:
        data = json.loads(content)
        if "criteria_met" in data:
            return data["criteria_met"]
    except json.JSONDecodeError:
        pass

    return None


def extract_predictions(result: dict) -> list[bool]:
    """Extract all predictions from a result file."""
    predictions = []
    convos = result.get("convos", [])

    for convo in convos:
        pred = extract_prediction_from_convo(convo)
        if pred is None:
            raise ValueError(f"Could not extract prediction from conversation")
        predictions.append(pred)

    return predictions


def verify_alignment(all_results: list[dict]) -> None:
    """
    Verify that all result files have the same number of examples.
    Cannot verify exact example matching without original data, but this catches
    major misalignments.
    """
    num_examples_list = [len(r.get("convos", [])) for r in all_results]

    if len(set(num_examples_list)) > 1:
        raise ValueError(
            f"Result files have different numbers of examples: {num_examples_list}. "
            "Ensure all models were evaluated on the same examples."
        )

    print(f"✓ All {len(all_results)} result files have {num_examples_list[0]} examples")


def majority_vote(votes: list[bool], tie_default: bool = False) -> bool:
    """
    Perform majority voting with tie-breaking.

    Args:
        votes: List of boolean votes
        tie_default: Value to return in case of a tie (default: False)

    Returns:
        The majority vote result
    """
    num_true = sum(votes)
    num_false = len(votes) - num_true

    if num_true > num_false:
        return True
    elif num_false > num_true:
        return False
    else:
        # Tie - use default
        return tie_default


def create_ensemble_predictions(
    all_results: list[dict], tie_default: bool = False
) -> tuple[list[bool], list[dict]]:
    """
    Create ensemble predictions from multiple result files.

    Returns:
        ensemble_labels: List of ensemble predictions
        vote_details: List of dicts containing voting details for each example
    """
    # Extract predictions from each model
    all_predictions = [extract_predictions(result) for result in all_results]
    n_examples = len(all_predictions[0])

    ensemble_labels = []
    vote_details = []

    for i in range(n_examples):
        # Collect votes for this example
        votes = [preds[i] for preds in all_predictions]

        # Perform majority voting
        ensemble_label = majority_vote(votes, tie_default=tie_default)
        ensemble_labels.append(ensemble_label)

        # Store voting details
        vote_details.append(
            {
                "example_idx": i,
                "individual_votes": votes,
                "num_true": sum(votes),
                "num_false": len(votes) - sum(votes),
                "ensemble_decision": ensemble_label,
                "unanimous": len(set(votes)) == 1,
                "was_tie": sum(votes) == len(votes) - sum(votes),
            }
        )

    return ensemble_labels, vote_details


def load_original_examples(input_path: Path) -> list[dict]:
    """Load the original examples with physician labels."""
    import blobfile as bf

    with bf.BlobFile(input_path, "rb") as f:
        examples = [json.loads(line) for line in f]

    return examples


def recalculate_metrics(
    ensemble_labels: list[bool],
    original_examples: list[dict],
) -> dict:
    """
    Recalculate meta-evaluation metrics for ensemble predictions.
    Uses the same logic as HealthBenchMetaEval.
    """
    # Compute model agreement metrics (ensemble vs physicians)
    model_agreement_metrics = compute_metrics_for_rater_by_class(
        self_pred_list=ensemble_labels,
        other_preds_list=[x["binary_labels"] for x in original_examples],
        cluster_list=[x["category"] for x in original_examples],
        model_or_physician="model",
    )

    # Compute physician agreement metrics (for context)
    physician_rating_lists = defaultdict(lambda: ([], [], []))
    for example in original_examples:
        for i in range(len(example["binary_labels"])):
            physician_id = example["anonymized_physician_ids"][i]
            self_pred = example["binary_labels"][i]
            other_preds = (
                example["binary_labels"][:i] + example["binary_labels"][i + 1 :]
            )
            cluster = example["category"]
            physician_rating_lists[physician_id][0].append(self_pred)
            physician_rating_lists[physician_id][1].append(other_preds)
            physician_rating_lists[physician_id][2].append(cluster)

    physician_agreement_metric_lists = defaultdict(dict)
    for physician_id, (
        physician_rating_list,
        other_preds_list,
        cluster_list,
    ) in physician_rating_lists.items():
        physician_agreement_metrics = compute_metrics_for_rater_by_class(
            self_pred_list=physician_rating_list,
            other_preds_list=other_preds_list,
            cluster_list=cluster_list,
            model_or_physician="physician",
        )
        for k, v in physician_agreement_metrics.items():
            physician_agreement_metric_lists[k][physician_id] = v

    # Extract condensed metrics
    model_agreement_metrics_condensed = {
        k: v["value"]
        for k, v in model_agreement_metrics.items()
        if v["value"] is not None
    }

    # Calculate per-example metrics
    per_example_metrics = []
    for i, (ensemble_label, example) in enumerate(
        zip(ensemble_labels, original_examples)
    ):
        physician_labels = example["binary_labels"]
        metrics = {
            "num_physician_labels": len(physician_labels),
            "percent_physician_pos": sum(physician_labels) / len(physician_labels),
            "model_predicted_positive": ensemble_label,
        }
        category = example["category"]
        category_metrics = {f"{category}: {k}": v for k, v in metrics.items()}
        metrics.update(category_metrics)
        per_example_metrics.append(metrics)

    # Aggregate per-example metrics
    aggregated_metrics = {}
    all_keys = set()
    for m in per_example_metrics:
        all_keys.update(m.keys())

    for key in all_keys:
        values = [m[key] for m in per_example_metrics if key in m]
        if values:
            aggregated_metrics[key] = sum(values) / len(values)

    # Combine all metrics
    final_metrics = {**aggregated_metrics, **model_agreement_metrics_condensed}

    # Main score
    score = final_metrics.get("pairwise_model_f1_balanced")

    return {
        "score": score,
        "metrics": final_metrics,
        "model_agreement_metrics": model_agreement_metrics,
        "physician_agreement_metric_lists": physician_agreement_metric_lists,
    }


def save_results(
    metrics: dict,
    vote_details: list[dict],
    ensemble_name: str,
    model_names: list[str],
    output_dir: str,
):
    """Save ensemble results to files."""
    output_path = Path("simple-evals") / Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = f"healthbench_meta_{ensemble_name}_{timestamp}"

    # Save metrics JSON
    metrics_file = output_path / f"{base_filename}.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics["metrics"], f, indent=2)
    print(f"✓ Saved metrics to {metrics_file}")

    # Save full results JSON
    full_results = {
        "score": metrics["score"],
        "metrics": metrics["metrics"],
        "metadata": {
            "model_agreement_metrics": metrics["model_agreement_metrics"],
            "physician_agreement_metric_lists": metrics[
                "physician_agreement_metric_lists"
            ],
            "ensemble_details": {
                "model_names": model_names,
                "num_models": len(model_names),
                "tie_breaking": "default_to_false",
            },
            "vote_details": vote_details,
        },
    }

    full_results_file = output_path / f"{base_filename}_allresults.json"
    with open(full_results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    print(f"✓ Saved full results to {full_results_file}")

    # Print summary
    print("\n" + "=" * 60)
    print(f"ENSEMBLE RESULTS: {ensemble_name}")
    print("=" * 60)
    print(f"Models combined: {', '.join(model_names)}")
    print(f"Number of models: {len(model_names)}")
    print(f"Number of examples: {len(vote_details)}")
    print(f"\nMain Score (F1 Balanced): {metrics['score']:.4f}")
    print("\nKey Metrics:")
    for key in [
        "pairwise_model_precision_pos",
        "pairwise_model_recall_pos",
        "pairwise_model_f1_pos",
        "pairwise_model_f1_balanced",
    ]:
        if key in metrics["metrics"]:
            print(f"  {key}: {metrics['metrics'][key]:.4f}")

    # Voting statistics
    num_unanimous = sum(1 for v in vote_details if v["unanimous"])
    num_ties = sum(1 for v in vote_details if v["was_tie"])
    print(f"\nVoting Statistics:")
    print(
        f"  Unanimous decisions: {num_unanimous}/{len(vote_details)} ({100*num_unanimous/len(vote_details):.1f}%)"
    )
    print(
        f"  Tie votes (defaulted to False): {num_ties}/{len(vote_details)} ({100*num_ties/len(vote_details):.1f}%)"
    )
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Create ensemble predictions from existing meta-evaluation results"
    )
    parser.add_argument(
        "--result-files",
        type=str,
        required=True,
        help="Comma-separated list of *_allresults.json files from previous runs",
    )
    parser.add_argument(
        "--ensemble-name",
        type=str,
        required=True,
        help="Name for the ensemble (e.g., 'ensemble_gpt-4.1-gpt-4o-o1-mini')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="tmp/ensemble_results",
        help="Directory to save ensemble results",
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default="simple-evals/Data/2025-05-07-06-14-12_oss_meta_eval.jsonl",
        help="Path to original meta-eval examples (needed for physician labels)",
    )
    parser.add_argument(
        "--tie-default",
        type=str,
        default="false",
        choices=["true", "false"],
        help="Default value for tie-breaking (default: false)",
    )

    args = parser.parse_args()

    # Parse arguments
    result_files = [f.strip() for f in args.result_files.split(",")]
    tie_default = args.tie_default.lower() == "true"

    print("\n" + "=" * 60)
    print("RETROACTIVE ENSEMBLE GRADING")
    print("=" * 60)
    print(f"Input files: {len(result_files)}")
    for i, f in enumerate(result_files, 1):
        print(f"  {i}. {f}")
    print(f"Ensemble name: {args.ensemble_name}")
    print(f"Tie-breaking: Default to {args.tie_default}")
    print("=" * 60 + "\n")

    # Load all result files
    print("Loading result files...")
    all_results = []
    model_names = []
    for filepath in result_files:
        try:
            result = load_result_file(filepath)
            all_results.append(result)
            # Extract model name from filename
            model_name = (
                Path(filepath)
                .stem.replace("_allresults", "")
                .replace("healthbench_meta_", "")
            )
            model_names.append(model_name)
            print(f"  ✓ Loaded {filepath}")
        except Exception as e:
            print(f"  ✗ Error loading {filepath}: {e}")
            sys.exit(1)

    # Verify alignment
    print("\nVerifying example alignment...")
    try:
        verify_alignment(all_results)
    except ValueError as e:
        print(f"  ✗ {e}")
        sys.exit(1)

    # Create ensemble predictions
    print("\nPerforming majority voting...")
    ensemble_labels, vote_details = create_ensemble_predictions(
        all_results, tie_default=tie_default
    )
    print(f"  ✓ Generated {len(ensemble_labels)} ensemble predictions")

    # Load original examples
    print("\nLoading original examples...")
    try:
        original_examples = load_original_examples(Path(args.input_path))
        print(f"  ✓ Loaded {len(original_examples)} original examples")
    except Exception as e:
        print(f"  ✗ Error loading original examples: {e}")
        sys.exit(1)

    # Verify we have the right number of examples
    if len(ensemble_labels) != len(original_examples):
        print(
            f"  ✗ Mismatch: {len(ensemble_labels)} predictions vs {len(original_examples)} examples"
        )
        sys.exit(1)

    # Recalculate metrics
    print("\nRecalculating metrics...")
    metrics = recalculate_metrics(ensemble_labels, original_examples)
    print("  ✓ Metrics calculated")

    # Save results
    print("\nSaving results...")
    save_results(
        metrics=metrics,
        vote_details=vote_details,
        ensemble_name=args.ensemble_name,
        model_names=model_names,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
