"""Command-line entry points for training, prediction, and local explanation."""

import argparse
from threadpoolctl import threadpool_limits

from .workflow import predict, train


def main():
    parser = argparse.ArgumentParser(prog="churn-thesis")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", help="Select by development CV, then evaluate fixed models")
    training.add_argument("--data", required=True)
    training.add_argument("--config", default="configs/default.json")
    training.add_argument("--output", required=True)
    inference = sub.add_parser("predict", help="Predict from raw feature columns with a saved model")
    inference.add_argument("--model", required=True)
    inference.add_argument("--input", required=True)
    inference.add_argument("--output", required=True)
    explanation = sub.add_parser("explain", help="Explain one input row with training-only LIME background")
    explanation.add_argument("--model", required=True)
    explanation.add_argument("--input", required=True)
    explanation.add_argument("--background", required=True)
    explanation.add_argument("--output", required=True)
    explanation.add_argument("--row", type=int, default=0)
    explanation.add_argument("--samples", type=int, default=2000)
    explanation.add_argument("--seed", type=int, default=0)
    dynamic = sub.add_parser("benchmark-dynamic", help="Compare the thesis dynamic-selection methods and classifier pools")
    dynamic.add_argument("--data", required=True)
    dynamic.add_argument("--config", default="configs/dynamic_full.json")
    dynamic.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.command == "train":
                train(args.data, args.config, args.output)
            elif args.command == "predict":
                predict(args.model, args.input, args.output)
            elif args.command == "explain":
                from .explain import explain
                explain(args.model, args.input, args.background, args.output,
                        args.row, args.samples, args.seed)
            else:
                from .dynamic_benchmark import benchmark_dynamic
                benchmark_dynamic(args.data, args.config, args.output)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

