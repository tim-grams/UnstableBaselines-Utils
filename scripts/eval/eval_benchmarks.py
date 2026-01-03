from lm_eval.config.evaluate_config import EvaluatorConfig
from lm_eval.utils import handle_non_serializable
import lm_eval, argparse, json, os, csv, fcntl


def write_results_to_csv(results: dict, csv_path: str, benchmark: str, model: str, checkpoint: str, revision: str):
    fieldnames = ["benchmark", "model", "checkpoint", "revision", "score"]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            write_header = os.stat(csv_path).st_size == 0
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header: writer.writeheader()
            writer.writerow({
                "benchmark": benchmark,
                "model": model,
                "checkpoint": checkpoint if checkpoint is not None else "base",
                "revision": revision if revision is not None else "iter-0",
                "score": results["results"][benchmark]["exact_match,none"],
            })
            f.flush()
            os.fsync(f.fileno())
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def eval(benchmark: str = "aime",  model: str = "Qwen/Qwen3-4B", checkpoint: str = None, revision: str = None, run_name: str = "Test"):
    config = EvaluatorConfig.from_config("unstable-utils/eval/eval_benchmarks_cfg.yaml")
    config.tasks = [benchmark]
    task_manager = config.process_tasks()
    if revision is not None: config.model_args["model"] = revision
    results = lm_eval.simple_evaluate(
        model=config.model,
        model_args=config.model_args,
        tasks=config.tasks,
        num_fewshot=config.num_fewshot,
        batch_size=config.batch_size,
        task_manager=task_manager,
        log_samples=config.log_samples,
        gen_kwargs=config.gen_kwargs,
        apply_chat_template=config.apply_chat_template,
        system_instruction=config.system_instruction,
        limit=config.limit,
    )
    json_dir = f"outputs/benchmark_eval/results"
    os.makedirs(json_dir, exist_ok=True)
    json_path = f"{json_dir}/{benchmark}_{checkpoint.replace('/', '-')}.json"
    with open(json_path, "w") as f: json.dump(results, f, default=handle_non_serializable, indent=2)
    csv_path = "outputs/benchmark_eval/results/results.csv"
    write_results_to_csv(results=results, csv_path=csv_path, benchmark=benchmark, model=model, checkpoint=checkpoint, revision=revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run lm-eval benchmarks and log results.")
    parser.add_argument("--run_name", type=str, default="Test")
    parser.add_argument("--benchmark", type=str, default="aime25")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--checkpoint", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--revision", type=str, default="Qwen/Qwen3-4B-Base")
    args = parser.parse_args()
    eval(benchmark=args.benchmark, model=args.model, checkpoint=args.checkpoint, revision=args.revision, run_name=args.run_name)