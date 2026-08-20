# sl/eval/benchmark.py
import json
import os
import time
from sl.core.mcts import MCTSEngine
from sl.core.soc import SoCEmitter

def run_benchmark():
    eval_dir = os.path.dirname(__file__)
    problems_path = os.path.join(eval_dir, "problems.json")

    with open(problems_path, "r", encoding="utf-8") as f:
        problems = json.load(f)

    print("=" * 60)
    print(f"  SL BENCHMARK RUNNER — {len(problems)} EVALUATION PROBLEMS")
    print("=" * 60)

    summary = []
    for item in problems:
        pid = item["id"]
        name = item["name"]
        prob = item["problem"]

        print(f"\n---> Running [{pid}] {name}...")
        start_t = time.time()
        soc = SoCEmitter(pacing_ms=0)
        engine = MCTSEngine(problem=prob, K=2, max_depth=2, soc=soc)
        result = engine.run()
        elapsed = time.time() - start_t

        summary.append({
            "id": pid,
            "name": name,
            "elapsed_sec": round(elapsed, 2),
            "best_value": result["best_value"],
            "branches": result["branches_explored"],
            "total_nodes": result["total_nodes"],
        })

    print("\n" + "=" * 60)
    print("  BENCHMARK SUMMARY REPORT")
    print("=" * 60)
    for s in summary:
        print(f"[{s['id']}] {s['name']:<35} | Time: {s['elapsed_sec']}s | V_best: {s['best_value']:.2f} | Branches: {s['branches']}")

if __name__ == "__main__":
    run_benchmark()
