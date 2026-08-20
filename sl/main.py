# sl/main.py
import sys
import argparse
from sl.core.mcts import MCTSEngine
from sl.core.soc import SoCEmitter
from sl.core.gate import CommitmentGate

def main():
    parser = argparse.ArgumentParser(description="SL Multi-Disciplinary Reasoning Agent CLI")
    parser.add_argument("problem", nargs="?", type=str,
                        default="Design a resilient distributed rate limiter that handles bursty traffic while ensuring strict zero dataloss.",
                        help="Problem statement or prompt for the reasoning engine.")
    parser.add_argument("-k", "--branches",   type=int, default=2,  help="Number of branches per expansion node (K).")
    parser.add_argument("-d", "--depth",      type=int, default=2,  help="Maximum search tree depth.")
    parser.add_argument("-i", "--iterations", type=int, default=20, help="Maximum search iterations (default: 20).")
    parser.add_argument("-m", "--model",      type=str, default="sl", help="Ollama model name (default: sl).")

    args = parser.parse_args()

    soc = SoCEmitter(pacing_ms=20)
    gate = CommitmentGate(min_branches=args.branches, min_depth=args.depth - 1)

    engine = MCTSEngine(
        problem=args.problem,
        K=args.branches,
        max_depth=args.depth,
        max_iterations=args.iterations,
        model=args.model,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    print("\n" + "═"*60)
    print("  SL COMMITTED ANSWER — GLOBAL OPTIMUM")
    print("═"*60 + "\n")
    print(results["committed_answer"])
    print("\n" + "─"*60)
    print(f"Stats: {results['branches_explored']} branches | {results['total_nodes']} nodes | "
          f"{results['iterations_run']} iterations | Best Value: {results['best_value']:.2f} | "
          f"Reason: {results['termination_reason']}")
    print("─"*60)

if __name__ == "__main__":
    main()
