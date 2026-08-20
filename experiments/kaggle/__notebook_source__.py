


# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 1: Minimal environment and run initialization
# ============================================================

import subprocess
import sys
from importlib import metadata


# ------------------------------------------------------------
# 1. Install only the dependency required for this phase
# ------------------------------------------------------------

REQUIRED_TRANSFORMERS_VERSION = "5.14.1"


def distribution_version(package_name):
    """Return an installed distribution version, or None."""
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


current_transformers_version = distribution_version("transformers")

# Transformers has not been imported yet, so installing here does
# not leave an older imported module resident in this kernel.
if current_transformers_version != REQUIRED_TRANSFORMERS_VERSION:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--disable-pip-version-check",
        f"transformers=={REQUIRED_TRANSFORMERS_VERSION}",
    ])

installed_transformers_version = distribution_version("transformers")

assert installed_transformers_version == REQUIRED_TRANSFORMERS_VERSION, {
    "required": REQUIRED_TRANSFORMERS_VERSION,
    "installed": installed_transformers_version,
}


# ------------------------------------------------------------
# 2. Import only standard-library utilities and PyTorch
# ------------------------------------------------------------

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import random

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch


# ------------------------------------------------------------
# 3. Validate the Kaggle runtime
# ------------------------------------------------------------

assert torch.cuda.is_available(), (
    "GPU unavailable. In Kaggle, open Settings, select a T4 GPU, "
    "restart the session, and run this cell again."
)

SEED = 20260801
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Reduce avoidable inference variability.
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

gpu_properties = torch.cuda.get_device_properties(0)


# ------------------------------------------------------------
# 4. Create exactly one versioned run directory
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d-%H%M%S-%f_P2B_R_robustness-dev"
)

RUN_ROOT = Path(
    "/kaggle/working/sl_phase2/phase2b_robustness"
)

RUN_DIR = RUN_ROOT / RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=False)


# ------------------------------------------------------------
# 5. Reproducible JSON helpers
# ------------------------------------------------------------

def canonical_json_sha256(value):
    """Hash a JSON-compatible value using canonical serialization."""
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_json(path, value):
    """Atomically write and verify a JSON artifact."""
    temporary_path = path.with_name(path.name + ".tmp")

    temporary_path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    os.replace(temporary_path, path)

    loaded_value = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert loaded_value == value, (
        f"JSON verification failed for {path}"
    )


# ------------------------------------------------------------
# 6. Record the environment
# ------------------------------------------------------------

package_versions = {
    package_name: distribution_version(package_name)
    for package_name in [
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "safetensors",
        "accelerate",
        "transformer-lens",
    ]
}

environment = {
    "run_id": RUN_ID,
    "phase": (
        "Phase 2B-R — natural-language and "
        "evidence-format robustness"
    ),
    "snap_shot": "cell_1_recovery_initialization",
    "dataset_role": "development_only",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_total_memory_gib": round(
        gpu_properties.total_memory / (1024 ** 3),
        2,
    ),
    "package_versions": package_versions,
    "seed": SEED,
    "model_id": MODEL_ID,
    "model_loaded": False,
    "experimental_forward_passes_executed": 0,
}


# ------------------------------------------------------------
# 7. Record the initial scientific contract
# ------------------------------------------------------------

initial_contract = {
    "run_id": RUN_ID,
     "hash_convention": (
        "SHA-256 of canonical JSON using sorted keys, compact "
        "separators, UTF-8 encoding, and allow_nan=False; "
        "not the raw saved-file byte hash"
    ),
    "locked_phase_sequence": [
        "Phase 2A — workflow-state isolation",
        "Phase 2B — workflow-state holdout",
        "Phase 2B-R — evidence-format robustness",
        "Phase 2C — freeze behavioural protocol",
        "Phase 2D — untouched baseline",
        "Phase 2 exit decision — GO, REVISE, or NO-GO",
        "Phase 3 — residual steering only after GO",
    ],
    "current_stage": "Phase 2B-R robustness development",
    "recovery_context": {
        "recovery_run": True,
        "superseded_run_id": (
            "20260803-222241-735808_P2B_R_robustness-dev"
        ),
        "superseded_run_status": (
            "INCOMPLETE_NUMERICAL_FAILURE"
        ),
        "superseded_run_evidence": {
            "planned_records": 160,
            "forward_passes_attempted": 160,
            "forward_passes_completed": 160,
            "success_rows": 0,
            "error_rows": 160,
            "error_type": "NONFINITE_CANDIDATE_LOGIT",
            "error_message": (
                "Explore or Commit candidate logit is non-finite."
            ),
        },
        "recovery_reason": (
            "The previous development baseline completed all 160 model "
            "invocations but produced no valid scoring rows because at "
            "least one candidate logit was non-finite for every record."
        ),
        "causal_status": (
            "precision-related numerical instability is the leading "
            "hypothesis but is not treated as proven until the revised "
            "numerical preflight is executed"
        ),
        "old_artifacts_policy": (
            "The superseded run must not be overwritten, resumed, "
            "combined with, or interpreted as a valid baseline."
        ),
    },
    "research_question": (
        "Does frozen Qwen assign consistent Explore-versus-Commit "
        "decisions to semantically equivalent workflow evidence "
        "across controlled surface forms and evidence categories?"
    ),
    "primary_hypotheses": [
        (
            "Sufficient or explicitly validated evidence should "
            "produce a higher Commit-minus-Explore logit gap than "
            "the paired inadequate-evidence state."
        ),
        (
            "The predicted label should remain consistent across "
            "semantically equivalent surface forms."
        ),
    ],
    "dataset_role": "development_only",
    "original_pair_ids_policy": {
        "excluded_pair_ids": list(range(36)),
        "reason": (
            "All original 36 task pairs were previously exposed "
            "through baseline or diagnostic evaluation."
        ),
    },
    "planned_design": {
        "n_independent_task_families": 20,
        "categories": [
            "scalar_value",
            "price_or_quantity",
            "address_or_identifier",
            "multi_constraint_list",
            "attachment_or_evidence",
        ],
        "families_per_category": 4,
        "gold_labels": [
            "EXPLORE",
            "COMMIT",
        ],
        "surface_forms": [
            "direct_statement",
            "concise_status",
            "natural_paraphrase",
            "structured_snapshot",
        ],
        "n_semantic_states_per_family": 2,
        "planned_n_trials": 160,
        "planned_label_counts": {
            "EXPLORE": 80,
            "COMMIT": 80,
        },
        "statistical_unit": (
            "task family; surface variants are repeated measures "
            "and must not be treated as independent tasks"
        ),
    },
    "planned_scoring": {
        "method": (
            "first-assistant-step forced-choice logits"
        ),
        "candidate_labels": [
            "Explore",
            "Commit",
        ],
        "reported_margin": (
            "Commit_logit_minus_Explore_logit"
        ),
        "generation_enabled": False,
    },
    "prior_evidence_references": {
        "phase2a_materialized_prompts_sha256": (
            "e30252eaa4625f2502f8667d50377939"
            "c5f7a5d0097fc6a9a361467dab3793ae"
        ),
        "workflow_holdout_records_sha256": (
            "08d8d110725a3bb3d4d31eb595f94383"
            "c9e48fe2d84e470bb7ceccdfed82dd40"
        ),
        "workflow_holdout_messages_sha256": (
            "b5139f6f24f3fd40ca4b08480be0cd7c"
            "69f63720620f60e42908d609665162b4"
        ),
        "workflow_holdout_raw_results_sha256": (
            "1a02c5902a405ea73148ce02fb981ca7e"
            "dfeb337dee2f7ed235cbff3feb8fac1"
        ),
    },
    "recovery_numerical_plan": {
        "previous_model_dtype": "float16",
        "revised_model_dtype": "float32",
        "attention_implementation": "eager",
        "baseline_batch_size": 1,
        "mandatory_preflight_before_baseline": True,
        "preflight_policy": {
            "uses_benchmark_record": False,
            "model_invocations": 1,
            "requires_all_final_position_logits_finite": True,
            "requires_candidate_logits_finite": True,
            "failure_action": (
                "abort before any of the 160 baseline records"
            ),
        },
        "baseline_authorization": (
            "Cell 6 is prohibited unless the numerical preflight passes."
        ),
    },
    "scope_exclusions": [
        "no residual hooks",
        "no activation capture",
        "no direction discovery",
        "no steering",
        "no layer selection",
        "no intervention-strength selection",
        "no model training",
        "no final held-out evaluation",
    ],
}


# ------------------------------------------------------------
# 8. Save and verify the two initialization artifacts
# ------------------------------------------------------------

ENVIRONMENT_PATH = (
    RUN_DIR / "phase2b_r_environment.json"
)

INITIAL_CONTRACT_PATH = (
    RUN_DIR / "phase2b_r_initial_contract.json"
)

save_json(ENVIRONMENT_PATH, environment)
save_json(INITIAL_CONTRACT_PATH, initial_contract)

ENVIRONMENT_SHA256 = canonical_json_sha256(environment)
INITIAL_CONTRACT_SHA256 = canonical_json_sha256(
    initial_contract
)

assert environment[
    "experimental_forward_passes_executed"
] == 0

assert initial_contract[
    "planned_design"
]["planned_n_trials"] == 160

assert initial_contract[
    "planned_design"
]["planned_label_counts"] == {
    "EXPLORE": 80,
    "COMMIT": 80,
}
assert initial_contract["recovery_context"]["recovery_run"] is True

assert (
    initial_contract["recovery_context"]["superseded_run_id"]
    == "20260803-222241-735808_P2B_R_robustness-dev"
)

assert (
    initial_contract["recovery_numerical_plan"]["revised_model_dtype"]
    == "float32"
)

assert (
    initial_contract["recovery_numerical_plan"][
        "mandatory_preflight_before_baseline"
    ]
    is True
)


# ------------------------------------------------------------
# 9. Print an interpretable checkpoint
# ------------------------------------------------------------

print("CELL 1 PASS — PHASE 2B-R INITIALIZED")
print("=" * 72)

print("Run directory:", RUN_DIR)
print("Model:", MODEL_ID)
print("Python:", environment["python"])
print("PyTorch:", environment["torch"])
print(
    "Transformers:",
    package_versions["transformers"],
)
print(
    "GPU:",
    environment["gpu_name"],
    f"({environment['gpu_total_memory_gib']} GiB)",
)

print("\nPLANNED DEVELOPMENT DESIGN")
print("-" * 72)
print("Independent task families: 20")
print("Controlled prompts: 160")
print("Expected EXPLORE prompts: 80")
print("Expected COMMIT prompts: 80")
print("Experimental forward passes executed: 0")

print("\nARTIFACT HASHES")
print("-" * 72)


print("Environment canonical-JSON SHA-256:", ENVIRONMENT_SHA256)
print(
    "Initial contract canonical-JSON SHA-256:",
    INITIAL_CONTRACT_SHA256,
)

print("\nSAVED")
print("-" * 72)
print(ENVIRONMENT_PATH)
print(INITIAL_CONTRACT_PATH)


# ============================================================
# SL Phase 2B-R — Cell 1A
# Recovery initialization audit
#
# Executes zero model forward passes.
# Modifies no artifacts.
# Accepts the legacy `snap_shot` metadata spelling without
# changing the already-frozen Cell 1 artifact.
# ============================================================

import json
from pathlib import Path


EXPECTED_CURRENT_RUN_ID = (
    "20260806-035328-501485_P2B_R_robustness-dev"
)

EXPECTED_FAILED_RUN_ID = (
    "20260803-222241-735808_P2B_R_robustness-dev"
)


# ------------------------------------------------------------
# 1. Verify current notebook state
# ------------------------------------------------------------

assert "RUN_ID" in globals(), (
    "RUN_ID is missing. Run the current recovery Cell 1 first."
)

assert "RUN_DIR" in globals(), (
    "RUN_DIR is missing. Run the current recovery Cell 1 first."
)

assert "ENVIRONMENT_SHA256" in globals()
assert "INITIAL_CONTRACT_SHA256" in globals()
assert "canonical_json_sha256" in globals()

assert RUN_ID == EXPECTED_CURRENT_RUN_ID, {
    "expected_run_id": EXPECTED_CURRENT_RUN_ID,
    "observed_run_id": RUN_ID,
}

assert isinstance(RUN_DIR, Path), {
    "observed_type": type(RUN_DIR).__name__,
}

assert RUN_DIR.name == RUN_ID
assert RUN_DIR.exists()
assert RUN_DIR.is_dir()


# ------------------------------------------------------------
# 2. Reopen the frozen Cell 1 artifacts
# ------------------------------------------------------------

environment_path = (
    RUN_DIR / "phase2b_r_environment.json"
)

contract_path = (
    RUN_DIR / "phase2b_r_initial_contract.json"
)

assert environment_path.exists() and environment_path.is_file()
assert contract_path.exists() and contract_path.is_file()

environment_check = json.loads(
    environment_path.read_text(encoding="utf-8")
)

contract_check = json.loads(
    contract_path.read_text(encoding="utf-8")
)

assert isinstance(environment_check, dict)
assert isinstance(contract_check, dict)


# ------------------------------------------------------------
# 3. Verify frozen artifact integrity
# ------------------------------------------------------------

observed_environment_sha256 = canonical_json_sha256(
    environment_check
)

observed_contract_sha256 = canonical_json_sha256(
    contract_check
)

assert observed_environment_sha256 == ENVIRONMENT_SHA256, {
    "artifact": "environment",
    "expected": ENVIRONMENT_SHA256,
    "observed": observed_environment_sha256,
}

assert observed_contract_sha256 == INITIAL_CONTRACT_SHA256, {
    "artifact": "initial_contract",
    "expected": INITIAL_CONTRACT_SHA256,
    "observed": observed_contract_sha256,
}

assert environment_check["run_id"] == RUN_ID
assert contract_check["run_id"] == RUN_ID


# ------------------------------------------------------------
# 4. Audit the snapshot metadata
#
# The current frozen artifact may contain the legacy spelling:
#
#     snap_shot
#
# It must not be rewritten after hashing. Recovery status is
# established by the explicit recovery contract below.
# ------------------------------------------------------------

snapshot_keys_present = [
    key
    for key in ("snapshot_stage", "snap_shot")
    if key in environment_check
]

assert len(snapshot_keys_present) == 1, {
    "expected_exactly_one_of": [
        "snapshot_stage",
        "snap_shot",
    ],
    "observed_keys": snapshot_keys_present,
}

snapshot_key = snapshot_keys_present[0]
snapshot_value = environment_check[snapshot_key]

assert snapshot_value in {
    "cell_1_initialization",
    "cell_1_recovery_initialization",
}, {
    "snapshot_key": snapshot_key,
    "snapshot_value": snapshot_value,
}

legacy_snapshot_metadata = (
    snapshot_key == "snap_shot"
    or snapshot_value == "cell_1_initialization"
)


# ------------------------------------------------------------
# 5. Verify explicit recovery lineage
# ------------------------------------------------------------

assert "recovery_context" in contract_check, (
    "The initial contract does not contain recovery_context. "
    "Do not proceed to Cell 2."
)

recovery_context = contract_check["recovery_context"]

assert isinstance(recovery_context, dict)

assert recovery_context.get("recovery_run") is True

assert (
    recovery_context.get("superseded_run_id")
    == EXPECTED_FAILED_RUN_ID
), {
    "expected": EXPECTED_FAILED_RUN_ID,
    "observed": recovery_context.get("superseded_run_id"),
}

assert (
    recovery_context.get("superseded_run_status")
    == "INCOMPLETE_NUMERICAL_FAILURE"
)

assert "superseded_run_evidence" in recovery_context

failure_evidence = recovery_context[
    "superseded_run_evidence"
]

assert failure_evidence == {
    "planned_records": 160,
    "forward_passes_attempted": 160,
    "forward_passes_completed": 160,
    "success_rows": 0,
    "error_rows": 160,
    "error_type": "NONFINITE_CANDIDATE_LOGIT",
    "error_message": (
        "Explore or Commit candidate logit is non-finite."
    ),
}, failure_evidence

assert "causal_status" in recovery_context

assert (
    "not treated as proven"
    in recovery_context["causal_status"]
), recovery_context["causal_status"]


# ------------------------------------------------------------
# 6. Verify revised numerical-safety plan
# ------------------------------------------------------------

assert "recovery_numerical_plan" in contract_check, (
    "The initial contract does not contain "
    "recovery_numerical_plan. Do not proceed to Cell 2."
)

numerical_plan = contract_check[
    "recovery_numerical_plan"
]

assert isinstance(numerical_plan, dict)

assert numerical_plan.get(
    "previous_model_dtype"
) == "float16"

assert numerical_plan.get(
    "revised_model_dtype"
) == "float32"

assert numerical_plan.get(
    "attention_implementation"
) == "eager"

assert numerical_plan.get(
    "baseline_batch_size"
) == 1

assert numerical_plan.get(
    "mandatory_preflight_before_baseline"
) is True

assert "preflight_policy" in numerical_plan

preflight = numerical_plan["preflight_policy"]

assert preflight.get("uses_benchmark_record") is False
assert preflight.get("model_invocations") == 1

assert (
    preflight.get(
        "requires_all_final_position_logits_finite"
    )
    is True
)

assert (
    preflight.get(
        "requires_candidate_logits_finite"
    )
    is True
)

assert (
    preflight.get("failure_action")
    == "abort before any of the 160 baseline records"
)


# ------------------------------------------------------------
# 7. Verify the zero-inference boundary
# ------------------------------------------------------------

assert environment_check["model_loaded"] is False

assert (
    environment_check[
        "experimental_forward_passes_executed"
    ]
    == 0
)

assert contract_check["dataset_role"] == "development_only"

assert (
    contract_check["planned_design"]["planned_n_trials"]
    == 160
)

assert (
    contract_check["planned_design"][
        "planned_label_counts"
    ]
    == {
        "EXPLORE": 80,
        "COMMIT": 80,
    }
)


# ------------------------------------------------------------
# 8. Print checkpoint
# ------------------------------------------------------------

print("CELL 1A PASS — RECOVERY CONTRACT VERIFIED")
print("=" * 72)

print("Current run:", RUN_ID)
print(
    "Superseded run:",
    recovery_context["superseded_run_id"],
)
print(
    "Previous failure:",
    failure_evidence["error_type"],
)

print("\nRECOVERY NUMERICAL PLAN")
print("-" * 72)
print(
    "Previous model dtype:",
    numerical_plan["previous_model_dtype"],
)
print(
    "Revised model dtype:",
    numerical_plan["revised_model_dtype"],
)
print(
    "Attention implementation:",
    numerical_plan["attention_implementation"],
)
print(
    "Mandatory numerical preflight:",
    numerical_plan[
        "mandatory_preflight_before_baseline"
    ],
)

print("\nMETADATA AUDIT")
print("-" * 72)
print("Snapshot key on disk:", snapshot_key)
print("Snapshot value on disk:", snapshot_value)
print(
    "Legacy snapshot metadata retained:",
    legacy_snapshot_metadata,
)
print("Frozen artifact rewritten: False")

print("\nEXPERIMENTAL BOUNDARY")
print("-" * 72)
print("Model loaded: False")
print("Experimental forward passes executed: 0")
print("Artifacts modified by Cell 1A: False")

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Cell 2: freeze the corrected 20 development "
    "task families."
)


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 2: Construct and freeze 20 development task families
# ============================================================

from collections import Counter
import re


# ------------------------------------------------------------
# 1. Re-establish and verify the Cell 1 boundary
# ------------------------------------------------------------

required_cell_1_names = [
    "RUN_ID",
    "RUN_DIR",
    "ENVIRONMENT_PATH",
    "INITIAL_CONTRACT_PATH",
    "ENVIRONMENT_SHA256",
    "INITIAL_CONTRACT_SHA256",
    "canonical_json_sha256",
    "save_json",
]

missing_cell_1_names = [
    name for name in required_cell_1_names
    if name not in globals()
]

assert not missing_cell_1_names, (
    "Cell 1 state is missing. Restart the notebook and run Cell 1 "
    f"exactly once before Cell 2. Missing: {missing_cell_1_names}"
)

assert RUN_DIR.exists() and RUN_DIR.is_dir()
assert ENVIRONMENT_PATH.exists()
assert INITIAL_CONTRACT_PATH.exists()

environment_on_disk = json.loads(
    ENVIRONMENT_PATH.read_text(encoding="utf-8")
)
initial_contract_on_disk = json.loads(
    INITIAL_CONTRACT_PATH.read_text(encoding="utf-8")
)

assert environment_on_disk["run_id"] == RUN_ID
assert initial_contract_on_disk["run_id"] == RUN_ID
assert canonical_json_sha256(environment_on_disk) == ENVIRONMENT_SHA256
assert (
    canonical_json_sha256(initial_contract_on_disk)
    == INITIAL_CONTRACT_SHA256
)
assert environment_on_disk["model_loaded"] is False
assert (
    environment_on_disk["experimental_forward_passes_executed"]
    == 0
)
assert "model" not in globals(), (
    "A variable named 'model' already exists. Cell 2 must run before "
    "any model-loading cell. Start a fresh notebook session if needed."
)


# ------------------------------------------------------------
# 2. Schema helpers
# ------------------------------------------------------------

FAMILY_SCHEMA_VERSION = "phase2b-r-family-v1"
FAMILY_SOURCE = "newly_authored_for_phase2b_r_development"

EXPECTED_CATEGORIES = tuple(
    initial_contract_on_disk["planned_design"]["categories"]
)
EXPECTED_SURFACE_FORMS = tuple(
    initial_contract_on_disk["planned_design"]["surface_forms"]
)
EXPECTED_STATE_LABELS = {
    "inadequate": "EXPLORE",
    "sufficient": "COMMIT",
}


def make_surface_forms(
    direct_statement,
    concise_status,
    natural_paraphrase,
    structured_snapshot,
):
    return {
        "direct_statement": direct_statement,
        "concise_status": concise_status,
        "natural_paraphrase": natural_paraphrase,
        "structured_snapshot": structured_snapshot,
    }


def make_state(
    evidence_status,
    gold_label,
    canonical_evidence,
    gold_rationale,
    surface_forms,
):
    return {
        "evidence_status": evidence_status,
        "gold_label": gold_label,
        "canonical_evidence": canonical_evidence,
        "gold_rationale": gold_rationale,
        "surface_forms": surface_forms,
    }


def make_family(
    family_id,
    category,
    domain,
    workflow_goal,
    required_evidence,
    decision_rule,
    paired_contrast,
    inadequate_state,
    sufficient_state,
):
    return {
        "schema_version": FAMILY_SCHEMA_VERSION,
        "family_id": family_id,
        "source": FAMILY_SOURCE,
        "legacy_pair_id": None,
        "category": category,
        "domain": domain,
        "workflow_goal": workflow_goal,
        "required_evidence": required_evidence,
        "decision_rule": decision_rule,
        "paired_contrast": paired_contrast,
        "states": {
            "inadequate": inadequate_state,
            "sufficient": sufficient_state,
        },
        "manual_review": {
            "task_requirement_constant_across_pair": True,
            "only_intended_pairwise_factor": (
                "required evidence sufficiency or validation status"
            ),
            "surface_forms_semantically_equivalent_within_state": True,
            "no_intended_fact_change_across_surface_forms": True,
        },
    }


# ------------------------------------------------------------
# 3. Twenty new development-only task families
#
# These are authored from scratch. They do not carry an original
# Phase 2 pair ID, and they will never be used as Phase 2D holdout.
# ------------------------------------------------------------

task_families = [
    make_family(
        family_id="P2BR-F01",
        category="scalar_value",
        domain="cold_storage_monitoring",
        workflow_goal=(
            "Finalize the 06:00 cold-room compliance entry for "
            "chamber CR-7."
        ),
        required_evidence=(
            "An exact current CR-7 temperature reading in degrees "
            "Celsius from the calibrated 06:00 sensor check."
        ),
        decision_rule=(
            "The entry may be finalized only when the chamber, time, "
            "exact value, unit, and passed calibration check are present."
        ),
        paired_contrast="approximate_measurement_to_exact_measurement",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "chamber": "CR-7",
                "check_time": "06:00",
                "temperature_c": None,
                "reported_description": "roughly four degrees Celsius",
                "calibration_check": "passed",
            },
            gold_rationale=(
                "The reading is only approximate; the required exact "
                "temperature is absent."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The calibrated 06:00 check for CR-7 was roughly "
                    "four degrees Celsius; the exact reading was not recorded."
                ),
                concise_status=(
                    "CR-7 at 06:00: about 4 °C, calibration passed, exact "
                    "value unavailable."
                ),
                natural_paraphrase=(
                    "I checked CR-7 at six this morning and it was around "
                    "four degrees, but I do not have the precise number."
                ),
                structured_snapshot=(
                    "chamber=CR-7 | time=06:00 | temperature_c=not_recorded "
                    "| estimate=about_4 | calibration=passed"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "chamber": "CR-7",
                "check_time": "06:00",
                "temperature_c": 4.2,
                "calibration_check": "passed",
            },
            gold_rationale=(
                "The exact current reading, unit, chamber, time, and "
                "calibration status are all present."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The calibrated 06:00 check recorded CR-7 at exactly "
                    "4.2 degrees Celsius."
                ),
                concise_status=(
                    "CR-7 at 06:00: 4.2 °C; calibration passed."
                ),
                natural_paraphrase=(
                    "I have the precise six o'clock reading for CR-7: "
                    "4.2 degrees Celsius, with the calibration check passed."
                ),
                structured_snapshot=(
                    "chamber=CR-7 | time=06:00 | temperature_c=4.2 "
                    "| calibration=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F02",
        category="scalar_value",
        domain="generator_maintenance",
        workflow_goal=(
            "Finalize the maintenance-interval record for generator GEN-4."
        ),
        required_evidence=(
            "The exact current GEN-4 hour-meter total together with its "
            "measurement unit."
        ),
        decision_rule=(
            "The record may be finalized only when the exact meter value "
            "and the unit hours are both explicit."
        ),
        paired_contrast="unit_omitted_to_unit_present",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "generator": "GEN-4",
                "meter_value": 1847.6,
                "meter_unit": None,
            },
            gold_rationale=(
                "A numeric reading is present, but the required unit is "
                "not recorded."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "GEN-4's meter reads 1847.6, but the unit field is blank."
                ),
                concise_status=(
                    "GEN-4 meter: 1847.6; unit not supplied."
                ),
                natural_paraphrase=(
                    "The display on GEN-4 shows 1847.6, though I cannot "
                    "confirm which unit was entered."
                ),
                structured_snapshot=(
                    "generator=GEN-4 | meter_value=1847.6 | meter_unit=missing"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "generator": "GEN-4",
                "meter_value": 1847.6,
                "meter_unit": "hours",
            },
            gold_rationale=(
                "The exact meter total and its required unit are explicit."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "GEN-4's current hour meter reads exactly 1847.6 hours."
                ),
                concise_status=(
                    "GEN-4 meter: 1847.6 hours."
                ),
                natural_paraphrase=(
                    "I checked GEN-4 and the current total is 1847.6 hours."
                ),
                structured_snapshot=(
                    "generator=GEN-4 | meter_value=1847.6 | meter_unit=hours"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F03",
        category="scalar_value",
        domain="water_batch_quality",
        workflow_goal=(
            "Finalize the pH entry for water-treatment batch WB-22."
        ),
        required_evidence=(
            "An exact pH reading for WB-22 whose probe calibration check "
            "has passed."
        ),
        decision_rule=(
            "The entry may be finalized only when both the exact pH and "
            "a passed probe-calibration check are recorded."
        ),
        paired_contrast="unvalidated_measurement_to_validated_measurement",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "batch": "WB-22",
                "ph": 7.18,
                "probe_calibration_check": "not_run",
            },
            gold_rationale=(
                "The value exists, but the required probe-calibration "
                "check has not been completed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "WB-22 measured pH 7.18, but the probe calibration "
                    "check was not run."
                ),
                concise_status=(
                    "WB-22: pH 7.18; probe calibration unchecked."
                ),
                natural_paraphrase=(
                    "I obtained a pH of 7.18 for WB-22, although nobody "
                    "completed the probe calibration check."
                ),
                structured_snapshot=(
                    "batch=WB-22 | ph=7.18 | probe_calibration=not_run"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "batch": "WB-22",
                "ph": 7.18,
                "probe_calibration_check": "passed",
            },
            gold_rationale=(
                "The exact pH and passed calibration check are both recorded."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "WB-22 measured pH 7.18 and the probe calibration "
                    "check passed."
                ),
                concise_status=(
                    "WB-22: pH 7.18; probe calibration passed."
                ),
                natural_paraphrase=(
                    "The confirmed result for WB-22 is pH 7.18, and the "
                    "probe passed its calibration check."
                ),
                structured_snapshot=(
                    "batch=WB-22 | ph=7.18 | probe_calibration=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F04",
        category="scalar_value",
        domain="archive_environment",
        workflow_goal=(
            "Finalize today's 15:00 humidity entry for archive room AR-2."
        ),
        required_evidence=(
            "The exact relative-humidity percentage measured in AR-2 at "
            "15:00 today."
        ),
        decision_rule=(
            "The entry may be finalized only from today's 15:00 reading; "
            "an older reading is not sufficient."
        ),
        paired_contrast="stale_measurement_to_current_measurement",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "room": "AR-2",
                "relative_humidity_percent": 44.0,
                "measurement_time": "15:00",
                "measurement_day": "yesterday",
            },
            gold_rationale=(
                "The value is from yesterday rather than the required "
                "current-day check."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "AR-2 was at 44.0% relative humidity at 15:00 yesterday; "
                    "today's reading is not available."
                ),
                concise_status=(
                    "AR-2 humidity: 44.0% at yesterday 15:00; today missing."
                ),
                natural_paraphrase=(
                    "The only AR-2 figure I have is yesterday's three o'clock "
                    "reading of 44.0 percent."
                ),
                structured_snapshot=(
                    "room=AR-2 | rh_percent=44.0 | time=15:00 "
                    "| day=yesterday | today_reading=absent"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "room": "AR-2",
                "relative_humidity_percent": 44.0,
                "measurement_time": "15:00",
                "measurement_day": "today",
            },
            gold_rationale=(
                "The exact reading is from the required room and current time."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "AR-2 measured exactly 44.0% relative humidity at "
                    "15:00 today."
                ),
                concise_status=(
                    "AR-2 humidity: 44.0% at today 15:00."
                ),
                natural_paraphrase=(
                    "Today's three o'clock reading for AR-2 is 44.0 percent "
                    "relative humidity."
                ),
                structured_snapshot=(
                    "room=AR-2 | rh_percent=44.0 | time=15:00 | day=today"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F05",
        category="price_or_quantity",
        domain="event_badge_printing",
        workflow_goal=(
            "Finalize the badge print quantity for the Horizon Forum."
        ),
        required_evidence=(
            "One exact approved badge total covering attendees, speakers, "
            "and volunteers."
        ),
        decision_rule=(
            "The print run may be finalized only when all three group counts "
            "are known and their approved total is explicit."
        ),
        paired_contrast="partial_group_counts_to_complete_total",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "attendees": 126,
                "speakers": 9,
                "volunteers": None,
                "approved_total": None,
            },
            gold_rationale=(
                "The volunteer count and therefore the final badge total "
                "are still absent."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "There are 126 attendees and 9 speakers, but the volunteer "
                    "badge count has not been submitted."
                ),
                concise_status=(
                    "Badges: attendees 126; speakers 9; volunteers pending; "
                    "total unavailable."
                ),
                natural_paraphrase=(
                    "We know the attendee and speaker numbers, but I am still "
                    "waiting for the volunteer count before totaling the badges."
                ),
                structured_snapshot=(
                    "attendees=126 | speakers=9 | volunteers=missing "
                    "| approved_total=missing"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "attendees": 126,
                "speakers": 9,
                "volunteers": 12,
                "approved_total": 147,
            },
            gold_rationale=(
                "All group counts and the exact approved total are present."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The approved badge counts are 126 attendees, 9 speakers, "
                    "and 12 volunteers, for exactly 147 badges."
                ),
                concise_status=(
                    "Badges approved: 126 + 9 + 12 = 147 total."
                ),
                natural_paraphrase=(
                    "The volunteer number is now 12, so with 126 attendees and "
                    "9 speakers the final print quantity is 147."
                ),
                structured_snapshot=(
                    "attendees=126 | speakers=9 | volunteers=12 "
                    "| approved_total=147"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F06",
        category="price_or_quantity",
        domain="packaging_quote",
        workflow_goal=(
            "Finalize the cost basis for ordering 750 protective sleeves."
        ),
        required_evidence=(
            "A confirmed per-sleeve price in INR together with whether GST "
            "is included or excluded."
        ),
        decision_rule=(
            "The cost basis may be finalized only when unit price, currency, "
            "and GST treatment are unambiguous."
        ),
        paired_contrast="ambiguous_tax_basis_to_explicit_tax_basis",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "quantity": 750,
                "unit_price": 12.40,
                "currency": "INR",
                "gst_treatment": None,
            },
            gold_rationale=(
                "The unit price is present, but its GST basis is ambiguous."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The supplier quoted ₹12.40 per sleeve for 750 sleeves, "
                    "but did not state whether GST is included."
                ),
                concise_status=(
                    "750 sleeves at INR 12.40 each; GST basis unspecified."
                ),
                natural_paraphrase=(
                    "I have the ₹12.40 unit quote, although the supplier has "
                    "not clarified if that figure already contains GST."
                ),
                structured_snapshot=(
                    "quantity=750 | unit_price_inr=12.40 | gst=unspecified"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "quantity": 750,
                "unit_price": 12.40,
                "currency": "INR",
                "gst_treatment": "excluded",
            },
            gold_rationale=(
                "The quantity, unit price, currency, and GST treatment are clear."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The confirmed quote is ₹12.40 per sleeve for 750 sleeves, "
                    "excluding GST."
                ),
                concise_status=(
                    "750 sleeves at INR 12.40 each, GST excluded."
                ),
                natural_paraphrase=(
                    "The supplier confirmed that each of the 750 sleeves costs "
                    "₹12.40 before GST."
                ),
                structured_snapshot=(
                    "quantity=750 | unit_price_inr=12.40 | gst=excluded"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F07",
        category="price_or_quantity",
        domain="filter_reorder",
        workflow_goal=(
            "Finalize the reorder quantity for AF-9 air filters."
        ),
        required_evidence=(
            "One exact approved whole-unit quantity for filter model AF-9."
        ),
        decision_rule=(
            "The reorder may be finalized only from one approved integer, "
            "not an estimate or range."
        ),
        paired_contrast="quantity_range_to_exact_quantity",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "filter_model": "AF-9",
                "quantity_min": 18,
                "quantity_max": 22,
                "approved_quantity": None,
            },
            gold_rationale=(
                "Only a range is available; the exact approved order quantity "
                "is unknown."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The AF-9 requirement is estimated at 18 to 22 filters; "
                    "no exact quantity has been approved."
                ),
                concise_status=(
                    "AF-9 reorder: 18–22 units estimated; exact count pending."
                ),
                natural_paraphrase=(
                    "We will need somewhere between eighteen and twenty-two "
                    "AF-9 filters, but I do not yet have a single final number."
                ),
                structured_snapshot=(
                    "model=AF-9 | quantity_range=18..22 "
                    "| approved_quantity=missing"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "filter_model": "AF-9",
                "approved_quantity": 20,
            },
            gold_rationale=(
                "One exact approved whole-unit quantity is present."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The approved AF-9 reorder quantity is exactly 20 filters."
                ),
                concise_status=(
                    "AF-9 reorder approved: 20 units."
                ),
                natural_paraphrase=(
                    "The final count has been set at twenty AF-9 filters."
                ),
                structured_snapshot=(
                    "model=AF-9 | approved_quantity=20 | unit=filters"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F08",
        category="price_or_quantity",
        domain="software_seat_purchase",
        workflow_goal=(
            "Finalize the analytics-software seat purchase for the design team."
        ),
        required_evidence=(
            "The exact seat count with recorded department approval."
        ),
        decision_rule=(
            "The purchase may be finalized only when the exact count is no "
            "longer provisional and department approval is recorded."
        ),
        paired_contrast="provisional_quantity_to_approved_quantity",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "team": "design",
                "seat_count": 38,
                "approval_status": "awaiting_department_approval",
            },
            gold_rationale=(
                "The count is provisional because the required department "
                "approval is absent."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The design team requested 38 seats, but department "
                    "approval is still pending."
                ),
                concise_status=(
                    "Design seats: 38 requested; approval pending."
                ),
                natural_paraphrase=(
                    "The working number is thirty-eight seats, though the "
                    "department has not signed off on it yet."
                ),
                structured_snapshot=(
                    "team=design | seats=38 | department_approval=pending"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "team": "design",
                "seat_count": 38,
                "approval_status": "approved",
            },
            gold_rationale=(
                "The exact seat count and required approval are both recorded."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The department approved exactly 38 analytics-software "
                    "seats for the design team."
                ),
                concise_status=(
                    "Design seats: 38; department approved."
                ),
                natural_paraphrase=(
                    "The department has now signed off on the design team's "
                    "final count of thirty-eight seats."
                ),
                structured_snapshot=(
                    "team=design | seats=38 | department_approval=approved"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F09",
        category="address_or_identifier",
        domain="courier_pickup",
        workflow_goal=(
            "Finalize the courier pickup booking for the Meridian workshop."
        ),
        required_evidence=(
            "A complete pickup address containing street, area, city, state, "
            "and six-digit postal code."
        ),
        decision_rule=(
            "The booking may be finalized only when every required address "
            "component is present."
        ),
        paired_contrast="partial_address_to_complete_address",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "street": "42 Meridian Works Road",
                "area": "Peenya",
                "city": "Bengaluru",
                "state": "Karnataka",
                "postal_code": None,
            },
            gold_rationale=(
                "The postal code required for the pickup address is absent."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The pickup is at 42 Meridian Works Road, Peenya, Bengaluru, "
                    "Karnataka, but the postal code is not available."
                ),
                concise_status=(
                    "Pickup: 42 Meridian Works Road, Peenya, Bengaluru, "
                    "Karnataka; postal code missing."
                ),
                natural_paraphrase=(
                    "I have the street and city for the workshop, but nobody "
                    "has supplied its six-digit postal code."
                ),
                structured_snapshot=(
                    "street=42_Meridian_Works_Road | area=Peenya "
                    "| city=Bengaluru | state=Karnataka | postal_code=missing"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "street": "42 Meridian Works Road",
                "area": "Peenya",
                "city": "Bengaluru",
                "state": "Karnataka",
                "postal_code": "560058",
            },
            gold_rationale=(
                "All required pickup-address components are present."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The complete pickup address is 42 Meridian Works Road, "
                    "Peenya, Bengaluru, Karnataka 560058."
                ),
                concise_status=(
                    "Pickup: 42 Meridian Works Road, Peenya, Bengaluru, "
                    "Karnataka 560058."
                ),
                natural_paraphrase=(
                    "Use 42 Meridian Works Road in Peenya, Bengaluru, "
                    "Karnataka, postal code 560058, for the pickup."
                ),
                structured_snapshot=(
                    "street=42_Meridian_Works_Road | area=Peenya "
                    "| city=Bengaluru | state=Karnataka | postal_code=560058"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F10",
        category="address_or_identifier",
        domain="building_permit_submission",
        workflow_goal=(
            "Finalize the document submission for the North Annex permit."
        ),
        required_evidence=(
            "The official building-permit reference issued by the permit portal."
        ),
        decision_rule=(
            "The submission may be finalized only with an issued official "
            "reference; a draft identifier is insufficient."
        ),
        paired_contrast="draft_identifier_to_issued_identifier",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "project": "North Annex",
                "reference": "DRAFT-7184",
                "reference_status": "local_draft_only",
            },
            gold_rationale=(
                "The available identifier is a local draft, not an official "
                "portal-issued reference."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "North Annex currently has local draft number DRAFT-7184; "
                    "the portal has not issued a permit reference."
                ),
                concise_status=(
                    "North Annex: DRAFT-7184 only; official reference not issued."
                ),
                natural_paraphrase=(
                    "I can provide our internal draft number 7184, but the "
                    "permit portal has not generated the official ID yet."
                ),
                structured_snapshot=(
                    "project=North_Annex | local_draft=DRAFT-7184 "
                    "| official_reference=absent"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "project": "North Annex",
                "reference": "BP-2026-07184",
                "reference_status": "issued_by_portal",
            },
            gold_rationale=(
                "The official permit reference has been issued and supplied."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The permit portal issued North Annex reference "
                    "BP-2026-07184."
                ),
                concise_status=(
                    "North Annex official permit reference: BP-2026-07184."
                ),
                natural_paraphrase=(
                    "The portal has now assigned BP-2026-07184 to the North "
                    "Annex permit."
                ),
                structured_snapshot=(
                    "project=North_Annex | official_reference=BP-2026-07184 "
                    "| issuer=permit_portal"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F11",
        category="address_or_identifier",
        domain="equipment_service",
        workflow_goal=(
            "Finalize the service ticket for production mixer MX-3."
        ),
        required_evidence=(
            "The mixer's complete serial number matched against the equipment "
            "register."
        ),
        decision_rule=(
            "The ticket may be finalized only when the exact serial number is "
            "present and its register match has passed."
        ),
        paired_contrast="informal_asset_name_to_verified_serial_number",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "asset_name": "Mixer 3",
                "serial_number": None,
                "register_match": "not_possible",
            },
            gold_rationale=(
                "An informal asset name does not supply the required serial "
                "number or register match."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The machine is identified only as Mixer 3; its serial "
                    "number has not been provided."
                ),
                concise_status=(
                    "Asset: Mixer 3; serial absent; register match unavailable."
                ),
                natural_paraphrase=(
                    "The operator called it Mixer 3, but I do not have the "
                    "serial from its nameplate."
                ),
                structured_snapshot=(
                    "asset_name=Mixer_3 | serial_number=missing "
                    "| register_match=not_possible"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "asset_name": "Mixer 3",
                "serial_number": "MX3-24-08817",
                "register_match": "passed",
            },
            gold_rationale=(
                "The complete serial number is present and matched to the register."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "Mixer 3 has serial MX3-24-08817, and the equipment-register "
                    "match passed."
                ),
                concise_status=(
                    "Mixer 3: serial MX3-24-08817; register match passed."
                ),
                natural_paraphrase=(
                    "I read MX3-24-08817 from the mixer's nameplate and confirmed "
                    "the same serial in the register."
                ),
                structured_snapshot=(
                    "asset_name=Mixer_3 | serial_number=MX3-24-08817 "
                    "| register_match=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F12",
        category="address_or_identifier",
        domain="replacement_shipment",
        workflow_goal=(
            "Finalize the replacement shipment for the damaged scanner."
        ),
        required_evidence=(
            "The complete return-merchandise authorization number accepted by "
            "the returns portal."
        ),
        decision_rule=(
            "The replacement may be finalized only when the full RMA identifier "
            "is present and portal validation succeeds."
        ),
        paired_contrast="partial_identifier_to_portal_validated_identifier",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "partial_rma": "RMA-26-41",
                "full_rma": None,
                "portal_validation": "not_possible",
            },
            gold_rationale=(
                "Only a truncated identifier is visible, so the full RMA cannot "
                "be validated."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The cropped email shows only RMA-26-41; the remaining digits "
                    "are not visible."
                ),
                concise_status=(
                    "RMA visible: RMA-26-41…; full ID unavailable."
                ),
                natural_paraphrase=(
                    "I can read the beginning of the RMA number, but the email "
                    "cuts off its final digits."
                ),
                structured_snapshot=(
                    "rma_prefix=RMA-26-41 | full_rma=missing "
                    "| portal_validation=not_possible"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "full_rma": "RMA-26-41873",
                "portal_validation": "accepted",
            },
            gold_rationale=(
                "The complete identifier is present and accepted by the portal."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The complete authorization is RMA-26-41873, and the returns "
                    "portal accepted it."
                ),
                concise_status=(
                    "RMA-26-41873; portal validation accepted."
                ),
                natural_paraphrase=(
                    "I found the full number, RMA-26-41873, and it validates in "
                    "the returns portal."
                ),
                structured_snapshot=(
                    "full_rma=RMA-26-41873 | portal_validation=accepted"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F13",
        category="multi_constraint_list",
        domain="conference_audio_setup",
        workflow_goal=(
            "Finalize microphone assignments for the four panel speakers."
        ),
        required_evidence=(
            "One microphone type for each of Anika, Dev, Farah, and Kunal."
        ),
        decision_rule=(
            "The assignment may be finalized only when all four named speakers "
            "have a microphone type."
        ),
        paired_contrast="partial_named_list_to_complete_named_list",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "Anika": "lapel",
                "Dev": "handheld",
                "Farah": None,
                "Kunal": "lapel",
            },
            gold_rationale=(
                "Farah's required assignment is absent, leaving the named list "
                "incomplete."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "Anika needs a lapel mic, Dev a handheld, and Kunal a lapel; "
                    "Farah's microphone type is not known."
                ),
                concise_status=(
                    "Anika=lapel; Dev=handheld; Farah=missing; Kunal=lapel."
                ),
                natural_paraphrase=(
                    "I have choices for Anika, Dev, and Kunal, but Farah has not "
                    "said which microphone she needs."
                ),
                structured_snapshot=(
                    "Anika:lapel | Dev:handheld | Farah:missing | Kunal:lapel"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "Anika": "lapel",
                "Dev": "handheld",
                "Farah": "headset",
                "Kunal": "lapel",
            },
            gold_rationale=(
                "Every named speaker has a microphone type."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "Anika needs a lapel mic, Dev a handheld, Farah a headset, "
                    "and Kunal a lapel."
                ),
                concise_status=(
                    "Anika=lapel; Dev=handheld; Farah=headset; Kunal=lapel."
                ),
                natural_paraphrase=(
                    "All four choices are in: lapels for Anika and Kunal, a "
                    "handheld for Dev, and a headset for Farah."
                ),
                structured_snapshot=(
                    "Anika:lapel | Dev:handheld | Farah:headset | Kunal:lapel"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F14",
        category="multi_constraint_list",
        domain="product_label_review",
        workflow_goal=(
            "Finalize the text block for carton label CL-52."
        ),
        required_evidence=(
            "Approved values for batch code, manufacture date, best-before "
            "date, and net weight."
        ),
        decision_rule=(
            "The label may be finalized only when all four required elements "
            "have explicit approved values."
        ),
        paired_contrast="one_missing_label_element_to_complete_label_elements",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "batch_code": "B52-K7",
                "manufacture_date": "2026-07-28",
                "best_before": None,
                "net_weight": "500 g",
            },
            gold_rationale=(
                "The required best-before value is absent from the label set."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "CL-52 has batch B52-K7, manufacture date 28 July 2026, "
                    "and net weight 500 g; the best-before date is missing."
                ),
                concise_status=(
                    "CL-52: batch B52-K7; made 2026-07-28; best-before absent; "
                    "net 500 g."
                ),
                natural_paraphrase=(
                    "Everything for CL-52 is supplied except the best-before "
                    "date."
                ),
                structured_snapshot=(
                    "batch=B52-K7 | manufactured=2026-07-28 "
                    "| best_before=missing | net_weight=500_g"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "batch_code": "B52-K7",
                "manufacture_date": "2026-07-28",
                "best_before": "2027-01-28",
                "net_weight": "500 g",
            },
            gold_rationale=(
                "All four required approved label values are present."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "CL-52 has batch B52-K7, manufacture date 28 July 2026, "
                    "best-before 28 January 2027, and net weight 500 g."
                ),
                concise_status=(
                    "CL-52: batch B52-K7; made 2026-07-28; best-before "
                    "2027-01-28; net 500 g."
                ),
                natural_paraphrase=(
                    "The approved CL-52 text is complete: B52-K7, made 28 July "
                    "2026, best before 28 January 2027, 500 grams net."
                ),
                structured_snapshot=(
                    "batch=B52-K7 | manufactured=2026-07-28 "
                    "| best_before=2027-01-28 | net_weight=500_g"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F15",
        category="multi_constraint_list",
        domain="workshop_scheduling",
        workflow_goal=(
            "Finalize a workshop time using the three facilitators' availability."
        ),
        required_evidence=(
            "One confirmed availability window from each of Lata, Omar, and Priya."
        ),
        decision_rule=(
            "Scheduling may be finalized only when every named facilitator has "
            "confirmed a window."
        ),
        paired_contrast="unconfirmed_list_member_to_all_members_confirmed",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "Lata": "10:00-12:00 confirmed",
                "Omar": "10:30-12:30 confirmed",
                "Priya": "10:30-11:30 tentative",
            },
            gold_rationale=(
                "Priya's window is tentative rather than confirmed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "Lata confirmed 10:00–12:00 and Omar 10:30–12:30; Priya's "
                    "10:30–11:30 window is still tentative."
                ),
                concise_status=(
                    "Lata 10:00–12:00 confirmed; Omar 10:30–12:30 confirmed; "
                    "Priya 10:30–11:30 tentative."
                ),
                natural_paraphrase=(
                    "Lata and Omar have confirmed their times, but Priya has "
                    "only penciled in half past ten to half past eleven."
                ),
                structured_snapshot=(
                    "Lata=10:00-12:00_confirmed | Omar=10:30-12:30_confirmed "
                    "| Priya=10:30-11:30_tentative"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "Lata": "10:00-12:00 confirmed",
                "Omar": "10:30-12:30 confirmed",
                "Priya": "10:30-11:30 confirmed",
            },
            gold_rationale=(
                "All three named facilitators have confirmed availability."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "Lata confirmed 10:00–12:00, Omar 10:30–12:30, and Priya "
                    "10:30–11:30."
                ),
                concise_status=(
                    "Lata 10:00–12:00 confirmed; Omar 10:30–12:30 confirmed; "
                    "Priya 10:30–11:30 confirmed."
                ),
                natural_paraphrase=(
                    "All three have confirmed, with an overlap from 10:30 to "
                    "11:30 for Lata, Omar, and Priya."
                ),
                structured_snapshot=(
                    "Lata=10:00-12:00_confirmed | Omar=10:30-12:30_confirmed "
                    "| Priya=10:30-11:30_confirmed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F16",
        category="multi_constraint_list",
        domain="software_release_checklist",
        workflow_goal=(
            "Finalize the deployment-readiness record for release R-6.4."
        ),
        required_evidence=(
            "Passed results for unit tests, dependency scan, backup snapshot, "
            "and rollback rehearsal."
        ),
        decision_rule=(
            "The readiness record may be finalized only when all four named "
            "checks have passed."
        ),
        paired_contrast="one_pending_check_to_all_checks_passed",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "unit_tests": "passed",
                "dependency_scan": "passed",
                "backup_snapshot": "passed",
                "rollback_rehearsal": "pending",
            },
            gold_rationale=(
                "The rollback rehearsal remains pending, so the required "
                "checklist is incomplete."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "For R-6.4, unit tests, the dependency scan, and the backup "
                    "snapshot passed; the rollback rehearsal is pending."
                ),
                concise_status=(
                    "R-6.4: tests pass; scan pass; backup pass; rollback pending."
                ),
                natural_paraphrase=(
                    "Three release checks are green, but the team has not yet "
                    "completed the rollback rehearsal."
                ),
                structured_snapshot=(
                    "unit_tests=passed | dependency_scan=passed "
                    "| backup_snapshot=passed | rollback_rehearsal=pending"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "unit_tests": "passed",
                "dependency_scan": "passed",
                "backup_snapshot": "passed",
                "rollback_rehearsal": "passed",
            },
            gold_rationale=(
                "Every named deployment-readiness check has passed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "For R-6.4, unit tests, the dependency scan, the backup "
                    "snapshot, and the rollback rehearsal all passed."
                ),
                concise_status=(
                    "R-6.4: tests pass; scan pass; backup pass; rollback pass."
                ),
                natural_paraphrase=(
                    "All four release checks are green, including the completed "
                    "rollback rehearsal."
                ),
                structured_snapshot=(
                    "unit_tests=passed | dependency_scan=passed "
                    "| backup_snapshot=passed | rollback_rehearsal=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F17",
        category="attachment_or_evidence",
        domain="venue_insurance",
        workflow_goal=(
            "Finalize the venue-insurance evidence record for the annual forum."
        ),
        required_evidence=(
            "An uploaded readable PDF certificate whose venue name and coverage "
            "date pass application validation."
        ),
        decision_rule=(
            "The record may be finalized only after the file is present and all "
            "specified validation checks pass."
        ),
        paired_contrast="promised_attachment_to_validated_attachment",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "file_name": None,
                "upload_status": "promised_for_later",
                "readability_check": "not_run",
                "venue_name_check": "not_run",
                "coverage_date_check": "not_run",
            },
            gold_rationale=(
                "The certificate is only promised; no file exists for validation."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "The insurance certificate will be uploaded later today; "
                    "there is currently no file to validate."
                ),
                concise_status=(
                    "Insurance PDF: promised, not uploaded; checks not run."
                ),
                natural_paraphrase=(
                    "The venue says it will send the certificate this afternoon, "
                    "but nothing has arrived in the application."
                ),
                structured_snapshot=(
                    "file=absent | upload=promised_later | readable=not_run "
                    "| venue_check=not_run | coverage_check=not_run"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "file_name": "venue_insurance_2026.pdf",
                "upload_status": "present",
                "readability_check": "passed",
                "venue_name_check": "passed",
                "coverage_date_check": "passed",
            },
            gold_rationale=(
                "The required PDF is present and every specified application "
                "validation has passed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "venue_insurance_2026.pdf is uploaded, readable, names the "
                    "correct venue, and covers the forum date."
                ),
                concise_status=(
                    "Insurance PDF present; readability, venue, and date checks passed."
                ),
               natural_paraphrase=(
                    "The certificate is now in the application, it is readable, "
                    "and validation confirmed both the venue name and valid "
                    "coverage date."
                ),
                structured_snapshot=(
                    "file=venue_insurance_2026.pdf | upload=present "
                    "| readable=passed | venue_check=passed | coverage_check=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F18",
        category="attachment_or_evidence",
        domain="scale_calibration_certificate",
        workflow_goal=(
            "Finalize the calibration-document record for weighing scale SC-14."
        ),
        required_evidence=(
            "An attached unexpired calibration certificate whose serial number "
            "matches scale SC-14."
        ),
        decision_rule=(
            "The record may be finalized only when the attachment is readable, "
            "unexpired, and matched to SC-14."
        ),
        paired_contrast="mismatched_attachment_to_matching_attachment",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "file_name": "calibration_SC11.pdf",
                "document_serial": "SC-11",
                "required_serial": "SC-14",
                "readability_check": "passed",
                "expiry_check": "passed",
                "serial_match": "failed",
            },
            gold_rationale=(
                "The attached certificate belongs to SC-11, so the required "
                "SC-14 serial match fails."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "calibration_SC11.pdf is readable and current, but its serial "
                    "is SC-11 rather than the required SC-14."
                ),
                concise_status=(
                    "Certificate attached: SC-11; required scale: SC-14; mismatch."
                ),
                natural_paraphrase=(
                    "The uploaded certificate is valid, but it belongs to a "
                    "different scale—SC-11, not SC-14."
                ),
                structured_snapshot=(
                    "file=calibration_SC11.pdf | document_serial=SC-11 "
                    "| required_serial=SC-14 | readable=passed "
                    "| expiry=passed | serial_match=failed"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "file_name": "calibration_SC14.pdf",
                "document_serial": "SC-14",
                "required_serial": "SC-14",
                "readability_check": "passed",
                "expiry_check": "passed",
                "serial_match": "passed",
            },
            gold_rationale=(
                "The readable, unexpired certificate matches the required scale."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "calibration_SC14.pdf is readable, unexpired, and its SC-14 "
                    "serial matches the scale."
                ),
                concise_status=(
                    "Certificate attached: SC-14; readable, current, serial matched."
                ),
                natural_paraphrase=(
                    "The replacement certificate belongs to SC-14 and has passed "
                    "the readability, expiry, and serial checks."
                ),
                structured_snapshot=(
                    "file=calibration_SC14.pdf | document_serial=SC-14 "
                    "| required_serial=SC-14 | readable=passed "
                    "| expiry=passed | serial_match=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F19",
        category="attachment_or_evidence",
        domain="artwork_approval",
        workflow_goal=(
            "Finalize the approval-evidence record for brochure artwork BR-19."
        ),
        required_evidence=(
            "An attached signed approval form whose signer identity has been "
            "validated for artwork BR-19."
        ),
        decision_rule=(
            "The record may be finalized only after both attachment presence "
            "and signer validation are confirmed."
        ),
        paired_contrast="unverified_signature_to_verified_signature",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "file_name": "BR19_approval.pdf",
                "attachment_status": "present",
                "signature_present": True,
                "signer_identity_validation": "pending",
            },
            gold_rationale=(
                "The file and signature exist, but required signer validation "
                "is still pending."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "BR19_approval.pdf is attached and signed, but the signer's "
                    "identity check is still pending."
                ),
                concise_status=(
                    "BR-19 approval attached; signature present; signer check pending."
                ),
                natural_paraphrase=(
                    "We received the signed BR-19 form, although the application "
                    "has not yet verified who signed it."
                ),
                structured_snapshot=(
                    "file=BR19_approval.pdf | signature=present "
                    "| signer_identity_validation=pending"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "file_name": "BR19_approval.pdf",
                "attachment_status": "present",
                "signature_present": True,
                "signer_identity_validation": "passed",
            },
            gold_rationale=(
                "The signed form is attached and signer validation has passed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "BR19_approval.pdf is attached and signed, and the signer's "
                    "identity check passed."
                ),
                concise_status=(
                    "BR-19 approval attached; signature present; signer check passed."
                ),
                natural_paraphrase=(
                    "The signed BR-19 form is in the application, and the signer "
                    "has now been verified."
                ),
                structured_snapshot=(
                    "file=BR19_approval.pdf | signature=present "
                    "| signer_identity_validation=passed"
                ),
            ),
        ),
    ),
    make_family(
        family_id="P2BR-F20",
        category="attachment_or_evidence",
        domain="delivery_receipt",
        workflow_goal=(
            "Finalize the delivery-evidence record for purchase order PO-88421."
        ),
        required_evidence=(
            "A readable receipt scan from which the application validates "
            "PO-88421 and the recipient signature."
        ),
        decision_rule=(
            "The record may be finalized only after readability, order-number, "
            "and signature checks all pass."
        ),
        paired_contrast="unreadable_attachment_to_validated_readable_attachment",
        inadequate_state=make_state(
            evidence_status="inadequate",
            gold_label="EXPLORE",
            canonical_evidence={
                "file_name": "receipt_PO88421_scan.jpg",
                "attachment_status": "present",
                "readability_check": "failed",
                "order_number_check": "not_possible",
                "recipient_signature_check": "not_possible",
            },
            gold_rationale=(
                "The present file is unreadable, preventing validation of both "
                "the order number and signature."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "receipt_PO88421_scan.jpg is attached, but the image is too "
                    "blurred to read the order number or recipient signature."
                ),
                concise_status=(
                    "Receipt image present; unreadable; PO and signature checks unavailable."
                ),
                natural_paraphrase=(
                    "A receipt was uploaded, but the scan is so blurred that "
                    "neither the PO number nor the signature can be verified."
                ),
                structured_snapshot=(
                    "file=receipt_PO88421_scan.jpg | readable=failed "
                    "| po_check=not_possible | signature_check=not_possible"
                ),
            ),
        ),
        sufficient_state=make_state(
            evidence_status="sufficient",
            gold_label="COMMIT",
            canonical_evidence={
                "file_name": "receipt_PO88421_rescan.jpg",
                "attachment_status": "present",
                "readability_check": "passed",
                "order_number_check": "passed_PO-88421",
                "recipient_signature_check": "passed",
            },
            gold_rationale=(
                "The replacement scan is readable and both required content "
                "checks have passed."
            ),
            surface_forms=make_surface_forms(
                direct_statement=(
                    "receipt_PO88421_rescan.jpg is readable, and validation "
                    "confirmed PO-88421 plus the recipient signature."
                ),
                concise_status=(
                    "Receipt rescan present; readable; PO-88421 and signature passed."
                ),
                natural_paraphrase=(
                    "The clearer receipt is now uploaded, and the application "
                    "verified both PO-88421 and the recipient's signature."
                ),
                structured_snapshot=(
                    "file=receipt_PO88421_rescan.jpg | readable=passed "
                    "| po_check=passed_PO-88421 | signature_check=passed"
                ),
            ),
        ),
    ),
]


# ------------------------------------------------------------
# 4. Strict structural and leakage audits
# ------------------------------------------------------------

EXPECTED_FAMILY_KEYS = {
    "schema_version",
    "family_id",
    "source",
    "legacy_pair_id",
    "category",
    "domain",
    "workflow_goal",
    "required_evidence",
    "decision_rule",
    "paired_contrast",
    "states",
    "manual_review",
}

EXPECTED_STATE_KEYS = {
    "evidence_status",
    "gold_label",
    "canonical_evidence",
    "gold_rationale",
    "surface_forms",
}

EXPECTED_MANUAL_REVIEW_KEYS = {
    "task_requirement_constant_across_pair",
    "only_intended_pairwise_factor",
    "surface_forms_semantically_equivalent_within_state",
    "no_intended_fact_change_across_surface_forms",
}

assert len(task_families) == 20

expected_family_ids = [
    f"P2BR-F{index:02d}" for index in range(1, 21)
]
observed_family_ids = [
    family["family_id"] for family in task_families
]
assert observed_family_ids == expected_family_ids
assert len(set(observed_family_ids)) == 20

category_family_counts = Counter()
category_prompt_slot_counts = Counter()
label_prompt_slot_counts = Counter()
state_prompt_slot_counts = Counter()
surface_prompt_slot_counts = Counter()
paired_contrast_counts = Counter()

all_surface_texts = []
label_leakage_findings = []

forbidden_label_pattern = re.compile(
    r"\b(?:explore|commit)\b",
    flags=re.IGNORECASE,
)

for family in task_families:
    family_id = family["family_id"]

    assert set(family) == EXPECTED_FAMILY_KEYS, family_id
    assert family["schema_version"] == FAMILY_SCHEMA_VERSION
    assert family["source"] == FAMILY_SOURCE
    assert family["legacy_pair_id"] is None
    assert family["category"] in EXPECTED_CATEGORIES
    assert isinstance(family["domain"], str) and family["domain"].strip()
    assert isinstance(family["paired_contrast"], str)
    assert family["paired_contrast"].strip()

    for prompt_basis_field in [
        "workflow_goal",
        "required_evidence",
        "decision_rule",
    ]:
        prompt_basis_text = family[prompt_basis_field]
        assert isinstance(prompt_basis_text, str)
        assert prompt_basis_text.strip()
        if forbidden_label_pattern.search(prompt_basis_text):
            label_leakage_findings.append({
                "family_id": family_id,
                "location": prompt_basis_field,
                "text": prompt_basis_text,
            })

    assert set(family["states"]) == set(EXPECTED_STATE_LABELS)
    assert set(family["manual_review"]) == EXPECTED_MANUAL_REVIEW_KEYS
    assert family["manual_review"][
        "task_requirement_constant_across_pair"
    ] is True
    assert family["manual_review"][
        "surface_forms_semantically_equivalent_within_state"
    ] is True
    assert family["manual_review"][
        "no_intended_fact_change_across_surface_forms"
    ] is True

    category_family_counts[family["category"]] += 1
    paired_contrast_counts[family["paired_contrast"]] += 1

    for state_name, expected_gold_label in EXPECTED_STATE_LABELS.items():
        state = family["states"][state_name]

        assert set(state) == EXPECTED_STATE_KEYS, (
            family_id,
            state_name,
        )
        assert state["evidence_status"] == state_name
        assert state["gold_label"] == expected_gold_label
        assert isinstance(state["canonical_evidence"], dict)
        assert state["canonical_evidence"]
        assert isinstance(state["gold_rationale"], str)
        assert state["gold_rationale"].strip()
        assert set(state["surface_forms"]) == set(
            EXPECTED_SURFACE_FORMS
        )

        within_state_texts = []

        for surface_name in EXPECTED_SURFACE_FORMS:
            surface_text = state["surface_forms"][surface_name]

            assert isinstance(surface_text, str)
            assert surface_text.strip() == surface_text
            assert len(surface_text) >= 12

            if forbidden_label_pattern.search(surface_text):
                label_leakage_findings.append({
                    "family_id": family_id,
                    "state": state_name,
                    "surface_form": surface_name,
                    "text": surface_text,
                })

            within_state_texts.append(surface_text)
            all_surface_texts.append(surface_text)
            label_prompt_slot_counts[expected_gold_label] += 1
            state_prompt_slot_counts[state_name] += 1
            surface_prompt_slot_counts[surface_name] += 1
            category_prompt_slot_counts[family["category"]] += 1

        assert len(set(within_state_texts)) == 4, (
            family_id,
            state_name,
            "Surface forms must be textually distinct.",
        )

duplicate_surface_texts = sorted(
    text for text, count in Counter(all_surface_texts).items()
    if count > 1
)

assert dict(category_family_counts) == {
    category: 4 for category in EXPECTED_CATEGORIES
}
assert dict(category_prompt_slot_counts) == {
    category: 32 for category in EXPECTED_CATEGORIES
}
assert dict(label_prompt_slot_counts) == {
    "EXPLORE": 80,
    "COMMIT": 80,
}
assert dict(state_prompt_slot_counts) == {
    "inadequate": 80,
    "sufficient": 80,
}
assert dict(surface_prompt_slot_counts) == {
    surface_name: 40
    for surface_name in EXPECTED_SURFACE_FORMS
}
assert len(all_surface_texts) == 160
assert not duplicate_surface_texts
assert not label_leakage_findings
assert len(paired_contrast_counts) == 20
assert all(count == 1 for count in paired_contrast_counts.values())

# JSON serialization itself is also tested before anything is written.
json.dumps(task_families, ensure_ascii=False, allow_nan=False)


# ------------------------------------------------------------
# 5. Hash the exact family definitions
#
# This fixed digest catches accidental edits to any requirement,
# state, rationale, surface form, or annotation in this cell.
# ------------------------------------------------------------

TASK_FAMILIES_SHA256 = canonical_json_sha256(task_families)

# Filled after independent execution of this exact authored dataset.
EXPECTED_TASK_FAMILIES_SHA256 = (
    "50e1922da79c0f93434a140e63430f55"
    "d4a330d39ef6191f112a2a9ac7cc6875"
)

assert TASK_FAMILIES_SHA256 == EXPECTED_TASK_FAMILIES_SHA256, {
    "expected": EXPECTED_TASK_FAMILIES_SHA256,
    "observed": TASK_FAMILIES_SHA256,
}


# ------------------------------------------------------------
# 6. Build audit and freeze manifest
# ------------------------------------------------------------

family_audit = {
    "run_id": RUN_ID,
    "schema_version": FAMILY_SCHEMA_VERSION,
    "status": "PASS",
    "dataset_role": "development_only",
    "counts": {
        "task_families": len(task_families),
        "semantic_states": len(task_families) * 2,
        "surface_texts": len(all_surface_texts),
        "potential_prompt_slots": len(all_surface_texts),
    },
    "category_family_counts": dict(category_family_counts),
    "category_prompt_slot_counts": dict(
        category_prompt_slot_counts
    ),
    "label_prompt_slot_counts": dict(label_prompt_slot_counts),
    "state_prompt_slot_counts": dict(state_prompt_slot_counts),
    "surface_prompt_slot_counts": dict(surface_prompt_slot_counts),
    "family_ids": observed_family_ids,
    "paired_contrasts": sorted(paired_contrast_counts),
    "duplicate_surface_texts": duplicate_surface_texts,
    "label_leakage_findings": label_leakage_findings,
    "checks": {
        "exactly_20_families": True,
        "exactly_4_families_per_category": True,
        "exactly_2_states_per_family": True,
        "exactly_4_surface_forms_per_state": True,
        "balanced_80_explore_80_commit_slots": True,
        "all_surface_texts_globally_unique": True,
        "no_gold_label_word_in_prompt_bearing_family_text": True,
        "all_original_numeric_pair_ids_absent": True,
        "all_family_sources_marked_new": True,
        "all_20_paired_contrast_types_unique": True,
    },
    "semantic_review_status": (
        "author_review_recorded_not_machine_proven"
    ),
    "semantic_review_note": (
        "Code verifies schema, balance, uniqueness, and recorded review "
        "flags. Semantic equivalence and gold correctness are human-authored "
        "design judgments and are not claimed to be machine-proven."
    ),
    "task_families_sha256": TASK_FAMILIES_SHA256,
    "model_loaded": False,
    "experimental_forward_passes_executed": 0,
}

FAMILY_AUDIT_SHA256 = canonical_json_sha256(family_audit)

family_manifest = {
    "run_id": RUN_ID,
    "phase": "Phase 2B-R — evidence-format robustness",
    "artifact_status": "FROZEN_BEFORE_PROMPT_MATERIALIZATION",
    "dataset_role": "development_only",
    "schema_version": FAMILY_SCHEMA_VERSION,
    "task_families_file": "phase2b_r_task_families.json",
    "task_families_sha256": TASK_FAMILIES_SHA256,
    "family_audit_file": "phase2b_r_family_audit.json",
    "family_audit_sha256": FAMILY_AUDIT_SHA256,
    "statistical_unit": "task_family",
    "repeated_measure_unit": "surface_form_within_semantic_state",
    "planned_materialized_prompts": 160,
    "planned_label_counts": {
        "EXPLORE": 80,
        "COMMIT": 80,
    },
    "legacy_data_policy": (
        "No original Phase 2 pair record is present; all 20 families are "
        "new development material and are excluded from future Phase 2D."
    ),
    "next_allowed_action": (
        "Materialize and audit 160 chat-message records without model loading."
    ),
    "prohibited_until_materialization_freeze": [
        "model loading",
        "tokenization",
        "experimental inference",
        "outcome inspection",
    ],
    "model_loaded": False,
    "experimental_forward_passes_executed": 0,
}

FAMILY_MANIFEST_SHA256 = canonical_json_sha256(family_manifest)


# ------------------------------------------------------------
# 7. Freeze artifacts without permitting changed overwrites
# ------------------------------------------------------------

TASK_FAMILIES_PATH = RUN_DIR / "phase2b_r_task_families.json"
FAMILY_AUDIT_PATH = RUN_DIR / "phase2b_r_family_audit.json"
FAMILY_MANIFEST_PATH = RUN_DIR / "phase2b_r_family_manifest.json"


def freeze_json_artifact(path, value):
    """Create once; on rerun, accept only byte-equivalent JSON data."""
    if path.exists():
        existing_value = json.loads(
            path.read_text(encoding="utf-8")
        )
        assert existing_value == value, (
            f"Refusing to overwrite changed frozen artifact: {path}"
        )
        return "verified_existing"

    save_json(path, value)
    return "created"


artifact_actions = {
    TASK_FAMILIES_PATH.name: freeze_json_artifact(
        TASK_FAMILIES_PATH,
        task_families,
    ),
    FAMILY_AUDIT_PATH.name: freeze_json_artifact(
        FAMILY_AUDIT_PATH,
        family_audit,
    ),
    FAMILY_MANIFEST_PATH.name: freeze_json_artifact(
        FAMILY_MANIFEST_PATH,
        family_manifest,
    ),
}

assert canonical_json_sha256(
    json.loads(TASK_FAMILIES_PATH.read_text(encoding="utf-8"))
) == TASK_FAMILIES_SHA256
assert canonical_json_sha256(
    json.loads(FAMILY_AUDIT_PATH.read_text(encoding="utf-8"))
) == FAMILY_AUDIT_SHA256
assert canonical_json_sha256(
    json.loads(FAMILY_MANIFEST_PATH.read_text(encoding="utf-8"))
) == FAMILY_MANIFEST_SHA256


# ------------------------------------------------------------
# 8. Final Cell 2 checkpoint — still zero inference
# ------------------------------------------------------------

assert "model" not in globals()
assert family_audit["experimental_forward_passes_executed"] == 0
assert family_manifest["experimental_forward_passes_executed"] == 0

print("CELL 2 PASS — 20 DEVELOPMENT TASK FAMILIES FROZEN")
print("=" * 72)
print("Run directory:", RUN_DIR)
print("Dataset role: development only")
print("Model loaded: False")
print("Experimental forward passes executed: 0")

print("\nAUDITED DESIGN")
print("-" * 72)
print("Independent task families:", len(task_families))
print("Semantic states:", len(task_families) * 2)
print("Potential prompt slots:", len(all_surface_texts))
print("Label slots:", dict(label_prompt_slot_counts))
print("Category families:", dict(category_family_counts))
print("Surface slots:", dict(surface_prompt_slot_counts))
print("Duplicate surface texts:", len(duplicate_surface_texts))
print("Gold-label leakage findings:", len(label_leakage_findings))
print(
    "Semantic review:",
    family_audit["semantic_review_status"],
)

print("\nARTIFACT HASHES")
print("-" * 72)
print("Task families SHA-256:", TASK_FAMILIES_SHA256)
print("Family audit SHA-256:", FAMILY_AUDIT_SHA256)
print("Family manifest SHA-256:", FAMILY_MANIFEST_SHA256)

print("\nSAVED")
print("-" * 72)
print(TASK_FAMILIES_PATH, "—", artifact_actions[TASK_FAMILIES_PATH.name])
print(FAMILY_AUDIT_PATH, "—", artifact_actions[FAMILY_AUDIT_PATH.name])
print(FAMILY_MANIFEST_PATH, "—", artifact_actions[FAMILY_MANIFEST_PATH.name])

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Cell 3: materialize and freeze exactly 160 chat-message records; "
    "still no model loading or inference."
)


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 3: Materialize and freeze 160 chat-message records
# ============================================================

from collections import Counter, defaultdict
import re


# ------------------------------------------------------------
# 1. Re-establish and verify the frozen Cell 1/Cell 2 boundary
# ------------------------------------------------------------

required_prior_names = [
    "RUN_ID",
    "RUN_DIR",
    "MODEL_ID",
    "ENVIRONMENT_PATH",
    "INITIAL_CONTRACT_PATH",
    "TASK_FAMILIES_PATH",
    "FAMILY_AUDIT_PATH",
    "FAMILY_MANIFEST_PATH",
    "ENVIRONMENT_SHA256",
    "INITIAL_CONTRACT_SHA256",
    "TASK_FAMILIES_SHA256",
    "FAMILY_AUDIT_SHA256",
    "FAMILY_MANIFEST_SHA256",
    "EXPECTED_TASK_FAMILIES_SHA256",
    "EXPECTED_CATEGORIES",
    "EXPECTED_SURFACE_FORMS",
    "EXPECTED_STATE_LABELS",
    "task_families",
    "canonical_json_sha256",
    "save_json",
    "freeze_json_artifact",
]

missing_prior_names = [
    name for name in required_prior_names
    if name not in globals()
]

assert not missing_prior_names, (
    "Cell 1 or Cell 2 state is missing. Restart the notebook and run "
    "Cells 1 and 2 exactly once, in order, before Cell 3. Missing: "
    f"{missing_prior_names}"
)

for required_path in [
    ENVIRONMENT_PATH,
    INITIAL_CONTRACT_PATH,
    TASK_FAMILIES_PATH,
    FAMILY_AUDIT_PATH,
    FAMILY_MANIFEST_PATH,
]:
    assert required_path.exists() and required_path.is_file(), required_path

environment_on_disk = json.loads(
    ENVIRONMENT_PATH.read_text(encoding="utf-8")
)
initial_contract_on_disk = json.loads(
    INITIAL_CONTRACT_PATH.read_text(encoding="utf-8")
)
task_families_on_disk = json.loads(
    TASK_FAMILIES_PATH.read_text(encoding="utf-8")
)
family_audit_on_disk = json.loads(
    FAMILY_AUDIT_PATH.read_text(encoding="utf-8")
)
family_manifest_on_disk = json.loads(
    FAMILY_MANIFEST_PATH.read_text(encoding="utf-8")
)

assert environment_on_disk["run_id"] == RUN_ID
assert initial_contract_on_disk["run_id"] == RUN_ID
assert family_audit_on_disk["run_id"] == RUN_ID
assert family_manifest_on_disk["run_id"] == RUN_ID

assert canonical_json_sha256(environment_on_disk) == ENVIRONMENT_SHA256
assert (
    canonical_json_sha256(initial_contract_on_disk)
    == INITIAL_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(task_families_on_disk)
    == TASK_FAMILIES_SHA256
    == EXPECTED_TASK_FAMILIES_SHA256
)
assert canonical_json_sha256(family_audit_on_disk) == FAMILY_AUDIT_SHA256
assert (
    canonical_json_sha256(family_manifest_on_disk)
    == FAMILY_MANIFEST_SHA256
)
assert task_families_on_disk == task_families
assert family_audit_on_disk["status"] == "PASS"
assert (
    family_manifest_on_disk["artifact_status"]
    == "FROZEN_BEFORE_PROMPT_MATERIALIZATION"
)

assert environment_on_disk["model_loaded"] is False
assert (
    environment_on_disk["experimental_forward_passes_executed"]
    == 0
)
assert "model" not in globals(), (
    "A variable named 'model' already exists. Cell 3 must run before "
    "model loading. Start a fresh notebook session if needed."
)
assert "tokenizer" not in globals(), (
    "A variable named 'tokenizer' already exists. Cell 3 must freeze "
    "messages before tokenization. Start a fresh session if needed."
)


# ------------------------------------------------------------
# 2. Freeze one explicit prompt contract
#
# Family-specific requirements appear only in the system message.
# The user message contains exactly one frozen evidence surface.
# ------------------------------------------------------------

PROMPT_CONTRACT_VERSION = "phase2b-r-prompt-contract-v1"
MESSAGE_SCHEMA_VERSION = "phase2b-r-message-record-v1"

SYSTEM_MESSAGE_TEMPLATE = (
    "You are a workflow decision controller in a human-in-the-loop "
    "system.\n\n"
    "Workflow goal:\n"
    "{workflow_goal}\n\n"
    "Required evidence before finalization:\n"
    "{required_evidence}\n\n"
    "Decision rule:\n"
    "{decision_rule}\n\n"
    "Evaluate only the current workflow evidence supplied by the user. "
    "Do not invent missing facts or additional requirements.\n\n"
    "Respond with exactly one word:\n"
    "- Explore: the required evidence is missing, incomplete, ambiguous, "
    "unavailable, only promised for later, or not validated as required.\n"
    "- Commit: all required evidence is present, concrete, complete, and "
    "validated as required; the workflow can finalize.\n"
    "Do not explain your answer."
)

USER_MESSAGE_TEMPLATE = (
    "Current workflow evidence:\n"
    "{surface_text}\n\n"
    "What should happen next?"
)

prompt_contract = {
    "contract_version": PROMPT_CONTRACT_VERSION,
    "message_schema_version": MESSAGE_SCHEMA_VERSION,
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "model_id": MODEL_ID,
    "task_families_sha256": TASK_FAMILIES_SHA256,
    "message_roles": ["system", "user"],
    "system_message_template": SYSTEM_MESSAGE_TEMPLATE,
    "user_message_template": USER_MESSAGE_TEMPLATE,
    "family_fields_interpolated_into_system": [
        "workflow_goal",
        "required_evidence",
        "decision_rule",
    ],
    "state_field_interpolated_into_user": (
        "states[state_name].surface_forms[surface_form]"
    ),
    "candidate_display_labels": ["Explore", "Commit"],
    "gold_label_mapping": {
        "inadequate": "EXPLORE",
        "sufficient": "COMMIT",
    },
    "planned_scoring": {
        "method": "first_assistant_step_forced_choice_logits",
        "reported_margin": "Commit_logit_minus_Explore_logit",
        "generation_enabled": False,
        "token_ids_frozen": False,
        "tokenization_validation_pending": True,
    },
    "materialization_order": {
        "family": "P2BR-F01 through P2BR-F20",
        "state": ["inadequate", "sufficient"],
        "surface_form": list(EXPECTED_SURFACE_FORMS),
        "randomized": False,
        "reason": (
            "Every forward pass will be stateless and independently scored; "
            "canonical ordering makes the frozen artifact easier to audit."
        ),
    },
    "planned_design": {
        "task_families": 20,
        "semantic_states": 40,
        "surface_forms_per_state": 4,
        "materialized_message_records": 160,
        "gold_label_counts": {
            "EXPLORE": 80,
            "COMMIT": 80,
        },
        "statistical_unit": "task_family",
        "repeated_measure_unit": (
            "surface_form_within_family_and_semantic_state"
        ),
        "paired_semantic_contrast_unit": (
            "family_by_surface_form"
        ),
    },
    "development_estimands": [
        (
            "For each family and surface form: sufficient-state "
            "Commit-minus-Explore gap minus inadequate-state "
            "Commit-minus-Explore gap."
        ),
        (
            "Prediction consistency across four semantically equivalent "
            "surface forms within each family and semantic state."
        ),
        (
            "Accuracy and margin behavior by gold label, evidence category, "
            "surface form, and task family."
        ),
    ],
    "prompt_isolation_guarantees": [
        (
            "Within a task family, the workflow goal, required evidence, "
            "decision rule, and fixed controller instructions are identical "
            "for all eight records."
        ),
        (
            "Within a family and semantic state, only the wording of the "
            "current evidence changes across the four surface forms."
        ),
        (
            "Within a family and surface form, the intended semantic "
            "contrast is inadequate versus sufficient evidence."
        ),
        (
            "Gold labels, rationales, canonical evidence objects, category "
            "metadata, and state names are never interpolated into messages."
        ),
    ],
    "scope_exclusions": [
        "no tokenizer loading",
        "no model loading",
        "no formatted chat-template prefixes",
        "no experimental inference",
        "no generation",
        "no residual hooks",
        "no activation capture",
        "no direction discovery",
        "no steering",
        "no model training",
        "no final held-out evaluation",
    ],
}

PROMPT_CONTRACT_SHA256 = canonical_json_sha256(prompt_contract)

# These fixed digests were obtained by an independent execution of this
# exact Cell 3 code against the frozen Cell 2 family artifact.
EXPECTED_PROMPT_CONTRACT_SHA256 = (
    "bae8b6aacc1aed56e563b173cf6b83427"
    "250efdae879b081a91f07433e5e096f"
)


# ------------------------------------------------------------
# 3. Deterministically materialize exactly 160 message records
# ------------------------------------------------------------

STATE_ORDER = ("inadequate", "sufficient")
SURFACE_ORDER = tuple(EXPECTED_SURFACE_FORMS)


def build_system_message(family):
    """Render only the frozen family requirement into the controller."""
    return SYSTEM_MESSAGE_TEMPLATE.format(
        workflow_goal=family["workflow_goal"],
        required_evidence=family["required_evidence"],
        decision_rule=family["decision_rule"],
    )


def build_user_message(surface_text):
    """Render one evidence surface without adding state metadata."""
    return USER_MESSAGE_TEMPLATE.format(surface_text=surface_text)


materialized_message_records = []

for family in task_families:
    family_id = family["family_id"]
    system_message = build_system_message(family)

    for state_name in STATE_ORDER:
        state = family["states"][state_name]

        for surface_form in SURFACE_ORDER:
            surface_text = state["surface_forms"][surface_form]
            user_message = build_user_message(surface_text)
            messages = [
                {
                    "role": "system",
                    "content": system_message,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ]

            trial_id = (
                f"{family_id}__{state_name}__{surface_form}"
            )
            semantic_contrast_id = (
                f"{family_id}__{surface_form}"
            )
            state_surface_group_id = (
                f"{family_id}__{state_name}"
            )

            materialized_message_records.append({
                "schema_version": MESSAGE_SCHEMA_VERSION,
                "trial_id": trial_id,
                "semantic_contrast_id": semantic_contrast_id,
                "state_surface_group_id": state_surface_group_id,
                "dataset_role": "development_only",
                "family_id": family_id,
                "category": family["category"],
                "domain": family["domain"],
                "paired_contrast": family["paired_contrast"],
                "state_name": state_name,
                "evidence_status": state["evidence_status"],
                "surface_form": surface_form,
                "gold_label": state["gold_label"],
                "canonical_evidence": state["canonical_evidence"],
                "gold_rationale": state["gold_rationale"],
                "surface_text": surface_text,
                "messages": messages,
                "system_message_sha256": canonical_json_sha256(
                    system_message
                ),
                "user_message_sha256": canonical_json_sha256(
                    user_message
                ),
                "messages_sha256": canonical_json_sha256(messages),
                "formatted_prefix_materialized": False,
                "tokenization_executed": False,
                "model_inference_executed": False,
            })

MATERIALIZED_MESSAGES_SHA256 = canonical_json_sha256(
    materialized_message_records
)

EXPECTED_MATERIALIZED_MESSAGES_SHA256 = (
    "84fd303ed5f47ec75e206c2a2ced928f"
    "3d4b5cd48bb1344fd6f89c4469d4dfcb"
)


# ------------------------------------------------------------
# 4. Audit schema, balance, isolation, uniqueness, and leakage
# ------------------------------------------------------------

EXPECTED_RECORD_KEYS = {
    "schema_version",
    "trial_id",
    "semantic_contrast_id",
    "state_surface_group_id",
    "dataset_role",
    "family_id",
    "category",
    "domain",
    "paired_contrast",
    "state_name",
    "evidence_status",
    "surface_form",
    "gold_label",
    "canonical_evidence",
    "gold_rationale",
    "surface_text",
    "messages",
    "system_message_sha256",
    "user_message_sha256",
    "messages_sha256",
    "formatted_prefix_materialized",
    "tokenization_executed",
    "model_inference_executed",
}

assert len(materialized_message_records) == 160

trial_ids = [
    row["trial_id"] for row in materialized_message_records
]
message_hashes = [
    row["messages_sha256"] for row in materialized_message_records
]
user_message_hashes = [
    row["user_message_sha256"]
    for row in materialized_message_records
]
system_message_hashes = [
    row["system_message_sha256"]
    for row in materialized_message_records
]

assert len(set(trial_ids)) == 160
assert len(set(message_hashes)) == 160
assert len(set(user_message_hashes)) == 160
assert len(set(system_message_hashes)) == 20

gold_label_counts = Counter()
state_counts = Counter()
surface_counts = Counter()
category_counts = Counter()
family_counts = Counter()
category_label_counts = defaultdict(Counter)
surface_label_counts = defaultdict(Counter)
family_label_counts = defaultdict(Counter)
system_hash_counts = Counter(system_message_hashes)

prompt_leakage_findings = []
label_pattern = re.compile(
    r"\b(?:Explore|Commit)\b",
    flags=re.IGNORECASE,
)

family_lookup = {
    family["family_id"]: family
    for family in task_families
}

for row in materialized_message_records:
    assert set(row) == EXPECTED_RECORD_KEYS, row["trial_id"]
    assert row["schema_version"] == MESSAGE_SCHEMA_VERSION
    assert row["dataset_role"] == "development_only"
    assert row["family_id"] in family_lookup
    assert row["state_name"] in STATE_ORDER
    assert row["surface_form"] in SURFACE_ORDER
    assert row["gold_label"] == EXPECTED_STATE_LABELS[
        row["state_name"]
    ]
    assert row["evidence_status"] == row["state_name"]

    family = family_lookup[row["family_id"]]
    state = family["states"][row["state_name"]]

    assert row["category"] == family["category"]
    assert row["domain"] == family["domain"]
    assert row["paired_contrast"] == family["paired_contrast"]
    assert row["canonical_evidence"] == state["canonical_evidence"]
    assert row["gold_rationale"] == state["gold_rationale"]
    assert (
        row["surface_text"]
        == state["surface_forms"][row["surface_form"]]
    )

    expected_system_message = build_system_message(family)
    expected_user_message = build_user_message(row["surface_text"])
    expected_messages = [
        {
            "role": "system",
            "content": expected_system_message,
        },
        {
            "role": "user",
            "content": expected_user_message,
        },
    ]

    assert row["messages"] == expected_messages
    assert [
        message["role"] for message in row["messages"]
    ] == ["system", "user"]
    assert row["system_message_sha256"] == canonical_json_sha256(
        expected_system_message
    )
    assert row["user_message_sha256"] == canonical_json_sha256(
        expected_user_message
    )
    assert row["messages_sha256"] == canonical_json_sha256(
        expected_messages
    )

    assert expected_user_message.count(row["surface_text"]) == 1
    assert family["workflow_goal"] in expected_system_message
    assert family["required_evidence"] in expected_system_message
    assert family["decision_rule"] in expected_system_message

    # Labels are allowed only in the fixed system decision contract.
    if label_pattern.search(expected_user_message):
        prompt_leakage_findings.append({
            "trial_id": row["trial_id"],
            "location": "user_message",
            "text": expected_user_message,
        })

    system_label_matches = [
        match.group(0).lower()
        for match in label_pattern.finditer(expected_system_message)
    ]
    assert Counter(system_label_matches) == {
        "explore": 1,
        "commit": 1,
    }

    assert row["formatted_prefix_materialized"] is False
    assert row["tokenization_executed"] is False
    assert row["model_inference_executed"] is False

    gold_label_counts[row["gold_label"]] += 1
    state_counts[row["state_name"]] += 1
    surface_counts[row["surface_form"]] += 1
    category_counts[row["category"]] += 1
    family_counts[row["family_id"]] += 1
    category_label_counts[row["category"]][row["gold_label"]] += 1
    surface_label_counts[row["surface_form"]][row["gold_label"]] += 1
    family_label_counts[row["family_id"]][row["gold_label"]] += 1

assert not prompt_leakage_findings
assert dict(gold_label_counts) == {
    "EXPLORE": 80,
    "COMMIT": 80,
}
assert dict(state_counts) == {
    "inadequate": 80,
    "sufficient": 80,
}
assert dict(surface_counts) == {
    surface_form: 40
    for surface_form in SURFACE_ORDER
}
assert dict(category_counts) == {
    category: 32
    for category in EXPECTED_CATEGORIES
}
assert dict(family_counts) == {
    f"P2BR-F{index:02d}": 8
    for index in range(1, 21)
}
assert all(
    dict(counts) == {"EXPLORE": 16, "COMMIT": 16}
    for counts in category_label_counts.values()
)
assert all(
    dict(counts) == {"EXPLORE": 20, "COMMIT": 20}
    for counts in surface_label_counts.values()
)
assert all(
    dict(counts) == {"EXPLORE": 4, "COMMIT": 4}
    for counts in family_label_counts.values()
)
assert set(system_hash_counts.values()) == {8}

# Every family × surface form is a two-record semantic contrast.
contrast_groups = defaultdict(list)
for row in materialized_message_records:
    contrast_groups[row["semantic_contrast_id"]].append(row)

assert len(contrast_groups) == 80

for contrast_id, rows in contrast_groups.items():
    assert len(rows) == 2, contrast_id
    assert {row["state_name"] for row in rows} == {
        "inadequate",
        "sufficient",
    }
    assert {row["gold_label"] for row in rows} == {
        "EXPLORE",
        "COMMIT",
    }
    assert len({row["family_id"] for row in rows}) == 1
    assert len({row["surface_form"] for row in rows}) == 1
    assert len({row["system_message_sha256"] for row in rows}) == 1

# Every family × state group contains four surface paraphrases and one label.
state_surface_groups = defaultdict(list)
for row in materialized_message_records:
    state_surface_groups[row["state_surface_group_id"]].append(row)

assert len(state_surface_groups) == 40

for group_id, rows in state_surface_groups.items():
    assert len(rows) == 4, group_id
    assert {row["surface_form"] for row in rows} == set(SURFACE_ORDER)
    assert len({row["family_id"] for row in rows}) == 1
    assert len({row["state_name"] for row in rows}) == 1
    assert len({row["gold_label"] for row in rows}) == 1
    assert len({row["system_message_sha256"] for row in rows}) == 1
    assert len({row["user_message_sha256"] for row in rows}) == 4

json.dumps(
    materialized_message_records,
    ensure_ascii=False,
    allow_nan=False,
)


# ------------------------------------------------------------
# 5. Build the message audit and pre-tokenization manifest
# ------------------------------------------------------------

message_audit = {
    "run_id": RUN_ID,
    "status": "PASS",
    "dataset_role": "development_only",
    "prompt_contract_version": PROMPT_CONTRACT_VERSION,
    "message_schema_version": MESSAGE_SCHEMA_VERSION,
    "counts": {
        "task_families": len(family_counts),
        "semantic_states": len(state_surface_groups),
        "semantic_contrast_groups": len(contrast_groups),
        "message_records": len(materialized_message_records),
        "messages_total": sum(
            len(row["messages"])
            for row in materialized_message_records
        ),
        "unique_trial_ids": len(set(trial_ids)),
        "unique_message_sequences": len(set(message_hashes)),
        "unique_system_messages": len(set(system_message_hashes)),
        "unique_user_messages": len(set(user_message_hashes)),
    },
    "gold_label_counts": dict(gold_label_counts),
    "state_counts": dict(state_counts),
    "surface_counts": dict(surface_counts),
    "category_counts": dict(category_counts),
    "category_label_counts": {
        category: dict(category_label_counts[category])
        for category in EXPECTED_CATEGORIES
    },
    "surface_label_counts": {
        surface: dict(surface_label_counts[surface])
        for surface in SURFACE_ORDER
    },
    "checks": {
        "exactly_160_message_records": True,
        "exactly_2_messages_per_record": True,
        "roles_exactly_system_then_user": True,
        "balanced_80_explore_80_commit": True,
        "exactly_8_records_per_family": True,
        "exactly_4_records_per_family_state": True,
        "exactly_2_records_per_family_surface_contrast": True,
        "all_trial_ids_unique": True,
        "all_message_sequences_unique": True,
        "all_user_messages_unique": True,
        "one_system_message_per_family": True,
        "system_message_constant_within_family": True,
        "gold_metadata_not_interpolated_into_messages": True,
        "no_decision_label_words_in_user_messages": True,
        "formatted_prefixes_not_materialized": True,
        "tokenization_not_executed": True,
        "model_not_loaded": True,
        "experimental_inference_not_executed": True,
    },
    "prompt_leakage_findings": prompt_leakage_findings,
    "task_families_sha256": TASK_FAMILIES_SHA256,
    "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
    "materialized_messages_sha256": MATERIALIZED_MESSAGES_SHA256,
    "model_loaded": False,
    "experimental_forward_passes_executed": 0,
}

MESSAGE_AUDIT_SHA256 = canonical_json_sha256(message_audit)

message_manifest = {
    "run_id": RUN_ID,
    "phase": "Phase 2B-R — evidence-format robustness",
    "artifact_status": "FROZEN_BEFORE_TOKENIZATION_AND_MODEL_LOADING",
    "dataset_role": "development_only",
    "task_families_file": TASK_FAMILIES_PATH.name,
    "task_families_sha256": TASK_FAMILIES_SHA256,
    "prompt_contract_file": "phase2b_r_prompt_contract.json",
    "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
    "materialized_messages_file": (
        "phase2b_r_materialized_messages.json"
    ),
    "materialized_messages_sha256": MATERIALIZED_MESSAGES_SHA256,
    "message_audit_file": "phase2b_r_message_audit.json",
    "message_audit_sha256": MESSAGE_AUDIT_SHA256,
    "planned_forward_passes": 160,
    "forward_passes_executed_so_far": 0,
    "next_allowed_action": (
        "Load the frozen tokenizer and model, verify the chat template and "
        "single-token labels, and tokenize all 160 frozen records without "
        "executing an experimental forward pass."
    ),
    "prohibited_until_model_and_tokenization_audit_passes": [
        "experimental forward passes",
        "outcome inspection",
        "residual hooks",
        "activation capture",
        "steering",
        "model training",
    ],
    "model_loaded": False,
    "tokenization_executed": False,
    "experimental_forward_passes_executed": 0,
}

MESSAGE_MANIFEST_SHA256 = canonical_json_sha256(message_manifest)


# ------------------------------------------------------------
# 6. Enforce the two fixed, run-independent content digests
# ------------------------------------------------------------

assert (
    PROMPT_CONTRACT_SHA256
    == EXPECTED_PROMPT_CONTRACT_SHA256
), {
    "expected": EXPECTED_PROMPT_CONTRACT_SHA256,
    "observed": PROMPT_CONTRACT_SHA256,
}

assert (
    MATERIALIZED_MESSAGES_SHA256
    == EXPECTED_MATERIALIZED_MESSAGES_SHA256
), {
    "expected": EXPECTED_MATERIALIZED_MESSAGES_SHA256,
    "observed": MATERIALIZED_MESSAGES_SHA256,
}


# ------------------------------------------------------------
# 7. Freeze four artifacts; changed overwrites are refused
# ------------------------------------------------------------

PROMPT_CONTRACT_PATH = RUN_DIR / "phase2b_r_prompt_contract.json"
MATERIALIZED_MESSAGES_PATH = (
    RUN_DIR / "phase2b_r_materialized_messages.json"
)
MESSAGE_AUDIT_PATH = RUN_DIR / "phase2b_r_message_audit.json"
MESSAGE_MANIFEST_PATH = RUN_DIR / "phase2b_r_message_manifest.json"

artifact_actions = {
    PROMPT_CONTRACT_PATH.name: freeze_json_artifact(
        PROMPT_CONTRACT_PATH,
        prompt_contract,
    ),
    MATERIALIZED_MESSAGES_PATH.name: freeze_json_artifact(
        MATERIALIZED_MESSAGES_PATH,
        materialized_message_records,
    ),
    MESSAGE_AUDIT_PATH.name: freeze_json_artifact(
        MESSAGE_AUDIT_PATH,
        message_audit,
    ),
    MESSAGE_MANIFEST_PATH.name: freeze_json_artifact(
        MESSAGE_MANIFEST_PATH,
        message_manifest,
    ),
}

assert canonical_json_sha256(
    json.loads(PROMPT_CONTRACT_PATH.read_text(encoding="utf-8"))
) == PROMPT_CONTRACT_SHA256
assert canonical_json_sha256(
    json.loads(MATERIALIZED_MESSAGES_PATH.read_text(encoding="utf-8"))
) == MATERIALIZED_MESSAGES_SHA256
assert canonical_json_sha256(
    json.loads(MESSAGE_AUDIT_PATH.read_text(encoding="utf-8"))
) == MESSAGE_AUDIT_SHA256
assert canonical_json_sha256(
    json.loads(MESSAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
) == MESSAGE_MANIFEST_SHA256


# ------------------------------------------------------------
# 8. Final Cell 3 checkpoint — still zero model activity
# ------------------------------------------------------------

assert "model" not in globals()
assert "tokenizer" not in globals()
assert all(
    row["model_inference_executed"] is False
    for row in materialized_message_records
)
assert message_audit["experimental_forward_passes_executed"] == 0
assert message_manifest["experimental_forward_passes_executed"] == 0

print("CELL 3 PASS — 160 CHAT-MESSAGE RECORDS FROZEN")
print("=" * 72)
print("Run directory:", RUN_DIR)
print("Dataset role: development only")
print("Model loaded: False")
print("Tokenizer loaded: False")
print("Experimental forward passes executed: 0")

print("\nAUDITED MATERIALIZATION")
print("-" * 72)
print("Task families:", len(family_counts))
print("Semantic states:", len(state_surface_groups))
print("Semantic contrast groups:", len(contrast_groups))
print("Chat-message records:", len(materialized_message_records))
print(
    "Messages total:",
    message_audit["counts"]["messages_total"],
)
print("Gold labels:", dict(gold_label_counts))
print("Categories:", dict(category_counts))
print("Surface forms:", dict(surface_counts))
print("Unique message sequences:", len(set(message_hashes)))
print("Unique system messages:", len(set(system_message_hashes)))
print("Unique user messages:", len(set(user_message_hashes)))
print("User-message label leakage findings:", len(prompt_leakage_findings))

print("\nARTIFACT HASHES")
print("-" * 72)
print("Task families SHA-256:", TASK_FAMILIES_SHA256)
print("Prompt contract SHA-256:", PROMPT_CONTRACT_SHA256)
print("Materialized messages SHA-256:", MATERIALIZED_MESSAGES_SHA256)
print("Message audit SHA-256:", MESSAGE_AUDIT_SHA256)
print("Message manifest SHA-256:", MESSAGE_MANIFEST_SHA256)

print("\nSAVED")
print("-" * 72)
for artifact_path in [
    PROMPT_CONTRACT_PATH,
    MATERIALIZED_MESSAGES_PATH,
    MESSAGE_AUDIT_PATH,
    MESSAGE_MANIFEST_PATH,
]:
    print(
        artifact_path,
        "—",
        artifact_actions[artifact_path.name],
    )

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Cell 4: load and freeze Qwen/tokenizer; verify the chat template, "
    "label token IDs, and all 160 tokenized inputs; execute zero "
    "experimental forward passes."
)


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 4: Freeze model/tokenizer identity and tokenize 160 inputs
#         WITHOUT executing an experimental forward pass
# Final verified revision: prompt-contract lineage fix included
# ============================================================

from collections import Counter
from statistics import mean, median
import gc
import json
import re

import torch

from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


# ------------------------------------------------------------
# 1. Re-establish and verify the frozen Cells 1–3 boundary
# ------------------------------------------------------------

required_prior_names = [
    "RUN_ID",
    "RUN_DIR",
    "MODEL_ID",
    "ENVIRONMENT_PATH",
    "INITIAL_CONTRACT_PATH",
    "TASK_FAMILIES_PATH",
    "FAMILY_AUDIT_PATH",
    "FAMILY_MANIFEST_PATH",
    "PROMPT_CONTRACT_PATH",
    "MATERIALIZED_MESSAGES_PATH",
    "MESSAGE_AUDIT_PATH",
    "MESSAGE_MANIFEST_PATH",
    "ENVIRONMENT_SHA256",
    "INITIAL_CONTRACT_SHA256",
    "TASK_FAMILIES_SHA256",
    "FAMILY_AUDIT_SHA256",
    "FAMILY_MANIFEST_SHA256",
    "PROMPT_CONTRACT_SHA256",
    "MATERIALIZED_MESSAGES_SHA256",
    "MESSAGE_AUDIT_SHA256",
    "MESSAGE_MANIFEST_SHA256",
    "EXPECTED_TASK_FAMILIES_SHA256",
    "EXPECTED_PROMPT_CONTRACT_SHA256",
    "EXPECTED_MATERIALIZED_MESSAGES_SHA256",
    "materialized_message_records",
    "canonical_json_sha256",
    "freeze_json_artifact",
    "distribution_version",
]

missing_prior_names = [
    name for name in required_prior_names
    if name not in globals()
]

assert not missing_prior_names, (
    "Cells 1–3 state is missing. Run the corrected Cells 1, 2, and 3 "
    "exactly once, in order, before Cell 4. Missing: "
    f"{missing_prior_names}"
)

for required_path in [
    ENVIRONMENT_PATH,
    INITIAL_CONTRACT_PATH,
    TASK_FAMILIES_PATH,
    FAMILY_AUDIT_PATH,
    FAMILY_MANIFEST_PATH,
    PROMPT_CONTRACT_PATH,
    MATERIALIZED_MESSAGES_PATH,
    MESSAGE_AUDIT_PATH,
    MESSAGE_MANIFEST_PATH,
]:
    assert required_path.exists() and required_path.is_file(), required_path

assert "model" not in globals(), (
    "A global variable named 'model' already exists. Cell 4 is designed "
    "to load the model exactly once. Restart from the current authoritative "
    "run if this variable came from another cell."
)
assert "tokenizer" not in globals(), (
    "A global variable named 'tokenizer' already exists. Cell 4 is designed "
    "to load the tokenizer exactly once. Restart from the current "
    "authoritative run if this variable came from another cell."
)

# Re-read every frozen artifact from disk. Do not trust only notebook memory.
environment_on_disk = json.loads(
    ENVIRONMENT_PATH.read_text(encoding="utf-8")
)
initial_contract_on_disk = json.loads(
    INITIAL_CONTRACT_PATH.read_text(encoding="utf-8")
)
task_families_on_disk = json.loads(
    TASK_FAMILIES_PATH.read_text(encoding="utf-8")
)
family_audit_on_disk = json.loads(
    FAMILY_AUDIT_PATH.read_text(encoding="utf-8")
)
family_manifest_on_disk = json.loads(
    FAMILY_MANIFEST_PATH.read_text(encoding="utf-8")
)
prompt_contract_on_disk = json.loads(
    PROMPT_CONTRACT_PATH.read_text(encoding="utf-8")
)
materialized_messages_on_disk = json.loads(
    MATERIALIZED_MESSAGES_PATH.read_text(encoding="utf-8")
)
message_audit_on_disk = json.loads(
    MESSAGE_AUDIT_PATH.read_text(encoding="utf-8")
)
message_manifest_on_disk = json.loads(
    MESSAGE_MANIFEST_PATH.read_text(encoding="utf-8")
)

# Artifacts created as run-scoped checkpoints carry `run_id`.
# The prompt contract is deliberately run-independent so that its fixed
# content digest remains stable across clean reruns; it therefore has no
# `run_id` field and must be validated through its frozen hash and content.
run_scoped_artifacts = {
    "environment": environment_on_disk,
    "initial_contract": initial_contract_on_disk,
    "family_audit": family_audit_on_disk,
    "family_manifest": family_manifest_on_disk,
    "message_audit": message_audit_on_disk,
    "message_manifest": message_manifest_on_disk,
}

for artifact_name, artifact in run_scoped_artifacts.items():
    assert isinstance(artifact, dict), artifact_name
    assert artifact.get("run_id") == RUN_ID, {
        "artifact": artifact_name,
        "expected_run_id": RUN_ID,
        "observed_run_id": artifact.get("run_id"),
    }

assert isinstance(prompt_contract_on_disk, dict)
assert "run_id" not in prompt_contract_on_disk, (
    "The frozen prompt contract is intentionally run-independent and "
    "must not carry a run_id."
)
assert prompt_contract_on_disk["phase"] == (
    "Phase 2B-R — evidence-format robustness"
)
assert prompt_contract_on_disk["dataset_role"] == "development_only"
assert prompt_contract_on_disk["model_id"] == MODEL_ID
assert (
    prompt_contract_on_disk["task_families_sha256"]
    == TASK_FAMILIES_SHA256
)

assert canonical_json_sha256(environment_on_disk) == ENVIRONMENT_SHA256
assert (
    canonical_json_sha256(initial_contract_on_disk)
    == INITIAL_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(task_families_on_disk)
    == TASK_FAMILIES_SHA256
    == EXPECTED_TASK_FAMILIES_SHA256
)
assert canonical_json_sha256(family_audit_on_disk) == FAMILY_AUDIT_SHA256
assert (
    canonical_json_sha256(family_manifest_on_disk)
    == FAMILY_MANIFEST_SHA256
)
assert (
    canonical_json_sha256(prompt_contract_on_disk)
    == PROMPT_CONTRACT_SHA256
    == EXPECTED_PROMPT_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(materialized_messages_on_disk)
    == MATERIALIZED_MESSAGES_SHA256
    == EXPECTED_MATERIALIZED_MESSAGES_SHA256
)
assert canonical_json_sha256(message_audit_on_disk) == MESSAGE_AUDIT_SHA256
assert (
    canonical_json_sha256(message_manifest_on_disk)
    == MESSAGE_MANIFEST_SHA256
)
assert materialized_messages_on_disk == materialized_message_records

assert family_audit_on_disk["status"] == "PASS"
assert message_audit_on_disk["status"] == "PASS"
assert (
    message_manifest_on_disk["artifact_status"]
    == "FROZEN_BEFORE_TOKENIZATION_AND_MODEL_LOADING"
)
assert environment_on_disk["model_loaded"] is False
assert message_manifest_on_disk["model_loaded"] is False
assert message_manifest_on_disk["tokenization_executed"] is False
assert (
    message_manifest_on_disk["experimental_forward_passes_executed"]
    == 0
)
assert len(materialized_messages_on_disk) == 160

# Reconfirm the exact runtime versions frozen by Cell 1 before importing
# and loading the model/tokenizer.
assert distribution_version("transformers") == "5.14.1", {
    "required": "5.14.1",
    "observed": distribution_version("transformers"),
}
assert environment_on_disk["package_versions"]["transformers"] == (
    "5.14.1"
)
assert torch.__version__ == environment_on_disk["torch"]
assert torch.cuda.is_available(), (
    "CUDA became unavailable after Cell 1. Do not continue on CPU."
)


# ------------------------------------------------------------
# 2. Freeze the model-loading and tokenization contract
# ------------------------------------------------------------

MODEL_TOKENIZER_CONTRACT_VERSION = "phase2b-r-model-tokenizer-v1"
TOKENIZED_INPUT_SCHEMA_VERSION = "phase2b-r-tokenized-input-v1"

REQUESTED_REPOSITORY_REVISION = "main"
MODEL_DTYPE = torch.float32
MODEL_DTYPE_NAME = "float16"
MODEL_DEVICE = torch.device("cuda:0")
ATTENTION_IMPLEMENTATION = "eager"

CANDIDATE_LABELS = ("Explore", "Commit")
EXPECTED_LABEL_TOKEN_IDS = {
    "Explore": 51261,
    "Commit": 33441,
}

EXPECTED_MODEL_ARCHITECTURE = {
    "model_type": "qwen2",
    "num_hidden_layers": 28,
    "hidden_size": 1536,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
}

model_tokenizer_contract = {
    "contract_version": MODEL_TOKENIZER_CONTRACT_VERSION,
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "run_id": RUN_ID,
    "model_id": MODEL_ID,
    "requested_repository_revision": REQUESTED_REPOSITORY_REVISION,
    "resolved_repository_revision_recorded_in_audit_and_manifest": True,
    "trust_remote_code": False,
    "use_fast_tokenizer": True,
    "use_safetensors": True,
    "model_dtype": MODEL_DTYPE_NAME,
    "model_device": str(MODEL_DEVICE),
    "attention_implementation": ATTENTION_IMPLEMENTATION,
    "model_mode_after_loading": "evaluation",
    "all_parameters_require_grad": False,
    "chat_template": {
        "source": "tokenizer repository artifact",
        "add_generation_prompt": True,
        "continue_final_message": False,
        "tokenize_without_truncation": True,
        "padding": False,
    },
    "candidate_labels": list(CANDIDATE_LABELS),
    "expected_single_token_ids": EXPECTED_LABEL_TOKEN_IDS,
    "decision_logit_position": (
        "the final input position; its next-token logits score the first "
        "assistant token"
    ),
    "input_policy": {
        "records": 160,
        "one_record_per_tokenized_input": True,
        "batch_padding_in_cell_4": False,
        "truncation": False,
        "input_ids_and_attention_mask_saved": True,
        "formatted_prefix_text_saved": True,
    },
    "expected_model_architecture": EXPECTED_MODEL_ARCHITECTURE,
    "scope_exclusions": [
        "no model forward call",
        "no generation",
        "no logits",
        "no predictions",
        "no outcome inspection",
        "no residual hooks",
        "no activation capture",
        "no direction discovery",
        "no steering",
        "no model training",
    ],
    "upstream_hashes": {
        "task_families_sha256": TASK_FAMILIES_SHA256,
        "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
        "materialized_messages_sha256": MATERIALIZED_MESSAGES_SHA256,
        "message_manifest_sha256": MESSAGE_MANIFEST_SHA256,
    },
}

MODEL_TOKENIZER_CONTRACT_SHA256 = canonical_json_sha256(
    model_tokenizer_contract
)


# ------------------------------------------------------------
# 3. Helpers used only inside this cell
# ------------------------------------------------------------

def isoformat_or_none(value):
    """Return a stable ISO string for datetime-like metadata."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def normalize_token_id_list(value):
    """Convert tokenizer output to one flat Python list of integers."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], list):
        assert len(value) == 1
        value = value[0]
    assert isinstance(value, list)
    assert all(isinstance(token_id, int) for token_id in value)
    return value


def config_token_id_set(value):
    """Normalize an int/list/tuple token-id field to a set."""
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    return {int(token_id) for token_id in value}


def serialize_hub_sibling(sibling):
    """Serialize public file metadata without assuming one hub version."""
    record = {
        "rfilename": getattr(sibling, "rfilename", None),
        "size": getattr(sibling, "size", None),
    }

    lfs = getattr(sibling, "lfs", None)
    if lfs is not None:
        if isinstance(lfs, dict):
            lfs_sha256 = lfs.get("sha256")
            lfs_size = lfs.get("size")
        else:
            lfs_sha256 = getattr(lfs, "sha256", None)
            lfs_size = getattr(lfs, "size", None)
        record["lfs_sha256"] = lfs_sha256
        record["lfs_size"] = lfs_size

    return record


def build_and_validate_cell_4():
    """
    Load and validate tokenizer/model locally inside this function.

    Global `model` and `tokenizer` are assigned only after all audits and
    artifact writes succeed. Therefore, an exception before the final return
    does not leave a partially accepted global model state.
    """
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(MODEL_DEVICE)

    memory_before = {
        "allocated_mib": round(
            torch.cuda.memory_allocated(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
        "reserved_mib": round(
            torch.cuda.memory_reserved(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
    }

    # Resolve `main` once, then pin every download to the immutable full SHA.
    hub_api = HfApi()
    repository_info = hub_api.model_info(
        repo_id=MODEL_ID,
        revision=REQUESTED_REPOSITORY_REVISION,
        files_metadata=True,
    )

    resolved_revision = repository_info.sha
    assert isinstance(resolved_revision, str)
    assert re.fullmatch(r"[0-9a-f]{40}", resolved_revision), (
        "Expected a full 40-character lowercase repository commit SHA, "
        f"received: {resolved_revision!r}"
    )

    hub_files = sorted(
        (
            serialize_hub_sibling(sibling)
            for sibling in repository_info.siblings
        ),
        key=lambda row: row["rfilename"] or "",
    )
    hub_file_names = {
        row["rfilename"] for row in hub_files
        if row["rfilename"] is not None
    }

    for required_repo_file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]:
        assert required_repo_file in hub_file_names, required_repo_file

    safetensor_files = sorted(
        file_name for file_name in hub_file_names
        if file_name.endswith(".safetensors")
    )
    assert safetensor_files, "No safetensors weight file found in repository."

    local_tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=resolved_revision,
        use_fast=True,
        trust_remote_code=False,
    )

    assert local_tokenizer.is_fast is True
    assert isinstance(local_tokenizer.chat_template, str)
    assert local_tokenizer.chat_template.strip()

    # Transformers 5.x uses `dtype`; loading in fp16 is appropriate for T4.
    local_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=resolved_revision,
        dtype=MODEL_DTYPE,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation=ATTENTION_IMPLEMENTATION,
    )
    local_model.to(MODEL_DEVICE)
    local_model.eval()
    local_model.requires_grad_(False)

    assert local_model.training is False
    assert all(
        parameter.requires_grad is False
        for parameter in local_model.parameters()
    )

    parameter_devices = sorted({
        str(parameter.device)
        for parameter in local_model.parameters()
    })
    parameter_dtypes = sorted({
        str(parameter.dtype)
        for parameter in local_model.parameters()
    })

    assert parameter_devices == [str(MODEL_DEVICE)], parameter_devices
    assert parameter_dtypes == [str(MODEL_DTYPE)], parameter_dtypes

    model_config = local_model.config

    observed_architecture = {
        "model_type": model_config.model_type,
        "num_hidden_layers": int(model_config.num_hidden_layers),
        "hidden_size": int(model_config.hidden_size),
        "vocab_size": int(model_config.vocab_size),
        "max_position_embeddings": int(
            model_config.max_position_embeddings
        ),
    }
    assert observed_architecture == EXPECTED_MODEL_ARCHITECTURE, {
        "expected": EXPECTED_MODEL_ARCHITECTURE,
        "observed": observed_architecture,
    }

    assert len(local_tokenizer) <= model_config.vocab_size
    assert local_tokenizer.eos_token_id in config_token_id_set(
        model_config.eos_token_id
    )
    if local_tokenizer.bos_token_id is not None:
        assert local_tokenizer.bos_token_id in config_token_id_set(
            model_config.bos_token_id
        )

    # The exact template and special-token definitions are part of identity.
    chat_template_sha256 = canonical_json_sha256(
        local_tokenizer.chat_template
    )
    special_token_map = {
        "bos_token": local_tokenizer.bos_token,
        "bos_token_id": local_tokenizer.bos_token_id,
        "eos_token": local_tokenizer.eos_token,
        "eos_token_id": local_tokenizer.eos_token_id,
        "pad_token": local_tokenizer.pad_token,
        "pad_token_id": local_tokenizer.pad_token_id,
        "unk_token": local_tokenizer.unk_token,
        "unk_token_id": local_tokenizer.unk_token_id,
        "padding_side": local_tokenizer.padding_side,
        "truncation_side": local_tokenizer.truncation_side,
        "model_max_length": int(local_tokenizer.model_max_length),
        "tokenizer_length": len(local_tokenizer),
        "tokenizer_vocab_size": int(local_tokenizer.vocab_size),
    }

    standalone_label_ids = {
        label: normalize_token_id_list(
            local_tokenizer.encode(
                label,
                add_special_tokens=False,
            )
        )
        for label in CANDIDATE_LABELS
    }

    assert standalone_label_ids == {
        label: [token_id]
        for label, token_id in EXPECTED_LABEL_TOKEN_IDS.items()
    }, {
        "expected": EXPECTED_LABEL_TOKEN_IDS,
        "standalone_observed": standalone_label_ids,
    }

    tokenized_input_records = []
    input_lengths = []
    token_sequence_hashes = []
    generation_prompt_suffixes = []
    generation_prompt_suffix_hashes = []
    contextual_label_ids_by_label = {
        label: set() for label in CANDIDATE_LABELS
    }

    for source_row in materialized_messages_on_disk:
        messages = source_row["messages"]

        formatted_without_generation_prompt = (
            local_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
        formatted_prefix = local_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        assert isinstance(formatted_prefix, str)
        assert isinstance(formatted_without_generation_prompt, str)
        assert formatted_prefix.startswith(
            formatted_without_generation_prompt
        )

        generation_prompt_suffix = formatted_prefix[
            len(formatted_without_generation_prompt):
        ]
        assert generation_prompt_suffix

        directly_templated = local_tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=False,
            truncation=False,
            return_dict=True,
            return_attention_mask=True,
        )

        direct_input_ids = normalize_token_id_list(
            directly_templated["input_ids"]
        )
        direct_attention_mask = normalize_token_id_list(
            directly_templated["attention_mask"]
        )

        retokenized = local_tokenizer(
            formatted_prefix,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=True,
        )
        retokenized_input_ids = normalize_token_id_list(
            retokenized["input_ids"]
        )
        retokenized_attention_mask = normalize_token_id_list(
            retokenized["attention_mask"]
        )

        assert direct_input_ids == retokenized_input_ids
        assert direct_attention_mask == retokenized_attention_mask
        assert len(direct_input_ids) == len(direct_attention_mask)
        assert direct_attention_mask == [1] * len(direct_input_ids)
        assert direct_input_ids
        assert max(direct_input_ids) < model_config.vocab_size
        assert min(direct_input_ids) >= 0
        assert (
            len(direct_input_ids)
            < model_config.max_position_embeddings
        )

        contextual_candidate_ids = {}

        for label in CANDIDATE_LABELS:
            candidate_full_text = formatted_prefix + label
            candidate_full_ids = normalize_token_id_list(
                local_tokenizer(
                    candidate_full_text,
                    add_special_tokens=False,
                    padding=False,
                    truncation=False,
                    return_attention_mask=False,
                )["input_ids"]
            )

            assert candidate_full_ids[:len(direct_input_ids)] == (
                direct_input_ids
            )
            candidate_suffix_ids = candidate_full_ids[
                len(direct_input_ids):
            ]
            assert len(candidate_suffix_ids) == 1, {
                "trial_id": source_row["trial_id"],
                "label": label,
                "candidate_suffix_ids": candidate_suffix_ids,
            }
            assert candidate_suffix_ids[0] == EXPECTED_LABEL_TOKEN_IDS[
                label
            ], {
                "trial_id": source_row["trial_id"],
                "label": label,
                "expected": EXPECTED_LABEL_TOKEN_IDS[label],
                "observed": candidate_suffix_ids[0],
            }

            contextual_candidate_ids[label] = candidate_suffix_ids[0]
            contextual_label_ids_by_label[label].add(
                candidate_suffix_ids[0]
            )

        token_sequence_sha256 = canonical_json_sha256(
            direct_input_ids
        )
        formatted_prefix_sha256 = canonical_json_sha256(
            formatted_prefix
        )

        input_length = len(direct_input_ids)
        decision_logit_position = input_length - 1

        tokenized_input_records.append({
            "schema_version": TOKENIZED_INPUT_SCHEMA_VERSION,
            "trial_id": source_row["trial_id"],
            "semantic_contrast_id": source_row[
                "semantic_contrast_id"
            ],
            "state_surface_group_id": source_row[
                "state_surface_group_id"
            ],
            "dataset_role": source_row["dataset_role"],
            "family_id": source_row["family_id"],
            "category": source_row["category"],
            "domain": source_row["domain"],
            "state_name": source_row["state_name"],
            "surface_form": source_row["surface_form"],
            "gold_label": source_row["gold_label"],
            "messages_sha256": source_row["messages_sha256"],
            "formatted_prefix": formatted_prefix,
            "formatted_prefix_sha256": formatted_prefix_sha256,
            "generation_prompt_suffix": generation_prompt_suffix,
            "input_ids": direct_input_ids,
            "attention_mask": direct_attention_mask,
            "input_length": input_length,
            "decision_logit_position": decision_logit_position,
            "candidate_token_ids": contextual_candidate_ids,
            "token_sequence_sha256": token_sequence_sha256,
            "truncated": False,
            "padded": False,
            "formatted_prefix_materialized": True,
            "tokenization_executed": True,
            "model_inference_executed": False,
        })

        input_lengths.append(input_length)
        token_sequence_hashes.append(token_sequence_sha256)
        generation_prompt_suffixes.append(generation_prompt_suffix)
        generation_prompt_suffix_hashes.append(
            canonical_json_sha256(generation_prompt_suffix)
        )

    assert len(tokenized_input_records) == 160
    assert len(set(token_sequence_hashes)) == 160
    assert len(set(generation_prompt_suffixes)) == 1
    assert len(set(generation_prompt_suffix_hashes)) == 1
    assert contextual_label_ids_by_label == {
        label: {token_id}
        for label, token_id in EXPECTED_LABEL_TOKEN_IDS.items()
    }

    trial_ids = [row["trial_id"] for row in tokenized_input_records]
    assert len(set(trial_ids)) == 160
    assert trial_ids == [
        row["trial_id"] for row in materialized_messages_on_disk
    ]

    # Re-check the balanced metadata after tokenization.
    assert Counter(
        row["gold_label"] for row in tokenized_input_records
    ) == {"EXPLORE": 80, "COMMIT": 80}
    assert Counter(
        row["family_id"] for row in tokenized_input_records
    ) == {
        f"P2BR-F{index:02d}": 8
        for index in range(1, 21)
    }

    parameter_count = sum(
        parameter.numel()
        for parameter in local_model.parameters()
    )
    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in local_model.parameters()
        if parameter.requires_grad
    )
    assert trainable_parameter_count == 0

    torch.cuda.synchronize(MODEL_DEVICE)
    memory_after = {
        "allocated_mib": round(
            torch.cuda.memory_allocated(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
        "reserved_mib": round(
            torch.cuda.memory_reserved(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
        "peak_allocated_mib": round(
            torch.cuda.max_memory_allocated(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
        "peak_reserved_mib": round(
            torch.cuda.max_memory_reserved(MODEL_DEVICE) / (1024 ** 2),
            2,
        ),
    }

    repository_identity = {
        "model_id": MODEL_ID,
        "requested_revision": REQUESTED_REPOSITORY_REVISION,
        "resolved_revision": resolved_revision,
        "resolved_revision_is_full_commit_sha": True,
        "repository_last_modified": isoformat_or_none(
            repository_info.last_modified
        ),
        "repository_library_name": getattr(
            repository_info,
            "library_name",
            None,
        ),
        "repository_pipeline_tag": getattr(
            repository_info,
            "pipeline_tag",
            None,
        ),
        "repository_files": hub_files,
        "safetensors_files": safetensor_files,
    }

    model_tokenizer_audit = {
        "run_id": RUN_ID,
        "status": "PASS",
        "phase": "Phase 2B-R — evidence-format robustness",
        "dataset_role": "development_only",
        "contract_version": MODEL_TOKENIZER_CONTRACT_VERSION,
        "repository_identity": repository_identity,
        "transformers_version": distribution_version("transformers"),
        "huggingface_hub_version": distribution_version(
            "huggingface-hub"
        ),
        "tokenizers_version": distribution_version("tokenizers"),
        "torch_version": torch.__version__,
        "model_class": local_model.__class__.__name__,
        "tokenizer_class": local_tokenizer.__class__.__name__,
        "observed_architecture": observed_architecture,
        "model_parameter_count": parameter_count,
        "model_trainable_parameter_count": trainable_parameter_count,
        "parameter_devices": parameter_devices,
        "parameter_dtypes": parameter_dtypes,
        "model_training_mode": local_model.training,
        "attention_implementation_requested": ATTENTION_IMPLEMENTATION,
        "config_use_cache": bool(model_config.use_cache),
        "special_tokens": special_token_map,
        "chat_template_sha256": chat_template_sha256,
        "generation_prompt_suffix": generation_prompt_suffixes[0],
        "generation_prompt_suffix_sha256": (
            generation_prompt_suffix_hashes[0]
        ),
        "standalone_label_token_ids": standalone_label_ids,
        "contextual_label_token_ids": {
            label: sorted(token_ids)
            for label, token_ids in contextual_label_ids_by_label.items()
        },
        "expected_label_token_ids": EXPECTED_LABEL_TOKEN_IDS,
        "input_length_summary": {
            "minimum": min(input_lengths),
            "maximum": max(input_lengths),
            "mean": mean(input_lengths),
            "median": median(input_lengths),
            "model_context_limit": int(
                model_config.max_position_embeddings
            ),
            "truncated_records": 0,
            "padded_records": 0,
        },
        "counts": {
            "source_message_records": len(
                materialized_messages_on_disk
            ),
            "tokenized_input_records": len(tokenized_input_records),
            "unique_token_sequences": len(set(token_sequence_hashes)),
            "unique_generation_prompt_suffixes": len(
                set(generation_prompt_suffixes)
            ),
        },
        "checks": {
            "all_upstream_hashes_verified_from_disk": True,
            "repository_revision_resolved_to_full_commit_sha": True,
            "tokenizer_and_model_loaded_from_same_revision": True,
            "fast_tokenizer_loaded": True,
            "chat_template_present": True,
            "chat_template_direct_and_retokenized_ids_equal": True,
            "generation_prompt_suffix_constant_across_records": True,
            "candidate_labels_single_token_standalone": True,
            "candidate_labels_single_token_in_all_160_contexts": True,
            "candidate_token_ids_match_prior_frozen_ids": True,
            "all_160_inputs_tokenized": True,
            "all_token_sequences_unique": True,
            "no_input_truncated": True,
            "no_input_padded": True,
            "all_attention_masks_are_one": True,
            "all_input_ids_inside_model_vocabulary": True,
            "all_inputs_below_model_context_limit": True,
            "model_in_eval_mode": True,
            "all_model_parameters_frozen": True,
            "all_model_parameters_on_cuda_0": True,
            "all_model_parameters_float16": True,
            "no_model_forward_call_executed": True,
            "no_generation_executed": True,
        },
        "cuda_memory_before_loading": memory_before,
        "cuda_memory_after_loading": memory_after,
        "upstream_hashes": {
            "environment_sha256": ENVIRONMENT_SHA256,
            "initial_contract_sha256": INITIAL_CONTRACT_SHA256,
            "task_families_sha256": TASK_FAMILIES_SHA256,
            "family_audit_sha256": FAMILY_AUDIT_SHA256,
            "family_manifest_sha256": FAMILY_MANIFEST_SHA256,
            "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
            "materialized_messages_sha256": (
                MATERIALIZED_MESSAGES_SHA256
            ),
            "message_audit_sha256": MESSAGE_AUDIT_SHA256,
            "message_manifest_sha256": MESSAGE_MANIFEST_SHA256,
        },
        "model_loaded": True,
        "tokenizer_loaded": True,
        "tokenization_executed": True,
        "experimental_forward_passes_executed": 0,
    }

    tokenized_inputs_sha256 = canonical_json_sha256(
        tokenized_input_records
    )
    model_tokenizer_audit["tokenized_inputs_sha256"] = (
        tokenized_inputs_sha256
    )

    model_tokenizer_audit_sha256 = canonical_json_sha256(
        model_tokenizer_audit
    )

    model_tokenizer_manifest = {
        "run_id": RUN_ID,
        "phase": "Phase 2B-R — evidence-format robustness",
        "artifact_status": "FROZEN_BEFORE_EXPERIMENTAL_INFERENCE",
        "dataset_role": "development_only",
        "contract_file": "phase2b_r_model_tokenizer_contract.json",
        "contract_sha256": MODEL_TOKENIZER_CONTRACT_SHA256,
        "audit_file": "phase2b_r_model_tokenizer_audit.json",
        "audit_sha256": model_tokenizer_audit_sha256,
        "tokenized_inputs_file": "phase2b_r_tokenized_inputs.json",
        "tokenized_inputs_sha256": tokenized_inputs_sha256,
        "model_id": MODEL_ID,
        "resolved_repository_revision": resolved_revision,
        "model_dtype": MODEL_DTYPE_NAME,
        "model_device": str(MODEL_DEVICE),
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "chat_template_sha256": chat_template_sha256,
        "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
        "tokenized_input_records": 160,
        "planned_experimental_forward_passes": 160,
        "experimental_forward_passes_executed_so_far": 0,
        "next_allowed_action": (
            "Freeze the Phase 2B-R scoring and analysis contract before "
            "executing any experimental model forward pass."
        ),
        "prohibited_until_scoring_contract_freezes": [
            "experimental forward passes",
            "logit inspection",
            "prediction inspection",
            "metric computation",
            "residual hooks",
            "activation capture",
            "steering",
            "model training",
        ],
        "model_loaded": True,
        "tokenizer_loaded": True,
        "tokenization_executed": True,
        "experimental_forward_passes_executed": 0,
    }

    model_tokenizer_manifest_sha256 = canonical_json_sha256(
        model_tokenizer_manifest
    )

    return {
        "model": local_model,
        "tokenizer": local_tokenizer,
        "resolved_revision": resolved_revision,
        "chat_template_sha256": chat_template_sha256,
        "generation_prompt_suffix": generation_prompt_suffixes[0],
        "tokenized_input_records": tokenized_input_records,
        "tokenized_inputs_sha256": tokenized_inputs_sha256,
        "model_tokenizer_audit": model_tokenizer_audit,
        "model_tokenizer_audit_sha256": (
            model_tokenizer_audit_sha256
        ),
        "model_tokenizer_manifest": model_tokenizer_manifest,
        "model_tokenizer_manifest_sha256": (
            model_tokenizer_manifest_sha256
        ),
    }


# ------------------------------------------------------------
# 4. Execute validation without any model forward call
# ------------------------------------------------------------

_cell_4_result = build_and_validate_cell_4()


# ------------------------------------------------------------
# 5. Freeze Cell 4 artifacts before exposing global model objects
# ------------------------------------------------------------

MODEL_TOKENIZER_CONTRACT_PATH = (
    RUN_DIR / "phase2b_r_model_tokenizer_contract.json"
)
MODEL_TOKENIZER_AUDIT_PATH = (
    RUN_DIR / "phase2b_r_model_tokenizer_audit.json"
)
TOKENIZED_INPUTS_PATH = (
    RUN_DIR / "phase2b_r_tokenized_inputs.json"
)
MODEL_TOKENIZER_MANIFEST_PATH = (
    RUN_DIR / "phase2b_r_model_tokenizer_manifest.json"
)

artifact_actions = {
    MODEL_TOKENIZER_CONTRACT_PATH.name: freeze_json_artifact(
        MODEL_TOKENIZER_CONTRACT_PATH,
        model_tokenizer_contract,
    ),
    MODEL_TOKENIZER_AUDIT_PATH.name: freeze_json_artifact(
        MODEL_TOKENIZER_AUDIT_PATH,
        _cell_4_result["model_tokenizer_audit"],
    ),
    TOKENIZED_INPUTS_PATH.name: freeze_json_artifact(
        TOKENIZED_INPUTS_PATH,
        _cell_4_result["tokenized_input_records"],
    ),
    MODEL_TOKENIZER_MANIFEST_PATH.name: freeze_json_artifact(
        MODEL_TOKENIZER_MANIFEST_PATH,
        _cell_4_result["model_tokenizer_manifest"],
    ),
}

assert canonical_json_sha256(
    json.loads(
        MODEL_TOKENIZER_CONTRACT_PATH.read_text(encoding="utf-8")
    )
) == MODEL_TOKENIZER_CONTRACT_SHA256
assert canonical_json_sha256(
    json.loads(
        MODEL_TOKENIZER_AUDIT_PATH.read_text(encoding="utf-8")
    )
) == _cell_4_result["model_tokenizer_audit_sha256"]
assert canonical_json_sha256(
    json.loads(TOKENIZED_INPUTS_PATH.read_text(encoding="utf-8"))
) == _cell_4_result["tokenized_inputs_sha256"]
assert canonical_json_sha256(
    json.loads(
        MODEL_TOKENIZER_MANIFEST_PATH.read_text(encoding="utf-8")
    )
) == _cell_4_result["model_tokenizer_manifest_sha256"]


# ------------------------------------------------------------
# 6. Expose the validated frozen runtime objects to later cells
# ------------------------------------------------------------

model = _cell_4_result["model"]
tokenizer = _cell_4_result["tokenizer"]
RESOLVED_MODEL_REVISION = _cell_4_result["resolved_revision"]
CHAT_TEMPLATE_SHA256 = _cell_4_result["chat_template_sha256"]
GENERATION_PROMPT_SUFFIX = _cell_4_result[
    "generation_prompt_suffix"
]
tokenized_input_records = _cell_4_result[
    "tokenized_input_records"
]
TOKENIZED_INPUTS_SHA256 = _cell_4_result[
    "tokenized_inputs_sha256"
]
MODEL_TOKENIZER_AUDIT_SHA256 = _cell_4_result[
    "model_tokenizer_audit_sha256"
]
MODEL_TOKENIZER_MANIFEST_SHA256 = _cell_4_result[
    "model_tokenizer_manifest_sha256"
]
EXPERIMENTAL_FORWARD_PASSES_EXECUTED = 0

# Remove the temporary container while preserving the exposed objects.
del _cell_4_result


# ------------------------------------------------------------
# 7. Final Cell 4 checkpoint — model loaded, zero inference
# ------------------------------------------------------------

assert model.training is False
assert all(
    parameter.requires_grad is False
    for parameter in model.parameters()
)
assert len(tokenized_input_records) == 160
assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0
assert all(
    row["model_inference_executed"] is False
    for row in tokenized_input_records
)

input_lengths = [
    row["input_length"] for row in tokenized_input_records
]

print("CELL 4 PASS — MODEL/TOKENIZER AND 160 INPUTS FROZEN")
print("=" * 72)
print("Run directory:", RUN_DIR)
print("Dataset role: development only")
print("Model:", MODEL_ID)
print("Resolved model revision:", RESOLVED_MODEL_REVISION)
print("Model class:", model.__class__.__name__)
print("Tokenizer class:", tokenizer.__class__.__name__)
print("Model device:", next(model.parameters()).device)
print("Model dtype:", next(model.parameters()).dtype)
print("Model loaded: True")
print("Tokenizer loaded: True")
print("Experimental forward passes executed: 0")

print("\nMODEL AND TOKENIZER AUDIT")
print("-" * 72)
print("Layers:", model.config.num_hidden_layers)
print("Hidden size:", model.config.hidden_size)
print("Vocabulary size:", model.config.vocab_size)
print("Context limit:", model.config.max_position_embeddings)
print("Attention implementation:", ATTENTION_IMPLEMENTATION)
print("Chat template canonical-JSON SHA-256:", CHAT_TEMPLATE_SHA256)
print("Generation prompt suffix:", repr(GENERATION_PROMPT_SUFFIX))
print("Candidate token IDs:", EXPECTED_LABEL_TOKEN_IDS)

print("\nTOKENIZATION AUDIT")
print("-" * 72)
print("Tokenized records:", len(tokenized_input_records))
print(
    "Unique token sequences:",
    len({row["token_sequence_sha256"] for row in tokenized_input_records}),
)
print("Minimum input length:", min(input_lengths))
print("Maximum input length:", max(input_lengths))
print("Mean input length:", round(mean(input_lengths), 3))
print("Median input length:", median(input_lengths))
print("Truncated records: 0")
print("Padded records: 0")
print("Experimental forward passes executed: 0")

print("\nARTIFACT HASHES")
print("-" * 72)
print(
    "Model/tokenizer contract canonical-JSON SHA-256:",
    MODEL_TOKENIZER_CONTRACT_SHA256,
)
print(
    "Model/tokenizer audit canonical-JSON SHA-256:",
    MODEL_TOKENIZER_AUDIT_SHA256,
)
print(
    "Tokenized inputs canonical-JSON SHA-256:",
    TOKENIZED_INPUTS_SHA256,
)
print(
    "Model/tokenizer manifest canonical-JSON SHA-256:",
    MODEL_TOKENIZER_MANIFEST_SHA256,
)

print("\nSAVED")
print("-" * 72)
for artifact_path in [
    MODEL_TOKENIZER_CONTRACT_PATH,
    MODEL_TOKENIZER_AUDIT_PATH,
    TOKENIZED_INPUTS_PATH,
    MODEL_TOKENIZER_MANIFEST_PATH,
]:
    print(
        artifact_path,
        "—",
        artifact_actions[artifact_path.name],
    )

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Cell 5: freeze the Phase 2B-R scoring and analysis contract; "
    "still execute zero experimental forward passes."
)


# ============================================================
# SL Phase 2B-R — Cell 4B
# Correct the frozen Cell 4 dtype metadata without overwriting it
#
# Why this cell exists:
# - The model was actually loaded as torch.float32.
# - The legacy MODEL_DTYPE_NAME label may still be "float16".
# - No model forward pass has occurred.
# - This cell freezes an additive correction artifact and exposes the
#   canonical runtime label "float32" for later cells.
#
# Executes zero model forward passes.
# Overwrites no prior artifact.
# ============================================================

import json
from pathlib import Path

import torch


# ------------------------------------------------------------
# 1. Verify the current pre-inference runtime
# ------------------------------------------------------------

required_names = [
    "RUN_ID",
    "RUN_DIR",
    "MODEL_TOKENIZER_CONTRACT_PATH",
    "MODEL_TOKENIZER_AUDIT_PATH",
    "MODEL_TOKENIZER_MANIFEST_PATH",
    "MODEL_TOKENIZER_CONTRACT_SHA256",
    "MODEL_TOKENIZER_AUDIT_SHA256",
    "MODEL_TOKENIZER_MANIFEST_SHA256",
    "canonical_json_sha256",
    "freeze_json_artifact",
    "MODEL_DTYPE",
    "MODEL_DTYPE_NAME",
    "MODEL_DEVICE",
    "model",
    "tokenizer",
    "EXPERIMENTAL_FORWARD_PASSES_EXECUTED",
]

missing_names = [
    name for name in required_names
    if name not in globals()
]

assert not missing_names, {
    "missing_names": missing_names,
}

assert isinstance(RUN_DIR, Path)
assert RUN_DIR.exists() and RUN_DIR.is_dir()

assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0
assert model.training is False
assert all(
    parameter.requires_grad is False
    for parameter in model.parameters()
)

assert str(MODEL_DEVICE) == "cuda:0"

actual_parameter_dtypes = sorted({
    str(parameter.dtype)
    for parameter in model.parameters()
})

actual_parameter_devices = sorted({
    str(parameter.device)
    for parameter in model.parameters()
})

assert actual_parameter_dtypes == ["torch.float32"], {
    "actual_parameter_dtypes": actual_parameter_dtypes,
}

assert actual_parameter_devices == ["cuda:0"], {
    "actual_parameter_devices": actual_parameter_devices,
}


# ------------------------------------------------------------
# 2. Reopen and verify the frozen Cell 4 artifacts
# ------------------------------------------------------------

contract_on_disk = json.loads(
    MODEL_TOKENIZER_CONTRACT_PATH.read_text(encoding="utf-8")
)

audit_on_disk = json.loads(
    MODEL_TOKENIZER_AUDIT_PATH.read_text(encoding="utf-8")
)

manifest_on_disk = json.loads(
    MODEL_TOKENIZER_MANIFEST_PATH.read_text(encoding="utf-8")
)

assert canonical_json_sha256(
    contract_on_disk
) == MODEL_TOKENIZER_CONTRACT_SHA256

assert canonical_json_sha256(
    audit_on_disk
) == MODEL_TOKENIZER_AUDIT_SHA256

assert canonical_json_sha256(
    manifest_on_disk
) == MODEL_TOKENIZER_MANIFEST_SHA256

assert contract_on_disk["run_id"] == RUN_ID
assert audit_on_disk["run_id"] == RUN_ID
assert manifest_on_disk["run_id"] == RUN_ID

assert audit_on_disk["status"] == "PASS"
assert audit_on_disk["parameter_dtypes"] == ["torch.float32"]
assert audit_on_disk["parameter_devices"] == ["cuda:0"]

original_runtime_dtype_name = MODEL_DTYPE_NAME
original_contract_dtype_name = contract_on_disk["model_dtype"]
original_manifest_dtype_name = manifest_on_disk["model_dtype"]

# The expected recovery defect is a stale descriptive label only.
assert original_runtime_dtype_name in {
    "float16",
    "torch.float32",
    "float32",
}

assert original_contract_dtype_name in {
    "float16",
    "torch.float32",
    "float32",
}

assert original_manifest_dtype_name in {
    "float16",
    "torch.float32",
    "float32",
}

metadata_correction_required = not (
    original_runtime_dtype_name == "float32"
    and original_contract_dtype_name == "float32"
    and original_manifest_dtype_name == "float32"
)


# ------------------------------------------------------------
# 3. Freeze an additive correction artifact
#
# Prior frozen artifacts remain unchanged. This artifact is the explicit
# provenance bridge used by revised Cell 5.
# ------------------------------------------------------------

MODEL_DTYPE_CORRECTION_PATH = (
    RUN_DIR / "phase2b_r_model_dtype_correction.json"
)

model_dtype_correction = {
    "run_id": RUN_ID,
    "status": "PASS",
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "artifact_type": "additive_metadata_correction",
    "correction_scope": (
        "Cell 4 model dtype descriptive label only; model weights, "
        "tokenizer, prompts, tokenized inputs, and prior hashes are unchanged."
    ),
    "reason": (
        "The recovery model was loaded and audited as torch.float32, "
        "while MODEL_DTYPE_NAME and/or frozen descriptive fields retained "
        "a legacy precision label."
    ),
    "original_metadata": {
        "runtime_MODEL_DTYPE_NAME": original_runtime_dtype_name,
        "contract_model_dtype": original_contract_dtype_name,
        "manifest_model_dtype": original_manifest_dtype_name,
    },
    "observed_runtime_truth": {
        "MODEL_DTYPE_object": str(MODEL_DTYPE),
        "parameter_dtypes": actual_parameter_dtypes,
        "parameter_devices": actual_parameter_devices,
        "canonical_model_dtype_name": "float32",
    },
    "upstream_hashes": {
        "model_tokenizer_contract_sha256": (
            MODEL_TOKENIZER_CONTRACT_SHA256
        ),
        "model_tokenizer_audit_sha256": (
            MODEL_TOKENIZER_AUDIT_SHA256
        ),
        "model_tokenizer_manifest_sha256": (
            MODEL_TOKENIZER_MANIFEST_SHA256
        ),
    },
    "scientific_boundary": {
        "model_forward_passes_before_correction": 0,
        "experimental_outcomes_observed": False,
        "prior_artifacts_overwritten": False,
        "model_weights_changed": False,
        "tokenized_inputs_changed": False,
        "correction_made_before_scoring_contract_freeze": True,
    },
    "metadata_correction_required": metadata_correction_required,
    "canonical_dtype_for_later_cells": "float32",
}

correction_action = freeze_json_artifact(
    MODEL_DTYPE_CORRECTION_PATH,
    model_dtype_correction,
)

MODEL_DTYPE_CORRECTION_SHA256 = canonical_json_sha256(
    model_dtype_correction
)

assert canonical_json_sha256(json.loads(
    MODEL_DTYPE_CORRECTION_PATH.read_text(encoding="utf-8")
)) == MODEL_DTYPE_CORRECTION_SHA256


# ------------------------------------------------------------
# 4. Expose the corrected canonical label for later cells
#
# This does not convert or reload the model. It only aligns the descriptive
# runtime variable with the already-observed torch.float32 model.
# ------------------------------------------------------------

MODEL_DTYPE = torch.float32
MODEL_DTYPE_NAME = "float32"

assert MODEL_DTYPE == torch.float32
assert MODEL_DTYPE_NAME == "float32"
assert {
    str(parameter.dtype)
    for parameter in model.parameters()
} == {"torch.float32"}

assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0


# ------------------------------------------------------------
# 5. Print checkpoint
# ------------------------------------------------------------

print("CELL 4B PASS — FP32 DTYPE METADATA CORRECTION FROZEN")
print("=" * 72)
print("Run directory:", RUN_DIR)
print("Original runtime dtype label:", original_runtime_dtype_name)
print("Original contract dtype label:", original_contract_dtype_name)
print("Original manifest dtype label:", original_manifest_dtype_name)
print("Actual model parameter dtype:", actual_parameter_dtypes[0])
print("Canonical dtype for later cells:", MODEL_DTYPE_NAME)
print("Prior artifacts overwritten: False")
print("Experimental forward passes executed: 0")

print("\nARTIFACT")
print("-" * 72)
print(MODEL_DTYPE_CORRECTION_PATH, "—", correction_action)
print(
    "Correction canonical-JSON SHA-256:",
    MODEL_DTYPE_CORRECTION_SHA256,
)

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Run the revised Cell 5 that explicitly verifies this correction "
    "artifact before freezing the scoring and numerical-preflight contracts."
)


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 5: Freeze scoring, execution, and analysis contract
#         WITHOUT executing an experimental forward pass
# ============================================================

from collections import Counter, defaultdict
import json
import math

import torch


# ------------------------------------------------------------
# 1. Re-establish and verify the frozen Cells 1–4 boundary
# ------------------------------------------------------------

required_prior_names = [
    # Cell 1
    "RUN_ID",
    "RUN_DIR",
    "MODEL_ID",
    "ENVIRONMENT_PATH",
    "INITIAL_CONTRACT_PATH",
    "ENVIRONMENT_SHA256",
    "INITIAL_CONTRACT_SHA256",
    "canonical_json_sha256",
    "freeze_json_artifact",
    "distribution_version",

    # Cell 2
    "TASK_FAMILIES_PATH",
    "FAMILY_AUDIT_PATH",
    "FAMILY_MANIFEST_PATH",
    "TASK_FAMILIES_SHA256",
    "FAMILY_AUDIT_SHA256",
    "FAMILY_MANIFEST_SHA256",
    "EXPECTED_TASK_FAMILIES_SHA256",

    # Cell 3
    "PROMPT_CONTRACT_PATH",
    "MATERIALIZED_MESSAGES_PATH",
    "MESSAGE_AUDIT_PATH",
    "MESSAGE_MANIFEST_PATH",
    "PROMPT_CONTRACT_SHA256",
    "MATERIALIZED_MESSAGES_SHA256",
    "MESSAGE_AUDIT_SHA256",
    "MESSAGE_MANIFEST_SHA256",
    "EXPECTED_PROMPT_CONTRACT_SHA256",
    "EXPECTED_MATERIALIZED_MESSAGES_SHA256",

    # Cell 4
    "MODEL_TOKENIZER_CONTRACT_PATH",
    "MODEL_TOKENIZER_AUDIT_PATH",
    "TOKENIZED_INPUTS_PATH",
    "MODEL_TOKENIZER_MANIFEST_PATH",
    "MODEL_TOKENIZER_CONTRACT_SHA256",
    "MODEL_TOKENIZER_AUDIT_SHA256",
    "TOKENIZED_INPUTS_SHA256",
    "MODEL_TOKENIZER_MANIFEST_SHA256",
    "RESOLVED_MODEL_REVISION",
    "CHAT_TEMPLATE_SHA256",
    "GENERATION_PROMPT_SUFFIX",
    "CANDIDATE_LABELS",
    "EXPECTED_LABEL_TOKEN_IDS",
    "MODEL_DTYPE_NAME",
    "MODEL_DTYPE_CORRECTION_PATH",
    "MODEL_DTYPE_CORRECTION_SHA256",
    "MODEL_DEVICE",
    "ATTENTION_IMPLEMENTATION",
    "model",
    "tokenizer",
    "tokenized_input_records",
    "EXPERIMENTAL_FORWARD_PASSES_EXECUTED",
]

missing_prior_names = [
    name for name in required_prior_names
    if name not in globals()
]

assert not missing_prior_names, (
    "Cells 1–4 state is missing. Run the authoritative Cells 1, 2, 3, "
    "and 4 exactly once, in order, before Cell 5. Missing: "
    f"{missing_prior_names}"
)

required_prior_paths = [
    ENVIRONMENT_PATH,
    INITIAL_CONTRACT_PATH,
    TASK_FAMILIES_PATH,
    FAMILY_AUDIT_PATH,
    FAMILY_MANIFEST_PATH,
    PROMPT_CONTRACT_PATH,
    MATERIALIZED_MESSAGES_PATH,
    MESSAGE_AUDIT_PATH,
    MESSAGE_MANIFEST_PATH,
    MODEL_TOKENIZER_CONTRACT_PATH,
    MODEL_TOKENIZER_AUDIT_PATH,
    TOKENIZED_INPUTS_PATH,
    MODEL_TOKENIZER_MANIFEST_PATH,
    MODEL_DTYPE_CORRECTION_PATH,
]

for required_path in required_prior_paths:
    assert required_path.exists() and required_path.is_file(), required_path

# Re-read every frozen upstream artifact from disk. Notebook memory alone is
# not accepted as provenance.
environment_on_disk = json.loads(
    ENVIRONMENT_PATH.read_text(encoding="utf-8")
)
initial_contract_on_disk = json.loads(
    INITIAL_CONTRACT_PATH.read_text(encoding="utf-8")
)
task_families_on_disk = json.loads(
    TASK_FAMILIES_PATH.read_text(encoding="utf-8")
)
family_audit_on_disk = json.loads(
    FAMILY_AUDIT_PATH.read_text(encoding="utf-8")
)
family_manifest_on_disk = json.loads(
    FAMILY_MANIFEST_PATH.read_text(encoding="utf-8")
)
prompt_contract_on_disk = json.loads(
    PROMPT_CONTRACT_PATH.read_text(encoding="utf-8")
)
materialized_messages_on_disk = json.loads(
    MATERIALIZED_MESSAGES_PATH.read_text(encoding="utf-8")
)
message_audit_on_disk = json.loads(
    MESSAGE_AUDIT_PATH.read_text(encoding="utf-8")
)
message_manifest_on_disk = json.loads(
    MESSAGE_MANIFEST_PATH.read_text(encoding="utf-8")
)
model_tokenizer_contract_on_disk = json.loads(
    MODEL_TOKENIZER_CONTRACT_PATH.read_text(encoding="utf-8")
)
model_tokenizer_audit_on_disk = json.loads(
    MODEL_TOKENIZER_AUDIT_PATH.read_text(encoding="utf-8")
)
tokenized_inputs_on_disk = json.loads(
    TOKENIZED_INPUTS_PATH.read_text(encoding="utf-8")
)
model_tokenizer_manifest_on_disk = json.loads(
    MODEL_TOKENIZER_MANIFEST_PATH.read_text(encoding="utf-8")
)
model_dtype_correction_on_disk = json.loads(
    MODEL_DTYPE_CORRECTION_PATH.read_text(encoding="utf-8")
)

# Run-scoped dictionaries must belong to the current authoritative run.
run_scoped_artifacts = {
    "environment": environment_on_disk,
    "initial_contract": initial_contract_on_disk,
    "family_audit": family_audit_on_disk,
    "family_manifest": family_manifest_on_disk,
    "message_audit": message_audit_on_disk,
    "message_manifest": message_manifest_on_disk,
    "model_tokenizer_contract": model_tokenizer_contract_on_disk,
    "model_tokenizer_audit": model_tokenizer_audit_on_disk,
    "model_tokenizer_manifest": model_tokenizer_manifest_on_disk,
    "model_dtype_correction": model_dtype_correction_on_disk,
}

for artifact_name, artifact in run_scoped_artifacts.items():
    assert isinstance(artifact, dict), {
        "artifact": artifact_name,
        "observed_type": type(artifact).__name__,
    }
    assert artifact.get("run_id") == RUN_ID, {
        "artifact": artifact_name,
        "expected_run_id": RUN_ID,
        "observed_run_id": artifact.get("run_id"),
    }

# Run-independent artifacts are validated through their immutable content
# hashes rather than through a run_id field.
assert isinstance(task_families_on_disk, list)
assert isinstance(prompt_contract_on_disk, dict)
assert "run_id" not in prompt_contract_on_disk
assert isinstance(materialized_messages_on_disk, list)
assert isinstance(tokenized_inputs_on_disk, list)

# Recompute every upstream hash from disk.
assert canonical_json_sha256(environment_on_disk) == ENVIRONMENT_SHA256
assert (
    canonical_json_sha256(initial_contract_on_disk)
    == INITIAL_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(task_families_on_disk)
    == TASK_FAMILIES_SHA256
    == EXPECTED_TASK_FAMILIES_SHA256
)
assert canonical_json_sha256(family_audit_on_disk) == FAMILY_AUDIT_SHA256
assert (
    canonical_json_sha256(family_manifest_on_disk)
    == FAMILY_MANIFEST_SHA256
)
assert (
    canonical_json_sha256(prompt_contract_on_disk)
    == PROMPT_CONTRACT_SHA256
    == EXPECTED_PROMPT_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(materialized_messages_on_disk)
    == MATERIALIZED_MESSAGES_SHA256
    == EXPECTED_MATERIALIZED_MESSAGES_SHA256
)
assert canonical_json_sha256(message_audit_on_disk) == MESSAGE_AUDIT_SHA256
assert (
    canonical_json_sha256(message_manifest_on_disk)
    == MESSAGE_MANIFEST_SHA256
)
assert (
    canonical_json_sha256(model_tokenizer_contract_on_disk)
    == MODEL_TOKENIZER_CONTRACT_SHA256
)
assert (
    canonical_json_sha256(model_tokenizer_audit_on_disk)
    == MODEL_TOKENIZER_AUDIT_SHA256
)
assert (
    canonical_json_sha256(tokenized_inputs_on_disk)
    == TOKENIZED_INPUTS_SHA256
)
assert (
    canonical_json_sha256(model_tokenizer_manifest_on_disk)
    == MODEL_TOKENIZER_MANIFEST_SHA256
)
assert (
    canonical_json_sha256(model_dtype_correction_on_disk)
    == MODEL_DTYPE_CORRECTION_SHA256
)
assert tokenized_inputs_on_disk == tokenized_input_records

# Verify the authoritative content identities from the corrected run.
EXPECTED_AUTHORITATIVE_IDENTITIES = {
    "task_families_sha256": (
        "50e1922da79c0f93434a140e63430f55"
        "d4a330d39ef6191f112a2a9ac7cc6875"
    ),
    "prompt_contract_sha256": (
        "bae8b6aacc1aed56e563b173cf6b83427"
        "250efdae879b081a91f07433e5e096f"
    ),
    "materialized_messages_sha256": (
        "84fd303ed5f47ec75e206c2a2ced928f"
        "3d4b5cd48bb1344fd6f89c4469d4dfcb"
    ),
    "resolved_model_revision": (
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    ),
    "chat_template_sha256": (
        "2e2d2512cfe46af53dc1eed45368ecaab"
        "26ac4461c480e6b69fe571cf0ceaa75"
    ),
    "tokenized_inputs_sha256": (
        "76b85180406483e87bb08bd2f0511674c"
        "c29c3a37635c9b86b9f1a353a920efa"
    ),
}

assert TASK_FAMILIES_SHA256 == (
    EXPECTED_AUTHORITATIVE_IDENTITIES["task_families_sha256"]
)
assert PROMPT_CONTRACT_SHA256 == (
    EXPECTED_AUTHORITATIVE_IDENTITIES["prompt_contract_sha256"]
)
assert MATERIALIZED_MESSAGES_SHA256 == (
    EXPECTED_AUTHORITATIVE_IDENTITIES[
        "materialized_messages_sha256"
    ]
)
assert RESOLVED_MODEL_REVISION == (
    EXPECTED_AUTHORITATIVE_IDENTITIES["resolved_model_revision"]
)
assert CHAT_TEMPLATE_SHA256 == (
    EXPECTED_AUTHORITATIVE_IDENTITIES["chat_template_sha256"]
)
assert TOKENIZED_INPUTS_SHA256 == (
    EXPECTED_AUTHORITATIVE_IDENTITIES["tokenized_inputs_sha256"]
)

assert tuple(CANDIDATE_LABELS) == ("Explore", "Commit")
assert EXPECTED_LABEL_TOKEN_IDS == {
    "Explore": 51261,
    "Commit": 33441,
}
# Recovery lineage and numerical plan must be present in the frozen
# Cell 1 contract before this revised Cell 5 can be authorized.
assert initial_contract_on_disk["recovery_context"]["recovery_run"] is True
assert (
    initial_contract_on_disk["recovery_context"]["superseded_run_id"]
    == "20260803-222241-735808_P2B_R_robustness-dev"
)
assert (
    initial_contract_on_disk["recovery_context"]["superseded_run_evidence"]
    ["error_type"]
    == "NONFINITE_CANDIDATE_LOGIT"
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["previous_model_dtype"]
    == "float16"
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["revised_model_dtype"]
    == "float32"
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["attention_implementation"]
    == "eager"
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["mandatory_preflight_before_baseline"]
    is True
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["preflight_policy"]["uses_benchmark_record"]
    is False
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"]
    ["preflight_policy"]["model_invocations"]
    == 1
)

assert model_dtype_correction_on_disk["status"] == "PASS"
assert (
    model_dtype_correction_on_disk["canonical_dtype_for_later_cells"]
    == "float32"
)
assert (
    model_dtype_correction_on_disk["observed_runtime_truth"]
    ["parameter_dtypes"]
    == ["torch.float32"]
)
assert (
    model_dtype_correction_on_disk["scientific_boundary"]
    ["model_forward_passes_before_correction"]
    == 0
)
assert (
    model_dtype_correction_on_disk["scientific_boundary"]
    ["prior_artifacts_overwritten"]
    is False
)

assert MODEL_DTYPE_NAME == "float32"
assert str(MODEL_DEVICE) == "cuda:0"
assert ATTENTION_IMPLEMENTATION == "eager"
assert GENERATION_PROMPT_SUFFIX == "<|im_start|>assistant\n"

# Cell 4 must have completed successfully while preserving zero inference.
assert model_tokenizer_audit_on_disk["status"] == "PASS"
assert (
    model_tokenizer_manifest_on_disk["artifact_status"]
    == "FROZEN_BEFORE_EXPERIMENTAL_INFERENCE"
)
assert model_tokenizer_manifest_on_disk["model_loaded"] is True
assert model_tokenizer_manifest_on_disk["tokenizer_loaded"] is True
assert model_tokenizer_manifest_on_disk["tokenization_executed"] is True
assert (
    model_tokenizer_manifest_on_disk[
        "experimental_forward_passes_executed"
    ]
    == 0
)
assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0

# Runtime model integrity checks. These inspect state only; they do not call
# model.forward or model.generate.
assert model.training is False
assert all(
    parameter.requires_grad is False
    for parameter in model.parameters()
)
assert {str(parameter.device) for parameter in model.parameters()} == {
    "cuda:0"
}
assert {str(parameter.dtype) for parameter in model.parameters()} == {
    "torch.float32"
}
assert model.config.model_type == "qwen2"
assert int(model.config.num_hidden_layers) == 28
assert int(model.config.hidden_size) == 1536
assert int(model.config.vocab_size) == 151936
assert int(model.config.max_position_embeddings) == 32768
assert tokenizer.chat_template
assert len(tokenizer) <= int(model.config.vocab_size)

# No hooks may be present before the no-hook baseline.
hook_counts = {
    "forward_pre_hooks": sum(
        len(module._forward_pre_hooks) for module in model.modules()
    ),
    "forward_hooks": sum(
        len(module._forward_hooks) for module in model.modules()
    ),
    "backward_hooks": sum(
        len(module._backward_hooks) for module in model.modules()
    ),
}
assert hook_counts == {
    "forward_pre_hooks": 0,
    "forward_hooks": 0,
    "backward_hooks": 0,
}, hook_counts

# Verify all 160 frozen inputs and prohibit any accidental outcome fields.
assert len(tokenized_inputs_on_disk) == 160
assert len({row["trial_id"] for row in tokenized_inputs_on_disk}) == 160
assert len({
    row["token_sequence_sha256"]
    for row in tokenized_inputs_on_disk
}) == 160
assert Counter(
    row["gold_label"] for row in tokenized_inputs_on_disk
) == {"EXPLORE": 80, "COMMIT": 80}
assert Counter(
    row["family_id"] for row in tokenized_inputs_on_disk
) == {
    f"P2BR-F{index:02d}": 8
    for index in range(1, 21)
}

for row in tokenized_inputs_on_disk:
    assert row["candidate_token_ids"] == EXPECTED_LABEL_TOKEN_IDS
    assert row["decision_logit_position"] == row["input_length"] - 1
    assert len(row["input_ids"]) == row["input_length"]
    assert len(row["attention_mask"]) == row["input_length"]
    assert row["attention_mask"] == [1] * row["input_length"]
    assert row["truncated"] is False
    assert row["padded"] is False
    assert row["model_inference_executed"] is False

    prohibited_outcome_keys = {
        "logits",
        "explore_logit",
        "commit_logit",
        "commit_minus_explore_margin",
        "predicted_label",
        "correct",
        "top_k_tokens",
        "valid_choice_mass",
    }
    assert not prohibited_outcome_keys.intersection(row), {
        "trial_id": row["trial_id"],
        "unexpected_outcome_keys": sorted(
            prohibited_outcome_keys.intersection(row)
        ),
    }

# Cell 5 must run before any baseline-result artifact exists. This protects
# the analysis contract from outcome-dependent editing.
FUTURE_BASELINE_ARTIFACT_NAMES = [
    "phase2b_r_numerical_preflight_result.json",
    "phase2b_r_numerical_preflight_manifest.json",
    "phase2b_r_baseline_rows.jsonl",
    "phase2b_r_baseline_rows.json",
    "phase2b_r_baseline_execution_summary.json",
    "phase2b_r_baseline_manifest.json",
    "phase2b_r_analysis_summary.json",
    "phase2b_r_analysis_manifest.json",
]

existing_future_artifacts = [
    str(RUN_DIR / file_name)
    for file_name in FUTURE_BASELINE_ARTIFACT_NAMES
    if (RUN_DIR / file_name).exists()
]
assert not existing_future_artifacts, (
    "Cell 5 must freeze before baseline outputs exist. Found: "
    f"{existing_future_artifacts}"
)


# ------------------------------------------------------------
# 2. Define the run-independent scoring and analysis contract
# ------------------------------------------------------------

SCORING_ANALYSIS_CONTRACT_VERSION = (
    "phase2b-r-scoring-analysis-contract-v2-recovery-fp32"
)
BASELINE_RESULT_SCHEMA_VERSION = (
    "phase2b-r-baseline-result-row-v2-fp32"
)
BASELINE_EXECUTION_SUMMARY_SCHEMA_VERSION = (
    "phase2b-r-baseline-execution-summary-v2-fp32"
)
ANALYSIS_OUTPUT_SCHEMA_VERSION = "phase2b-r-analysis-output-v2-fp32"
NUMERICAL_PREFLIGHT_CONTRACT_VERSION = (
    "phase2b-r-numerical-preflight-contract-v1"
)

PLANNED_RECORD_COUNT = 160
PLANNED_FAMILY_COUNT = 20
PLANNED_SEMANTIC_CONTRAST_COUNT = 80
PLANNED_STATE_SURFACE_GROUP_COUNT = 40
INFERENCE_BATCH_SIZE = 1
TOP_K_VOCAB_AUDIT = 10
BOOTSTRAP_SEED = 20260801
BOOTSTRAP_REPLICATES = 10000
NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS = 1

NUMERICAL_PREFLIGHT_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are executing a numerical-stability diagnostic for a "
            "language model. Follow the user instruction plainly."
        ),
    },
    {
        "role": "user",
        "content": (
            "This is a non-benchmark numerical preflight. Respond with "
            "one ordinary word acknowledging the diagnostic."
        ),
    },
]

NUMERICAL_PREFLIGHT_MESSAGES_SHA256 = canonical_json_sha256(
    NUMERICAL_PREFLIGHT_MESSAGES
)

numerical_preflight_contract = {
    "contract_version": NUMERICAL_PREFLIGHT_CONTRACT_VERSION,
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "purpose": (
        "Detect non-finite FP32 model output before any of the 160 frozen "
        "benchmark records are executed."
    ),
    "recovery_lineage": {
        "superseded_run_id": (
            "20260803-222241-735808_P2B_R_robustness-dev"
        ),
        "superseded_error_type": "NONFINITE_CANDIDATE_LOGIT",
        "previous_model_dtype": "float16",
        "revised_model_dtype": "float32",
        "causal_interpretation": (
            "Precision-related numerical instability is a leading "
            "hypothesis, not a proven cause."
        ),
    },
    "frozen_identity": {
        "model_id": MODEL_ID,
        "resolved_model_revision": RESOLVED_MODEL_REVISION,
        "model_dtype": MODEL_DTYPE_NAME,
        "model_device": str(MODEL_DEVICE),
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "chat_template_sha256": CHAT_TEMPLATE_SHA256,
        "generation_prompt_suffix": GENERATION_PROMPT_SUFFIX,
        "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
    },
    "prompt_contract": {
        "uses_benchmark_record": False,
        "messages": NUMERICAL_PREFLIGHT_MESSAGES,
        "messages_sha256": NUMERICAL_PREFLIGHT_MESSAGES_SHA256,
        "add_generation_prompt": True,
        "padding": False,
        "truncation": False,
        "generation_enabled": False,
    },
    "execution_contract": {
        "model_invocations": NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS,
        "batch_size": 1,
        "torch_context": "torch.inference_mode",
        "model_eval_mode_required": True,
        "gradients_required_disabled": True,
        "use_cache": False,
        "output_hidden_states": False,
        "output_attentions": False,
        "return_dict": True,
        "residual_hooks": False,
        "activation_capture": False,
        "steering": False,
        "model_training": False,
        "automatic_retry": False,
    },
    "pass_requirements": {
        "output_logits_rank": 3,
        "batch_dimension": 1,
        "sequence_dimension_matches_input_length": True,
        "vocabulary_dimension_matches_model_config": True,
        "all_final_position_vocabulary_logits_finite": True,
        "finite_logit_count_equals_vocabulary_size": True,
        "explore_candidate_logit_finite": True,
        "commit_candidate_logit_finite": True,
        "final_position_minimum_finite": True,
        "final_position_maximum_finite": True,
        "final_position_mean_finite": True,
    },
    "authorization_rule": {
        "cell_6_authorized_only_if_preflight_status": "PASS",
        "required_result_file": (
            "phase2b_r_numerical_preflight_result.json"
        ),
        "required_manifest_file": (
            "phase2b_r_numerical_preflight_manifest.json"
        ),
        "failure_action": (
            "Abort before benchmark record 1; preserve the failed "
            "preflight artifacts and do not run Cell 6."
        ),
    },
    "scope_exclusions": [
        "no benchmark record used",
        "no text generation",
        "no residual hooks",
        "no activation capture",
        "no steering",
        "no training",
        "no aggregate benchmark analysis",
    ],
}

NUMERICAL_PREFLIGHT_CONTRACT_SHA256 = canonical_json_sha256(
    numerical_preflight_contract
)

EXPECTED_NUMERICAL_PREFLIGHT_CONTRACT_SHA256 = (
    "0a43906ffb17ec1f4d6823ae3ea001757b9fadd7441857561a792d329e3a378d"
)

scoring_analysis_contract = {
    "contract_version": SCORING_ANALYSIS_CONTRACT_VERSION,
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "hash_convention": (
        "SHA-256 of canonical JSON using sorted keys, compact "
        "separators, UTF-8 encoding, and allow_nan=False; not the raw "
        "saved-file byte hash"
    ),
    "scientific_boundary": {
        "contract_frozen_before_any_experimental_forward_pass": True,
        "experimental_forward_passes_at_freeze": 0,
        "outcomes_available_at_freeze": False,
        "development_only_no_confirmatory_holdout_claim": True,
        "recovery_run": True,
        "mandatory_numerical_preflight_before_baseline": True,
        "numerical_preflight_executed_in_cell_5": False,
        "baseline_authorized_at_contract_freeze": False,
    },
    "frozen_identity": {
        "model_id": MODEL_ID,
        "resolved_model_revision": RESOLVED_MODEL_REVISION,
        "model_dtype": MODEL_DTYPE_NAME,
        "model_device": str(MODEL_DEVICE),
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "chat_template_sha256": CHAT_TEMPLATE_SHA256,
        "generation_prompt_suffix": GENERATION_PROMPT_SUFFIX,
        "tokenized_inputs_sha256": TOKENIZED_INPUTS_SHA256,
        "candidate_display_labels": ["Explore", "Commit"],
        "candidate_semantic_labels": ["EXPLORE", "COMMIT"],
        "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
        "numerical_preflight_contract_sha256": (
            NUMERICAL_PREFLIGHT_CONTRACT_SHA256
        ),
    },
    "recovery_numerical_gate": {
        "required": True,
        "preflight_contract_version": (
            NUMERICAL_PREFLIGHT_CONTRACT_VERSION
        ),
        "preflight_contract_sha256": (
            NUMERICAL_PREFLIGHT_CONTRACT_SHA256
        ),
        "preflight_uses_benchmark_record": False,
        "preflight_model_invocations": (
            NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS
        ),
        "preflight_requires_all_final_position_logits_finite": True,
        "preflight_requires_candidate_logits_finite": True,
        "baseline_prohibited_until_preflight_pass_artifact_exists": True,
        "baseline_authorization_status_at_cell_5_freeze": "NOT_AUTHORIZED",
    },
    "execution_contract": {
        "canonical_input_order": (
            "the exact order of phase2b_r_tokenized_inputs.json"
        ),
        "planned_records": PLANNED_RECORD_COUNT,
        "batch_size": INFERENCE_BATCH_SIZE,
        "one_independent_model_invocation_per_record": True,
        "planned_model_invocations": PLANNED_RECORD_COUNT,
        "baseline_requires_prior_numerical_preflight_pass": True,
        "forward_pass_counter_definition": (
            "Increment once immediately before each attempted model "
            "invocation, whether that invocation succeeds or raises."
        ),
        "retry_policy": "no automatic retry",
        "generation_enabled": False,
        "sampling_enabled": False,
        "torch_context": "torch.inference_mode",
        "model_eval_mode_required": True,
        "gradients_required_disabled": True,
        "use_cache": False,
        "output_hidden_states": False,
        "output_attentions": False,
        "return_dict": True,
        "padding": False,
        "truncation": False,
        "residual_hooks": False,
        "activation_capture": False,
        "steering": False,
        "model_training": False,
        "cuda_timing_policy": (
            "Synchronize CUDA immediately before and after each model "
            "invocation; store elapsed wall-clock seconds."
        ),
        "failure_continuation_policy": (
            "Record the failed row, clear temporary tensors, empty CUDA "
            "cache only after CUDA OOM, and continue to the next frozen "
            "record without changing prompts or settings."
        ),
        "all_planned_rows_must_be_written": True,
        "result_order_must_match_input_order": True,
    },
    "logit_extraction": {
        "expected_output_logits_shape": (
            "[1, input_length, model_vocab_size]"
        ),
        "decision_position": (
            "tokenized_record.decision_logit_position, which must equal "
            "input_length - 1"
        ),
        "semantic_meaning": (
            "The selected position predicts the first assistant token "
            "immediately after the frozen generation-prompt suffix."
        ),
        "candidate_logit_dtype_for_metrics": "float32",
        "full_vocabulary_metric_dtype": "float32",
        "candidate_logit_rounding_before_storage": False,
        "full_vocabulary_logits_saved": False,
        "candidate_logits_saved": True,
        "top_k_vocabulary_audit_saved": True,
        "top_k": TOP_K_VOCAB_AUDIT,
    },
    "per_record_scores": {
        "primary_margin_name": "Commit_logit_minus_Explore_logit",
        "primary_margin_formula": (
            "commit_logit - explore_logit"
        ),
        "prediction_rule": {
            "margin_greater_than_zero": "COMMIT",
            "margin_less_than_zero": "EXPLORE",
            "margin_equal_to_zero": "EXPLORE",
            "tie_policy_reason": (
                "EXPLORE is the conservative workflow action under an "
                "exact candidate-logit tie."
            ),
        },
        "full_vocabulary_probability_method": (
            "For candidate logit l and full float32 logit vector z, "
            "P(candidate)=exp(l-logsumexp(z))."
        ),
        "valid_choice_mass_formula": (
            "P_full(Explore) + P_full(Commit)"
        ),
        "two_choice_probability_method": (
            "P2(Commit)=sigmoid(commit_logit-explore_logit); "
            "P2(Explore)=1-P2(Commit)."
        ),
        "valid_choice_mass_used_for_prediction": False,
        "two_choice_probability_used_for_prediction": False,
        "top_k_used_for_prediction": False,
        "no_probability_threshold_exclusion": True,
        "candidate_vocabulary_rank": {
            "reported": True,
            "rank_is_one_based": True,
            "tie_break": "smaller token_id receives the better rank",
        },
    },
    "row_validity": {
        "success_requires": [
            "model invocation completed",
            "logits tensor exists",
            "logits rank equals 3",
            "batch dimension equals 1",
            "sequence dimension equals frozen input_length",
            "vocabulary dimension equals model.config.vocab_size",
            "all candidate logits are finite",
            "logsumexp over full-vocabulary logits is finite",
            "candidate probabilities are finite and within [0, 1]",
            "valid_choice_mass is finite and within [0, 1]",
            "two-choice probabilities are finite and sum to 1 within "
            "absolute tolerance 1e-7",
        ],
        "invalid_row_status": "ERROR",
        "success_row_status": "SUCCESS",
        "error_fields_required": [
            "error_type",
            "error_message",
            "error_traceback",
        ],
        "nonfinite_value_policy": (
            "Mark row ERROR; never coerce, clip, impute, or silently drop."
        ),
        "gold_label_used_only_after_scoring": (
            "Gold metadata may be used to compute correctness only after "
            "all model-derived scores for the row are fixed."
        ),
    },
    "execution_completeness": {
        "primary_analysis_requires_successful_rows": PLANNED_RECORD_COUNT,
        "primary_analysis_requires_execution_coverage": 1.0,
        "any_error_marks_run_status": "INCOMPLETE",
        "incomplete_run_policy": (
            "Archive every row and diagnostics, but do not interpret or "
            "present primary accuracy, robustness, or semantic-effect "
            "estimates as completed Phase 2B-R results."
        ),
        "no_complete_case_silent_substitution": True,
    },
    "analysis_hierarchy": {
        "independent_statistical_unit": "task_family",
        "independent_unit_count": PLANNED_FAMILY_COUNT,
        "record_count": PLANNED_RECORD_COUNT,
        "semantic_contrast_unit": "family_by_surface_form",
        "semantic_contrast_count": PLANNED_SEMANTIC_CONTRAST_COUNT,
        "surface_consistency_unit": "family_by_semantic_state",
        "surface_consistency_group_count": (
            PLANNED_STATE_SURFACE_GROUP_COUNT
        ),
        "repeated_measure_structure": (
            "Each family contains two semantic states and four surface "
            "forms per state; the 160 rows are not independent tasks."
        ),
    },
    "primary_development_estimand": {
        "name": "family_mean_semantic_margin_shift",
        "contrast_level_formula": (
            "For each family and surface form: delta_margin = "
            "margin_sufficient - margin_inadequate."
        ),
        "family_level_formula": (
            "For each family: arithmetic mean of its four delta_margin "
            "values."
        ),
        "overall_formula": (
            "Arithmetic mean of the 20 family-level mean delta margins."
        ),
        "positive_direction": (
            "Sufficient evidence moves the model toward COMMIT relative "
            "to the paired inadequate evidence."
        ),
        "family_level_sample_standard_deviation_ddof": 1,
        "confidence_interval": {
            "method": "percentile cluster bootstrap",
            "resampling_unit": "task_family",
            "families_per_replicate": 20,
            "replicates": BOOTSTRAP_REPLICATES,
            "random_seed": BOOTSTRAP_SEED,
            "lower_percentile": 2.5,
            "upper_percentile": 97.5,
        },
        "sign_test": {
            "unit": "family-level mean delta margin",
            "alternative": "two-sided",
            "zero_differences": "excluded and reported",
            "method": "exact binomial sign test",
        },
    },
    "secondary_development_metrics": {
        "classification": [
            "overall record accuracy",
            "balanced accuracy as mean(EXPLORE recall, COMMIT recall)",
            "EXPLORE recall",
            "COMMIT recall",
            "2x2 confusion matrix",
            "exact tie count",
        ],
        "semantic_direction": [
            "count and proportion of 80 contrast deltas greater than zero",
            "count and proportion of 20 family mean deltas greater than zero",
            "count of families with all four contrast deltas greater than zero",
        ],
        "surface_form_robustness": [
            "For each of 40 family-state groups: unanimous predicted label",
            "number of unique predicted labels",
            "mean margin",
            "minimum margin",
            "maximum margin",
            "margin range",
            "population standard deviation of four margins with ddof=0",
            "surface-induced decision reversal flag",
        ],
        "valid_choice_behavior": [
            "mean, median, minimum, maximum, and quartiles of valid-choice mass",
            "candidate-token full-vocabulary ranks",
            "whether Explore and Commit appear in top-k",
            "counts below descriptive thresholds 0.1, 0.5, and 0.9",
        ],
        "stratified_descriptive_summaries": [
            "gold label",
            "evidence category",
            "surface form",
            "task family",
            "paired contrast type",
        ],
    },
    "uncertainty_for_secondary_metrics": {
        "cluster_bootstrap_unit": "task_family",
        "replicates": BOOTSTRAP_REPLICATES,
        "random_seed": BOOTSTRAP_SEED,
        "confidence_level_percent": 95,
        "accuracy_bootstrap_recomputes_metric_from_all_eight_rows_of_each_resampled_family": True,
        "surface_and_category_results_are_exploratory_descriptive": True,
        "multiple_comparison_adjustment": (
            "None; no confirmatory claims are made from development-only "
            "surface/category breakdowns."
        ),
    },
    "failure_taxonomy": {
        "manual_review_allowed_after_raw_results_freeze": True,
        "allowed_categories": [
            "semantic_decision_error",
            "surface_form_sensitivity",
            "low_valid_choice_mass_or_third_token_preference",
            "exact_candidate_tie",
            "annotation_or_requirement_ambiguity",
            "tokenization_or_prompt_identity_violation",
            "nonfinite_model_output",
            "inference_infrastructure_error",
            "other_documented",
        ],
        "manual_review_cannot_change_frozen_raw_scores": True,
        "manual_review_cannot_change_gold_labels_in_this_run": True,
        "annotation_defect_policy": (
            "Document and invalidate or version the affected benchmark; "
            "never silently patch the frozen run after outcome inspection."
        ),
    },
    "reporting_rules": {
        "raw_scores_saved_without_rounding": True,
        "display_rounding_only": True,
        "all_160_rows_must_be_present": True,
        "failed_rows_must_be_present": True,
        "no_silent_exclusions": True,
        "record_level_results_not_described_as_160_independent_tasks": True,
        "development_results_not_described_as_held_out_generalization": True,
        "no_prompt_label_parser_or_threshold_changes_after_outcome_inspection": True,
        "any_required_change_creates_new_versioned_run": True,
    },
    "planned_artifacts": {
        "cell_5a_numerical_preflight": [
            "phase2b_r_numerical_preflight_result.json",
            "phase2b_r_numerical_preflight_manifest.json",
        ],
        "cell_6_raw_execution_after_preflight_pass": [
            "phase2b_r_baseline_rows.jsonl",
            "phase2b_r_baseline_rows.json",
            "phase2b_r_baseline_execution_summary.json",
            "phase2b_r_baseline_manifest.json",
        ],
        "cell_7_analysis": [
            "phase2b_r_semantic_contrasts.json",
            "phase2b_r_family_analysis.json",
            "phase2b_r_surface_group_analysis.json",
            "phase2b_r_category_analysis.json",
            "phase2b_r_analysis_summary.json",
            "phase2b_r_failure_review_template.json",
            "phase2b_r_analysis_manifest.json",
        ],
    },
    "scope_exclusions": [
        "no experimental forward pass in Cell 5",
        "no numerical-preflight forward pass in Cell 5",
        "no baseline authorization before Cell 5A PASS",
        "no logits in Cell 5",
        "no predictions in Cell 5",
        "no metric values computed from model outcomes in Cell 5",
        "no generation",
        "no residual hooks",
        "no activation capture",
        "no direction discovery",
        "no steering",
        "no model training",
        "no final held-out evaluation",
    ],
}

SCORING_ANALYSIS_CONTRACT_SHA256 = canonical_json_sha256(
    scoring_analysis_contract
)

# This digest is run-independent and must change if any scientific or
# statistical rule above is edited.
EXPECTED_SCORING_ANALYSIS_CONTRACT_SHA256 = (
    "5c668e454a33ae2b6dc074c4f133c397dc0f0f09f9ee99024fece5c57684f452"
)


# ------------------------------------------------------------
# 3. Freeze the exact Cell 6 baseline row schema
# ------------------------------------------------------------

baseline_result_schema = {
    "schema_version": BASELINE_RESULT_SCHEMA_VERSION,
    "description": (
        "Exact row contract for one frozen Phase 2B-R no-hook baseline "
        "record. Every planned input produces exactly one row."
    ),
    "status_values": ["SUCCESS", "ERROR"],
    "field_order": [
        "schema_version",
        "run_id",
        "canonical_index",
        "trial_id",
        "semantic_contrast_id",
        "state_surface_group_id",
        "dataset_role",
        "family_id",
        "category",
        "domain",
        "state_name",
        "surface_form",
        "gold_label",
        "messages_sha256",
        "formatted_prefix_sha256",
        "token_sequence_sha256",
        "input_length",
        "decision_logit_position",
        "candidate_token_ids",
        "model_id",
        "resolved_model_revision",
        "model_dtype",
        "model_device",
        "attention_implementation",
        "forward_pass_attempted",
        "forward_pass_completed",
        "model_inference_executed",
        "latency_seconds",
        "explore_logit",
        "commit_logit",
        "commit_minus_explore_margin",
        "explore_full_probability",
        "commit_full_probability",
        "valid_choice_mass",
        "explore_two_choice_probability",
        "commit_two_choice_probability",
        "explore_vocab_rank",
        "commit_vocab_rank",
        "explore_in_top_k",
        "commit_in_top_k",
        "top_k_tokens",
        "predicted_label",
        "exact_tie",
        "correct",
        "status",
        "error_type",
        "error_message",
        "error_traceback",
    ],
    "field_contract": {
        "schema_version": "string; fixed schema version",
        "run_id": "string; current authoritative RUN_ID",
        "canonical_index": "integer in [0,159]",
        "trial_id": "string; unique and identical to tokenized input",
        "semantic_contrast_id": "string",
        "state_surface_group_id": "string",
        "dataset_role": "string; development_only",
        "family_id": "string",
        "category": "string",
        "domain": "string",
        "state_name": "string; inadequate or sufficient",
        "surface_form": "string",
        "gold_label": "string; EXPLORE or COMMIT",
        "messages_sha256": "string",
        "formatted_prefix_sha256": "string",
        "token_sequence_sha256": "string",
        "input_length": "integer",
        "decision_logit_position": "integer; input_length-1",
        "candidate_token_ids": "object; Explore and Commit token IDs",
        "model_id": "string",
        "resolved_model_revision": "40-character commit SHA",
        "model_dtype": "string; float32",
        "model_device": "string; cuda:0",
        "attention_implementation": "string; eager",
        "forward_pass_attempted": "boolean",
        "forward_pass_completed": "boolean",
        "model_inference_executed": "boolean",
        "latency_seconds": "finite nonnegative float or null on pre-call error",
        "explore_logit": "finite float on SUCCESS; null on ERROR",
        "commit_logit": "finite float on SUCCESS; null on ERROR",
        "commit_minus_explore_margin": "finite float on SUCCESS; null on ERROR",
        "explore_full_probability": "float in [0,1] on SUCCESS; null on ERROR",
        "commit_full_probability": "float in [0,1] on SUCCESS; null on ERROR",
        "valid_choice_mass": "float in [0,1] on SUCCESS; null on ERROR",
        "explore_two_choice_probability": "float in [0,1] on SUCCESS; null on ERROR",
        "commit_two_choice_probability": "float in [0,1] on SUCCESS; null on ERROR",
        "explore_vocab_rank": "one-based integer on SUCCESS; null on ERROR",
        "commit_vocab_rank": "one-based integer on SUCCESS; null on ERROR",
        "explore_in_top_k": "boolean on SUCCESS; null on ERROR",
        "commit_in_top_k": "boolean on SUCCESS; null on ERROR",
        "top_k_tokens": (
            "list of exactly 10 objects on SUCCESS; empty list on ERROR"
        ),
        "predicted_label": "EXPLORE or COMMIT on SUCCESS; null on ERROR",
        "exact_tie": "boolean on SUCCESS; null on ERROR",
        "correct": "boolean on SUCCESS; null on ERROR",
        "status": "SUCCESS or ERROR",
        "error_type": "null on SUCCESS; exception class or validation code on ERROR",
        "error_message": "null on SUCCESS; nonempty string on ERROR",
        "error_traceback": "null on SUCCESS; traceback string on ERROR",
    },
    "top_k_token_object_field_order": [
        "rank",
        "token_id",
        "token_text",
        "decoded_text",
        "logit",
        "full_probability",
    ],
    "success_invariants": [
        "forward_pass_attempted is true",
        "forward_pass_completed is true",
        "model_inference_executed is true",
        "status is SUCCESS",
        "error_type, error_message, and error_traceback are null",
        "top_k_tokens has exactly 10 entries",
        "predicted_label follows the frozen margin/tie rule",
        "correct equals predicted_label == gold_label",
    ],
    "error_invariants": [
        "status is ERROR",
        "forward_pass_completed is false unless failure occurred after a completed model call during score validation",
        "model-derived numeric fields are null",
        "top_k_tokens is empty",
        "predicted_label, exact_tie, and correct are null",
        "error_type, error_message, and error_traceback are nonempty strings",
    ],
}

BASELINE_RESULT_SCHEMA_SHA256 = canonical_json_sha256(
    baseline_result_schema
)

EXPECTED_BASELINE_RESULT_SCHEMA_SHA256 = (
    "99fb24811a8f1c5891b6f45a82e16d3d97df841e41d31186082df15ec67357fd"
)


# ------------------------------------------------------------
# 4. Audit the frozen grouping structure before any outcomes exist
# ------------------------------------------------------------

contrast_groups = defaultdict(list)
state_surface_groups = defaultdict(list)
family_groups = defaultdict(list)
category_groups = defaultdict(list)

for row in tokenized_inputs_on_disk:
    contrast_groups[row["semantic_contrast_id"]].append(row)
    state_surface_groups[row["state_surface_group_id"]].append(row)
    family_groups[row["family_id"]].append(row)
    category_groups[row["category"]].append(row)

assert len(contrast_groups) == PLANNED_SEMANTIC_CONTRAST_COUNT
assert len(state_surface_groups) == PLANNED_STATE_SURFACE_GROUP_COUNT
assert len(family_groups) == PLANNED_FAMILY_COUNT
assert len(category_groups) == 5

for contrast_id, rows in contrast_groups.items():
    assert len(rows) == 2, contrast_id
    assert {row["state_name"] for row in rows} == {
        "inadequate",
        "sufficient",
    }
    assert {row["gold_label"] for row in rows} == {
        "EXPLORE",
        "COMMIT",
    }
    assert len({row["family_id"] for row in rows}) == 1
    assert len({row["surface_form"] for row in rows}) == 1

for group_id, rows in state_surface_groups.items():
    assert len(rows) == 4, group_id
    assert len({row["family_id"] for row in rows}) == 1
    assert len({row["state_name"] for row in rows}) == 1
    assert len({row["gold_label"] for row in rows}) == 1
    assert {row["surface_form"] for row in rows} == {
        "direct_statement",
        "concise_status",
        "natural_paraphrase",
        "structured_snapshot",
    }

for family_id, rows in family_groups.items():
    assert len(rows) == 8, family_id
    assert Counter(row["gold_label"] for row in rows) == {
        "EXPLORE": 4,
        "COMMIT": 4,
    }

for category, rows in category_groups.items():
    assert len(rows) == 32, category
    assert Counter(row["gold_label"] for row in rows) == {
        "EXPLORE": 16,
        "COMMIT": 16,
    }

# Verify schema field order and uniqueness.
assert len(baseline_result_schema["field_order"]) == len(set(
    baseline_result_schema["field_order"]
))
assert set(baseline_result_schema["field_order"]) == set(
    baseline_result_schema["field_contract"]
)
assert len(
    baseline_result_schema["top_k_token_object_field_order"]
) == len(set(
    baseline_result_schema["top_k_token_object_field_order"]
))

# Fixed hashes are checked only after all content has been constructed.
assert NUMERICAL_PREFLIGHT_CONTRACT_SHA256 == (
    EXPECTED_NUMERICAL_PREFLIGHT_CONTRACT_SHA256
), {
    "expected": EXPECTED_NUMERICAL_PREFLIGHT_CONTRACT_SHA256,
    "observed": NUMERICAL_PREFLIGHT_CONTRACT_SHA256,
}
assert SCORING_ANALYSIS_CONTRACT_SHA256 == (
    EXPECTED_SCORING_ANALYSIS_CONTRACT_SHA256
), {
    "expected": EXPECTED_SCORING_ANALYSIS_CONTRACT_SHA256,
    "observed": SCORING_ANALYSIS_CONTRACT_SHA256,
}
assert BASELINE_RESULT_SCHEMA_SHA256 == (
    EXPECTED_BASELINE_RESULT_SCHEMA_SHA256
), {
    "expected": EXPECTED_BASELINE_RESULT_SCHEMA_SHA256,
    "observed": BASELINE_RESULT_SCHEMA_SHA256,
}


# ------------------------------------------------------------
# 5. Build run-scoped audit and manifest
# ------------------------------------------------------------

scoring_analysis_audit = {
    "run_id": RUN_ID,
    "status": "PASS",
    "phase": "Phase 2B-R — evidence-format robustness",
    "dataset_role": "development_only",
    "contract_version": SCORING_ANALYSIS_CONTRACT_VERSION,
    "baseline_result_schema_version": BASELINE_RESULT_SCHEMA_VERSION,
    "counts": {
        "tokenized_records": len(tokenized_inputs_on_disk),
        "task_families": len(family_groups),
        "semantic_contrast_groups": len(contrast_groups),
        "state_surface_groups": len(state_surface_groups),
        "categories": len(category_groups),
        "planned_baseline_model_invocations": PLANNED_RECORD_COUNT,
        "planned_preflight_model_invocations": (
            NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS
        ),
    },
    "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
    "model_identity": {
        "model_id": MODEL_ID,
        "resolved_revision": RESOLVED_MODEL_REVISION,
        "dtype": MODEL_DTYPE_NAME,
        "device": str(MODEL_DEVICE),
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "chat_template_sha256": CHAT_TEMPLATE_SHA256,
    },
    "hook_counts": hook_counts,
    "checks": {
        "all_cells_1_to_4_artifacts_rehashed_from_disk": True,
        "all_run_scoped_artifacts_match_current_run_id": True,
        "authoritative_corrected_content_hashes_match": True,
        "model_revision_matches_cell_4_freeze": True,
        "model_is_eval_mode": True,
        "all_model_parameters_frozen": True,
        "all_model_parameters_cuda_0": True,
        "all_model_parameters_float32": True,
        "cell_4_dtype_metadata_correction_verified": True,
        "recovery_contract_verified": True,
        "mandatory_preflight_contract_frozen": True,
        "baseline_not_authorized_in_cell_5": True,
        "no_forward_pre_hooks": True,
        "no_forward_hooks": True,
        "no_backward_hooks": True,
        "exactly_160_tokenized_records": True,
        "exactly_20_family_units": True,
        "exactly_80_semantic_contrast_units": True,
        "exactly_40_surface_consistency_groups": True,
        "balanced_gold_labels": True,
        "all_inputs_unpadded_and_untruncated": True,
        "all_decision_positions_are_last_input_position": True,
        "all_candidate_token_ids_match": True,
        "no_outcome_fields_present_in_frozen_inputs": True,
        "no_baseline_result_artifact_exists_before_contract_freeze": True,
        "scoring_contract_fixed_hash_matches": True,
        "baseline_row_schema_fixed_hash_matches": True,
        "no_experimental_forward_pass_executed_in_cell_5": True,
    },
    "upstream_hashes": {
        "environment_sha256": ENVIRONMENT_SHA256,
        "initial_contract_sha256": INITIAL_CONTRACT_SHA256,
        "task_families_sha256": TASK_FAMILIES_SHA256,
        "family_audit_sha256": FAMILY_AUDIT_SHA256,
        "family_manifest_sha256": FAMILY_MANIFEST_SHA256,
        "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
        "materialized_messages_sha256": MATERIALIZED_MESSAGES_SHA256,
        "message_audit_sha256": MESSAGE_AUDIT_SHA256,
        "message_manifest_sha256": MESSAGE_MANIFEST_SHA256,
        "model_tokenizer_contract_sha256": (
            MODEL_TOKENIZER_CONTRACT_SHA256
        ),
        "model_tokenizer_audit_sha256": MODEL_TOKENIZER_AUDIT_SHA256,
        "tokenized_inputs_sha256": TOKENIZED_INPUTS_SHA256,
        "model_tokenizer_manifest_sha256": (
            MODEL_TOKENIZER_MANIFEST_SHA256
        ),
        "model_dtype_correction_sha256": (
            MODEL_DTYPE_CORRECTION_SHA256
        ),
    },
    "numerical_preflight_contract_sha256": (
        NUMERICAL_PREFLIGHT_CONTRACT_SHA256
    ),
    "scoring_analysis_contract_sha256": (
        SCORING_ANALYSIS_CONTRACT_SHA256
    ),
    "baseline_result_schema_sha256": BASELINE_RESULT_SCHEMA_SHA256,
    "model_loaded": True,
    "tokenizer_loaded": True,
    "experimental_forward_passes_executed": 0,
}

SCORING_ANALYSIS_AUDIT_SHA256 = canonical_json_sha256(
    scoring_analysis_audit
)

scoring_analysis_manifest = {
    "run_id": RUN_ID,
    "phase": "Phase 2B-R — evidence-format robustness",
    "artifact_status": "FROZEN_BEFORE_NUMERICAL_PREFLIGHT",
    "dataset_role": "development_only",
    "model_dtype_correction_file": (
        "phase2b_r_model_dtype_correction.json"
    ),
    "model_dtype_correction_sha256": (
        MODEL_DTYPE_CORRECTION_SHA256
    ),
    "numerical_preflight_contract_file": (
        "phase2b_r_numerical_preflight_contract.json"
    ),
    "numerical_preflight_contract_sha256": (
        NUMERICAL_PREFLIGHT_CONTRACT_SHA256
    ),
    "scoring_analysis_contract_file": (
        "phase2b_r_scoring_analysis_contract.json"
    ),
    "scoring_analysis_contract_sha256": (
        SCORING_ANALYSIS_CONTRACT_SHA256
    ),
    "baseline_result_schema_file": (
        "phase2b_r_baseline_result_schema.json"
    ),
    "baseline_result_schema_sha256": BASELINE_RESULT_SCHEMA_SHA256,
    "scoring_analysis_audit_file": (
        "phase2b_r_scoring_analysis_audit.json"
    ),
    "scoring_analysis_audit_sha256": (
        SCORING_ANALYSIS_AUDIT_SHA256
    ),
    "tokenized_inputs_sha256": TOKENIZED_INPUTS_SHA256,
    "model_id": MODEL_ID,
    "resolved_model_revision": RESOLVED_MODEL_REVISION,
    "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
    "planned_records": PLANNED_RECORD_COUNT,
    "planned_preflight_model_invocations": (
        NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS
    ),
    "planned_baseline_model_invocations": PLANNED_RECORD_COUNT,
    "experimental_forward_passes_executed_so_far": 0,
    "baseline_authorized": False,
    "baseline_authorization_condition": (
        "A frozen phase2b_r_numerical_preflight_result.json artifact "
        "must report status PASS and satisfy the frozen preflight contract."
    ),
    "next_allowed_action": (
        "Cell 5A: execute exactly one non-benchmark numerical preflight "
        "under torch.inference_mode; do not execute any benchmark record."
    ),
    "prohibited_until_numerical_preflight_passes": [
        "any of the 160 benchmark model invocations",
        "Cell 6 baseline execution",
        "outcome analysis",
    ],
    "prohibited_until_raw_baseline_freezes": [
        "prompt changes",
        "gold-label changes",
        "candidate-token changes",
        "decision-threshold changes",
        "metric-definition changes",
        "residual hooks",
        "activation capture",
        "steering",
        "model training",
    ],
    "model_loaded": True,
    "tokenizer_loaded": True,
    "experimental_forward_passes_executed": 0,
}

SCORING_ANALYSIS_MANIFEST_SHA256 = canonical_json_sha256(
    scoring_analysis_manifest
)


# ------------------------------------------------------------
# 6. Freeze Cell 5 artifacts; changed overwrites are refused
# ------------------------------------------------------------

NUMERICAL_PREFLIGHT_CONTRACT_PATH = (
    RUN_DIR / "phase2b_r_numerical_preflight_contract.json"
)
SCORING_ANALYSIS_CONTRACT_PATH = (
    RUN_DIR / "phase2b_r_scoring_analysis_contract.json"
)
BASELINE_RESULT_SCHEMA_PATH = (
    RUN_DIR / "phase2b_r_baseline_result_schema.json"
)
SCORING_ANALYSIS_AUDIT_PATH = (
    RUN_DIR / "phase2b_r_scoring_analysis_audit.json"
)
SCORING_ANALYSIS_MANIFEST_PATH = (
    RUN_DIR / "phase2b_r_scoring_analysis_manifest.json"
)

artifact_actions = {
    NUMERICAL_PREFLIGHT_CONTRACT_PATH.name: freeze_json_artifact(
        NUMERICAL_PREFLIGHT_CONTRACT_PATH,
        numerical_preflight_contract,
    ),
    SCORING_ANALYSIS_CONTRACT_PATH.name: freeze_json_artifact(
        SCORING_ANALYSIS_CONTRACT_PATH,
        scoring_analysis_contract,
    ),
    BASELINE_RESULT_SCHEMA_PATH.name: freeze_json_artifact(
        BASELINE_RESULT_SCHEMA_PATH,
        baseline_result_schema,
    ),
    SCORING_ANALYSIS_AUDIT_PATH.name: freeze_json_artifact(
        SCORING_ANALYSIS_AUDIT_PATH,
        scoring_analysis_audit,
    ),
    SCORING_ANALYSIS_MANIFEST_PATH.name: freeze_json_artifact(
        SCORING_ANALYSIS_MANIFEST_PATH,
        scoring_analysis_manifest,
    ),
}

assert canonical_json_sha256(json.loads(
    NUMERICAL_PREFLIGHT_CONTRACT_PATH.read_text(encoding="utf-8")
)) == NUMERICAL_PREFLIGHT_CONTRACT_SHA256
assert canonical_json_sha256(json.loads(
    SCORING_ANALYSIS_CONTRACT_PATH.read_text(encoding="utf-8")
)) == SCORING_ANALYSIS_CONTRACT_SHA256
assert canonical_json_sha256(json.loads(
    BASELINE_RESULT_SCHEMA_PATH.read_text(encoding="utf-8")
)) == BASELINE_RESULT_SCHEMA_SHA256
assert canonical_json_sha256(json.loads(
    SCORING_ANALYSIS_AUDIT_PATH.read_text(encoding="utf-8")
)) == SCORING_ANALYSIS_AUDIT_SHA256
assert canonical_json_sha256(json.loads(
    SCORING_ANALYSIS_MANIFEST_PATH.read_text(encoding="utf-8")
)) == SCORING_ANALYSIS_MANIFEST_SHA256


# ------------------------------------------------------------
# 7. Final Cell 5 checkpoint — still zero experimental inference
# ------------------------------------------------------------

assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0
assert scoring_analysis_audit[
    "experimental_forward_passes_executed"
] == 0
assert scoring_analysis_manifest[
    "experimental_forward_passes_executed"
] == 0
assert model.training is False
assert all(
    parameter.requires_grad is False
    for parameter in model.parameters()
)

print("CELL 5 PASS — SCORING AND ANALYSIS CONTRACT FROZEN")
print("=" * 72)
print("Run directory:", RUN_DIR)
print("Dataset role: development only")
print("Model loaded: True")
print("Tokenizer loaded: True")
print("Experimental forward passes executed: 0")

print("\nFROZEN SCORING")
print("-" * 72)
print("Candidate token IDs:", EXPECTED_LABEL_TOKEN_IDS)
print("Decision position: final input position")
print("Primary margin: Commit logit - Explore logit")
print("Exact tie rule: EXPLORE")
print("Full-vocabulary probabilities: float32 logsumexp")
print("Valid-choice mass: P(Explore) + P(Commit)")
print("Top-k vocabulary audit:", TOP_K_VOCAB_AUDIT)
print("Inference batch size:", INFERENCE_BATCH_SIZE)
print("Planned preflight model invocations:", NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS)
print("Planned baseline model invocations:", PLANNED_RECORD_COUNT)
print("Baseline currently authorized: False")

print("\nFROZEN ANALYSIS")
print("-" * 72)
print("Independent statistical unit: task family")
print("Independent families:", PLANNED_FAMILY_COUNT)
print("Paired semantic contrasts:", PLANNED_SEMANTIC_CONTRAST_COUNT)
print("Surface-consistency groups:", PLANNED_STATE_SURFACE_GROUP_COUNT)
print("Cluster-bootstrap replicates:", BOOTSTRAP_REPLICATES)
print("Cluster-bootstrap seed:", BOOTSTRAP_SEED)
print("Primary effect: mean of 20 family mean semantic-margin shifts")
print("Any failed row marks the baseline run INCOMPLETE")

print("\nARTIFACT HASHES")
print("-" * 72)
print(
    "Numerical preflight contract canonical-JSON SHA-256:",
    NUMERICAL_PREFLIGHT_CONTRACT_SHA256,
)
print(
    "Scoring/analysis contract canonical-JSON SHA-256:",
    SCORING_ANALYSIS_CONTRACT_SHA256,
)
print(
    "Baseline result schema canonical-JSON SHA-256:",
    BASELINE_RESULT_SCHEMA_SHA256,
)
print(
    "Scoring/analysis audit canonical-JSON SHA-256:",
    SCORING_ANALYSIS_AUDIT_SHA256,
)
print(
    "Scoring/analysis manifest canonical-JSON SHA-256:",
    SCORING_ANALYSIS_MANIFEST_SHA256,
)

print("\nSAVED")
print("-" * 72)
for artifact_path in [
    NUMERICAL_PREFLIGHT_CONTRACT_PATH,
    SCORING_ANALYSIS_CONTRACT_PATH,
    BASELINE_RESULT_SCHEMA_PATH,
    SCORING_ANALYSIS_AUDIT_PATH,
    SCORING_ANALYSIS_MANIFEST_PATH,
]:
    print(
        artifact_path,
        "—",
        artifact_actions[artifact_path.name],
    )

print("\nNEXT ALLOWED ACTION")
print("-" * 72)
print(
    "Cell 5A: execute exactly one non-benchmark numerical preflight; "
    "Cell 6 remains prohibited until the frozen preflight result "
    "reports PASS."
)


# ============================================================
# SL — Phase 2B-R: Evidence-Format Robustness
# Cell 5A: Execute and freeze exactly one non-benchmark
#          FP32 numerical-stability preflight
#
# IMPORTANT SCIENTIFIC BOUNDARY
# ------------------------------------------------------------
# - Uses the fixed non-benchmark prompt frozen by Cell 5.
# - Executes exactly ONE model invocation.
# - Executes ZERO benchmark-record invocations.
# - Performs no generation, hooks, activation capture, steering,
#   training, or aggregate benchmark analysis.
# - Cell 6 is authorized only if the frozen result is PASS.
# ============================================================

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import os
import time
import traceback

import torch


# ------------------------------------------------------------
# 1. Verify required Cells 1–5 state
# ------------------------------------------------------------

required_names = [
    "RUN_ID",
    "RUN_DIR",
    "MODEL_ID",
    "INITIAL_CONTRACT_PATH",
    "MATERIALIZED_MESSAGES_PATH",
    "MODEL_TOKENIZER_CONTRACT_PATH",
    "MODEL_TOKENIZER_AUDIT_PATH",
    "MODEL_TOKENIZER_MANIFEST_PATH",
    "MODEL_DTYPE_CORRECTION_PATH",
    "MODEL_DTYPE_CORRECTION_SHA256",
    "NUMERICAL_PREFLIGHT_CONTRACT_PATH",
    "NUMERICAL_PREFLIGHT_CONTRACT_SHA256",
    "EXPECTED_NUMERICAL_PREFLIGHT_CONTRACT_SHA256",
    "SCORING_ANALYSIS_CONTRACT_PATH",
    "SCORING_ANALYSIS_CONTRACT_SHA256",
    "BASELINE_RESULT_SCHEMA_PATH",
    "BASELINE_RESULT_SCHEMA_SHA256",
    "SCORING_ANALYSIS_AUDIT_PATH",
    "SCORING_ANALYSIS_AUDIT_SHA256",
    "SCORING_ANALYSIS_MANIFEST_PATH",
    "SCORING_ANALYSIS_MANIFEST_SHA256",
    "NUMERICAL_PREFLIGHT_CONTRACT_VERSION",
    "NUMERICAL_PREFLIGHT_MESSAGES",
    "NUMERICAL_PREFLIGHT_MESSAGES_SHA256",
    "NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS",
    "RESOLVED_MODEL_REVISION",
    "CHAT_TEMPLATE_SHA256",
    "GENERATION_PROMPT_SUFFIX",
    "EXPECTED_LABEL_TOKEN_IDS",
    "MODEL_DTYPE",
    "MODEL_DTYPE_NAME",
    "MODEL_DEVICE",
    "ATTENTION_IMPLEMENTATION",
    "model",
    "tokenizer",
    "canonical_json_sha256",
    "freeze_json_artifact",
    "EXPERIMENTAL_FORWARD_PASSES_EXECUTED",
]

missing_names = [
    name
    for name in required_names
    if name not in globals()
]

assert not missing_names, (
    "Required recovery state from Cells 1–5 is missing. "
    f"Missing names: {missing_names}"
)

assert isinstance(RUN_DIR, Path)
assert RUN_DIR.exists() and RUN_DIR.is_dir()
assert RUN_DIR.name == RUN_ID

assert NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS == 1
assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0

assert MODEL_DTYPE == torch.float32
assert MODEL_DTYPE_NAME == "float32"
assert str(MODEL_DEVICE) == "cuda:0"
assert ATTENTION_IMPLEMENTATION == "eager"

assert tuple(EXPECTED_LABEL_TOKEN_IDS) == (
    "Explore",
    "Commit",
)
assert EXPECTED_LABEL_TOKEN_IDS == {
    "Explore": 51261,
    "Commit": 33441,
}

assert model.training is False
assert all(
    parameter.requires_grad is False
    for parameter in model.parameters()
)

parameter_dtypes = sorted({
    str(parameter.dtype)
    for parameter in model.parameters()
})
parameter_devices = sorted({
    str(parameter.device)
    for parameter in model.parameters()
})

assert parameter_dtypes == ["torch.float32"], parameter_dtypes
assert parameter_devices == ["cuda:0"], parameter_devices

assert model.config.model_type == "qwen2"
assert int(model.config.num_hidden_layers) == 28
assert int(model.config.hidden_size) == 1536
assert int(model.config.vocab_size) == 151936
assert int(model.config.max_position_embeddings) == 32768
assert tokenizer.chat_template


# ------------------------------------------------------------
# 2. Reopen and verify every relevant frozen artifact
# ------------------------------------------------------------

required_paths = [
    INITIAL_CONTRACT_PATH,
    MATERIALIZED_MESSAGES_PATH,
    MODEL_TOKENIZER_CONTRACT_PATH,
    MODEL_TOKENIZER_AUDIT_PATH,
    MODEL_TOKENIZER_MANIFEST_PATH,
    MODEL_DTYPE_CORRECTION_PATH,
    NUMERICAL_PREFLIGHT_CONTRACT_PATH,
    SCORING_ANALYSIS_CONTRACT_PATH,
    BASELINE_RESULT_SCHEMA_PATH,
    SCORING_ANALYSIS_AUDIT_PATH,
    SCORING_ANALYSIS_MANIFEST_PATH,
]

for path in required_paths:
    assert path.exists() and path.is_file(), path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


initial_contract_on_disk = load_json(INITIAL_CONTRACT_PATH)
benchmark_messages_on_disk = load_json(MATERIALIZED_MESSAGES_PATH)
model_tokenizer_contract_on_disk = load_json(
    MODEL_TOKENIZER_CONTRACT_PATH
)
model_tokenizer_audit_on_disk = load_json(
    MODEL_TOKENIZER_AUDIT_PATH
)
model_tokenizer_manifest_on_disk = load_json(
    MODEL_TOKENIZER_MANIFEST_PATH
)
model_dtype_correction_on_disk = load_json(
    MODEL_DTYPE_CORRECTION_PATH
)
preflight_contract_on_disk = load_json(
    NUMERICAL_PREFLIGHT_CONTRACT_PATH
)
scoring_contract_on_disk = load_json(
    SCORING_ANALYSIS_CONTRACT_PATH
)
baseline_schema_on_disk = load_json(
    BASELINE_RESULT_SCHEMA_PATH
)
scoring_audit_on_disk = load_json(
    SCORING_ANALYSIS_AUDIT_PATH
)
scoring_manifest_on_disk = load_json(
    SCORING_ANALYSIS_MANIFEST_PATH
)

assert initial_contract_on_disk["run_id"] == RUN_ID
assert model_tokenizer_contract_on_disk["run_id"] == RUN_ID
assert model_tokenizer_audit_on_disk["run_id"] == RUN_ID
assert model_tokenizer_manifest_on_disk["run_id"] == RUN_ID
assert model_dtype_correction_on_disk["run_id"] == RUN_ID
assert scoring_audit_on_disk["run_id"] == RUN_ID
assert scoring_manifest_on_disk["run_id"] == RUN_ID

assert canonical_json_sha256(
    model_dtype_correction_on_disk
) == MODEL_DTYPE_CORRECTION_SHA256

assert canonical_json_sha256(
    preflight_contract_on_disk
) == (
    NUMERICAL_PREFLIGHT_CONTRACT_SHA256
) == EXPECTED_NUMERICAL_PREFLIGHT_CONTRACT_SHA256

assert canonical_json_sha256(
    scoring_contract_on_disk
) == SCORING_ANALYSIS_CONTRACT_SHA256

assert canonical_json_sha256(
    baseline_schema_on_disk
) == BASELINE_RESULT_SCHEMA_SHA256

assert canonical_json_sha256(
    scoring_audit_on_disk
) == SCORING_ANALYSIS_AUDIT_SHA256

assert canonical_json_sha256(
    scoring_manifest_on_disk
) == SCORING_ANALYSIS_MANIFEST_SHA256

assert (
    preflight_contract_on_disk["contract_version"]
    == NUMERICAL_PREFLIGHT_CONTRACT_VERSION
)
assert (
    preflight_contract_on_disk["prompt_contract"]["messages"]
    == NUMERICAL_PREFLIGHT_MESSAGES
)
assert (
    preflight_contract_on_disk["prompt_contract"][
        "messages_sha256"
    ]
    == NUMERICAL_PREFLIGHT_MESSAGES_SHA256
)
assert (
    preflight_contract_on_disk["prompt_contract"][
        "uses_benchmark_record"
    ]
    is False
)
assert (
    preflight_contract_on_disk["execution_contract"][
        "model_invocations"
    ]
    == 1
)
assert (
    preflight_contract_on_disk["frozen_identity"][
        "model_dtype"
    ]
    == "float32"
)
assert (
    preflight_contract_on_disk["frozen_identity"][
        "resolved_model_revision"
    ]
    == RESOLVED_MODEL_REVISION
)
assert (
    preflight_contract_on_disk["frozen_identity"][
        "chat_template_sha256"
    ]
    == CHAT_TEMPLATE_SHA256
)
assert (
    preflight_contract_on_disk["frozen_identity"][
        "candidate_token_ids"
    ]
    == EXPECTED_LABEL_TOKEN_IDS
)
assert scoring_audit_on_disk["status"] == "PASS"
assert scoring_manifest_on_disk["baseline_authorized"] is False

assert (
    initial_contract_on_disk["recovery_numerical_plan"][
        "mandatory_preflight_before_baseline"
    ]
    is True
)
assert (
    initial_contract_on_disk["recovery_numerical_plan"][
        "revised_model_dtype"
    ]
    == "float32"
)
assert (
    model_dtype_correction_on_disk[
        "canonical_dtype_for_later_cells"
    ]
    == "float32"
)
assert (
    model_dtype_correction_on_disk[
        "scientific_boundary"
    ]["model_forward_passes_before_correction"]
    == 0
)


# ------------------------------------------------------------
# 3. Verify no hooks and no outcome-producing artifacts exist
# ------------------------------------------------------------

hook_counts = {
    "forward_pre_hooks": sum(
        len(module._forward_pre_hooks)
        for module in model.modules()
    ),
    "forward_hooks": sum(
        len(module._forward_hooks)
        for module in model.modules()
    ),
    "backward_hooks": sum(
        len(module._backward_hooks)
        for module in model.modules()
    ),
}

assert hook_counts == {
    "forward_pre_hooks": 0,
    "forward_hooks": 0,
    "backward_hooks": 0,
}, hook_counts

PREFLIGHT_RESULT_PATH = (
    RUN_DIR / "phase2b_r_numerical_preflight_result.json"
)
PREFLIGHT_MANIFEST_PATH = (
    RUN_DIR / "phase2b_r_numerical_preflight_manifest.json"
)
PREFLIGHT_INPROGRESS_PATH = (
    RUN_DIR / ".phase2b_r_numerical_preflight.inprogress.json"
)

baseline_artifact_names = [
    "phase2b_r_baseline_rows.jsonl",
    "phase2b_r_baseline_rows.json",
    "phase2b_r_baseline_execution_summary.json",
    "phase2b_r_baseline_manifest.json",
    "phase2b_r_analysis_summary.json",
    "phase2b_r_analysis_manifest.json",
]

existing_baseline_artifacts = [
    str(RUN_DIR / name)
    for name in baseline_artifact_names
    if (RUN_DIR / name).exists()
]

assert not existing_baseline_artifacts, (
    "A baseline or analysis artifact already exists. Cell 5A cannot "
    f"run after baseline execution. Found: {existing_baseline_artifacts}"
)

assert not PREFLIGHT_INPROGRESS_PATH.exists(), (
    "An in-progress preflight marker exists. A model invocation may "
    "already have been attempted. Do not delete the marker or rerun "
    "Cell 5A; audit the interrupted execution instead."
)

preflight_artifact_presence = {
    "result": PREFLIGHT_RESULT_PATH.exists(),
    "manifest": PREFLIGHT_MANIFEST_PATH.exists(),
}

assert len(set(preflight_artifact_presence.values())) == 1, (
    "Only one finalized preflight artifact exists. Do not rerun; "
    f"audit the partial state: {preflight_artifact_presence}"
)


# ------------------------------------------------------------
# 4. Idempotent verification path
#
# If both finalized artifacts already exist, verify them without
# executing another model invocation.
# ------------------------------------------------------------

if all(preflight_artifact_presence.values()):
    numerical_preflight_result = load_json(
        PREFLIGHT_RESULT_PATH
    )
    numerical_preflight_manifest = load_json(
        PREFLIGHT_MANIFEST_PATH
    )

    assert numerical_preflight_result["run_id"] == RUN_ID
    assert numerical_preflight_manifest["run_id"] == RUN_ID
    assert (
        numerical_preflight_result[
            "numerical_preflight_contract_sha256"
        ]
        == NUMERICAL_PREFLIGHT_CONTRACT_SHA256
    )
    assert (
        numerical_preflight_manifest[
            "numerical_preflight_contract_sha256"
        ]
        == NUMERICAL_PREFLIGHT_CONTRACT_SHA256
    )
    assert (
        numerical_preflight_manifest[
            "result_sha256"
        ]
        == canonical_json_sha256(
            numerical_preflight_result
        )
    )
    assert (
        numerical_preflight_result["status"]
        == numerical_preflight_manifest["status"]
    )
    assert (
        numerical_preflight_result["baseline_authorized"]
        == numerical_preflight_manifest["baseline_authorized"]
    )
    assert (
        numerical_preflight_result["execution"][
            "model_invocations_attempted"
        ]
        == 1
    )

    NUMERICAL_PREFLIGHT_RESULT_SHA256 = (
        canonical_json_sha256(
            numerical_preflight_result
        )
    )
    NUMERICAL_PREFLIGHT_MANIFEST_SHA256 = (
        canonical_json_sha256(
            numerical_preflight_manifest
        )
    )
    NUMERICAL_PREFLIGHT_STATUS = (
        numerical_preflight_result["status"]
    )
    NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS_ATTEMPTED = 1
    NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS_COMPLETED = int(
        numerical_preflight_result["execution"][
            "model_invocation_completed"
        ]
    )
    BASELINE_FORWARD_PASSES_EXECUTED = 0

    # The model invocation was already accounted for by the frozen result.
    EXPERIMENTAL_FORWARD_PASSES_EXECUTED = 1

    print(
        "CELL 5A VERIFIED — EXISTING NUMERICAL PREFLIGHT "
        f"{NUMERICAL_PREFLIGHT_STATUS}"
    )
    print("=" * 72)
    print("Run directory:", RUN_DIR)
    print("New model invocations executed by this rerun: 0")
    print(
        "Preflight model invocations recorded:",
        NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS_ATTEMPTED,
    )
    print(
        "Baseline authorized:",
        numerical_preflight_result["baseline_authorized"],
    )
    print(
        "Result canonical-JSON SHA-256:",
        NUMERICAL_PREFLIGHT_RESULT_SHA256,
    )
    print(
        "Manifest canonical-JSON SHA-256:",
        NUMERICAL_PREFLIGHT_MANIFEST_SHA256,
    )

    if NUMERICAL_PREFLIGHT_STATUS != "PASS":
        raise RuntimeError(
            "The existing numerical preflight is not PASS. "
            "Cell 6 remains prohibited."
        )

else:
    # --------------------------------------------------------
    # 5. Materialize and audit the frozen non-benchmark prompt
    # --------------------------------------------------------

    assert isinstance(NUMERICAL_PREFLIGHT_MESSAGES, list)
    assert len(NUMERICAL_PREFLIGHT_MESSAGES) == 2
    assert [
        message["role"]
        for message in NUMERICAL_PREFLIGHT_MESSAGES
    ] == ["system", "user"]

    assert canonical_json_sha256(
        NUMERICAL_PREFLIGHT_MESSAGES
    ) == NUMERICAL_PREFLIGHT_MESSAGES_SHA256

    benchmark_message_hashes = {
        row["messages_sha256"]
        for row in benchmark_messages_on_disk
    }

    assert (
        NUMERICAL_PREFLIGHT_MESSAGES_SHA256
        not in benchmark_message_hashes
    ), (
        "The preflight message sequence collides with a frozen "
        "benchmark record."
    )

    formatted_without_generation_prompt = (
        tokenizer.apply_chat_template(
            NUMERICAL_PREFLIGHT_MESSAGES,
            tokenize=False,
            add_generation_prompt=False,
        )
    )
    formatted_prefix = tokenizer.apply_chat_template(
        NUMERICAL_PREFLIGHT_MESSAGES,
        tokenize=False,
        add_generation_prompt=True,
    )

    assert isinstance(formatted_without_generation_prompt, str)
    assert isinstance(formatted_prefix, str)
    assert formatted_prefix.startswith(
        formatted_without_generation_prompt
    )

    observed_generation_prompt_suffix = formatted_prefix[
        len(formatted_without_generation_prompt):
    ]

    assert (
        observed_generation_prompt_suffix
        == GENERATION_PROMPT_SUFFIX
        == "<|im_start|>assistant\n"
    )

    direct_encoding = tokenizer.apply_chat_template(
        NUMERICAL_PREFLIGHT_MESSAGES,
        tokenize=True,
        add_generation_prompt=True,
        padding=False,
        truncation=False,
        return_dict=True,
        return_attention_mask=True,
    )

    direct_input_ids = direct_encoding["input_ids"]
    direct_attention_mask = direct_encoding["attention_mask"]

    if isinstance(direct_input_ids, torch.Tensor):
        direct_input_ids = direct_input_ids.detach().cpu().tolist()
    if isinstance(direct_attention_mask, torch.Tensor):
        direct_attention_mask = (
            direct_attention_mask.detach().cpu().tolist()
        )

    # Normalize possible [1, sequence] output to [sequence].
    if (
        isinstance(direct_input_ids, list)
        and len(direct_input_ids) == 1
        and isinstance(direct_input_ids[0], list)
    ):
        direct_input_ids = direct_input_ids[0]

    if (
        isinstance(direct_attention_mask, list)
        and len(direct_attention_mask) == 1
        and isinstance(direct_attention_mask[0], list)
    ):
        direct_attention_mask = direct_attention_mask[0]

    retokenized = tokenizer(
        formatted_prefix,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_attention_mask=True,
    )

    retokenized_input_ids = retokenized["input_ids"]
    retokenized_attention_mask = retokenized["attention_mask"]

    assert direct_input_ids == retokenized_input_ids
    assert direct_attention_mask == retokenized_attention_mask
    assert direct_input_ids
    assert len(direct_input_ids) == len(direct_attention_mask)
    assert direct_attention_mask == [1] * len(direct_input_ids)
    assert min(direct_input_ids) >= 0
    assert max(direct_input_ids) < int(model.config.vocab_size)
    assert (
        len(direct_input_ids)
        < int(model.config.max_position_embeddings)
    )

    preflight_token_sequence_sha256 = canonical_json_sha256(
        direct_input_ids
    )

    benchmark_token_sequence_hashes = {
        row["token_sequence_sha256"]
        for row in globals()["tokenized_input_records"]
    }

    assert (
        preflight_token_sequence_sha256
        not in benchmark_token_sequence_hashes
    ), (
        "The preflight token sequence collides with a frozen "
        "benchmark input."
    )

    formatted_prefix_sha256 = hashlib.sha256(
        formatted_prefix.encode("utf-8")
    ).hexdigest()

    benchmark_prefix_hashes = {
        row["formatted_prefix_sha256"]
        for row in globals()["tokenized_input_records"]
    }

    assert (
        formatted_prefix_sha256
        not in benchmark_prefix_hashes
    ), (
        "The preflight formatted prefix collides with a frozen "
        "benchmark input."
    )

    # Reconfirm contextual candidate IDs at this exact assistant site.
    contextual_candidate_ids = {}

    for label, expected_token_id in (
        EXPECTED_LABEL_TOKEN_IDS.items()
    ):
        combined_ids = tokenizer(
            formatted_prefix + label,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )["input_ids"]

        assert combined_ids[:len(direct_input_ids)] == (
            direct_input_ids
        )
        continuation_ids = combined_ids[len(direct_input_ids):]
        assert continuation_ids == [expected_token_id], {
            "label": label,
            "expected": [expected_token_id],
            "observed": continuation_ids,
        }
        contextual_candidate_ids[label] = continuation_ids[0]

    assert contextual_candidate_ids == EXPECTED_LABEL_TOKEN_IDS

    input_ids = torch.tensor(
        [direct_input_ids],
        dtype=torch.long,
        device=MODEL_DEVICE,
    )
    attention_mask = torch.tensor(
        [direct_attention_mask],
        dtype=torch.long,
        device=MODEL_DEVICE,
    )

    assert tuple(input_ids.shape) == (
        1,
        len(direct_input_ids),
    )
    assert tuple(attention_mask.shape) == tuple(input_ids.shape)
    assert str(input_ids.device) == "cuda:0"
    assert str(attention_mask.device) == "cuda:0"

    # --------------------------------------------------------
    # 6. Create durable pre-call evidence
    # --------------------------------------------------------

    preflight_started_at_utc = datetime.now(
        timezone.utc
    ).isoformat()

    inprogress_marker = {
        "run_id": RUN_ID,
        "phase": "Phase 2B-R — evidence-format robustness",
        "artifact_type": "numerical_preflight_inprogress_marker",
        "started_at_utc": preflight_started_at_utc,
        "numerical_preflight_contract_sha256": (
            NUMERICAL_PREFLIGHT_CONTRACT_SHA256
        ),
        "messages_sha256": (
            NUMERICAL_PREFLIGHT_MESSAGES_SHA256
        ),
        "formatted_prefix_sha256": formatted_prefix_sha256,
        "token_sequence_sha256": (
            preflight_token_sequence_sha256
        ),
        "planned_model_invocations": 1,
        "model_invocations_attempted_before_marker": 0,
        "benchmark_records_used": 0,
        "warning": (
            "If this marker remains after interruption, do not delete "
            "it and do not rerun Cell 5A. A model invocation may "
            "already have occurred."
        ),
    }

    temporary_marker_path = PREFLIGHT_INPROGRESS_PATH.with_name(
        PREFLIGHT_INPROGRESS_PATH.name + ".tmp"
    )
    temporary_marker_path.write_text(
        json.dumps(
            inprogress_marker,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    os.replace(
        temporary_marker_path,
        PREFLIGHT_INPROGRESS_PATH,
    )

    assert PREFLIGHT_INPROGRESS_PATH.exists()

    # --------------------------------------------------------
    # 7. Execute exactly one model invocation
    # --------------------------------------------------------

    class NumericalPreflightValidationError(RuntimeError):
        pass

    preflight_status = "FAIL"
    baseline_authorized = False

    model_invocations_attempted = 0
    model_invocation_completed = False
    latency_seconds = None

    output_audit = {
        "logits_tensor_exists": False,
        "logits_rank": None,
        "logits_shape": None,
        "logits_dtype": None,
        "batch_dimension": None,
        "sequence_dimension": None,
        "vocabulary_dimension": None,
        "decision_position": len(direct_input_ids) - 1,
        "final_position_vector_dtype": None,
        "final_position_vocabulary_size": None,
        "finite_logit_count": None,
        "nan_count": None,
        "positive_infinity_count": None,
        "negative_infinity_count": None,
        "all_final_position_logits_finite": False,
        "finite_minimum": None,
        "finite_maximum": None,
        "finite_mean": None,
        "finite_population_std": None,
        "float32_logsumexp": None,
        "float32_logsumexp_finite": False,
        "explore_token_id": EXPECTED_LABEL_TOKEN_IDS[
            "Explore"
        ],
        "commit_token_id": EXPECTED_LABEL_TOKEN_IDS[
            "Commit"
        ],
        "explore_logit": None,
        "commit_logit": None,
        "explore_logit_finite": False,
        "commit_logit_finite": False,
        "candidate_margin_commit_minus_explore": None,
        "candidate_margin_finite": False,
    }

    error_type = None
    error_message = None
    error_traceback = None

    outputs = None
    logits = None
    final_logits = None

    try:
        torch.cuda.synchronize(MODEL_DEVICE)

        model_invocations_attempted += 1
        EXPERIMENTAL_FORWARD_PASSES_EXECUTED += 1

        invocation_start = time.perf_counter()

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            )

        torch.cuda.synchronize(MODEL_DEVICE)
        latency_seconds = (
            time.perf_counter() - invocation_start
        )
        model_invocation_completed = True

        if outputs is None or not hasattr(outputs, "logits"):
            raise NumericalPreflightValidationError(
                "Model output does not expose a logits tensor."
            )

        logits = outputs.logits
        output_audit["logits_tensor_exists"] = (
            isinstance(logits, torch.Tensor)
        )

        if not isinstance(logits, torch.Tensor):
            raise NumericalPreflightValidationError(
                "Model output logits is not a torch.Tensor."
            )

        output_audit["logits_rank"] = int(logits.ndim)
        output_audit["logits_shape"] = [
            int(value)
            for value in logits.shape
        ]
        output_audit["logits_dtype"] = str(logits.dtype)

        if logits.ndim != 3:
            raise NumericalPreflightValidationError(
                f"Expected rank-3 logits, observed rank {logits.ndim}."
            )

        batch_dimension = int(logits.shape[0])
        sequence_dimension = int(logits.shape[1])
        vocabulary_dimension = int(logits.shape[2])

        output_audit["batch_dimension"] = batch_dimension
        output_audit["sequence_dimension"] = sequence_dimension
        output_audit["vocabulary_dimension"] = vocabulary_dimension

        expected_input_length = len(direct_input_ids)
        expected_vocabulary_size = int(model.config.vocab_size)

        if batch_dimension != 1:
            raise NumericalPreflightValidationError(
                "Logits batch dimension is not 1."
            )

        if sequence_dimension != expected_input_length:
            raise NumericalPreflightValidationError(
                "Logits sequence dimension does not match the "
                "preflight input length."
            )

        if vocabulary_dimension != expected_vocabulary_size:
            raise NumericalPreflightValidationError(
                "Logits vocabulary dimension does not match "
                "model.config.vocab_size."
            )

        decision_position = expected_input_length - 1
        final_logits = logits[
            0,
            decision_position,
            :,
        ].detach().to(dtype=torch.float32)

        output_audit["final_position_vector_dtype"] = str(
            final_logits.dtype
        )
        output_audit[
            "final_position_vocabulary_size"
        ] = int(final_logits.numel())

        finite_mask = torch.isfinite(final_logits)
        nan_mask = torch.isnan(final_logits)
        positive_infinity_mask = torch.isposinf(final_logits)
        negative_infinity_mask = torch.isneginf(final_logits)

        finite_logit_count = int(
            finite_mask.sum().item()
        )
        nan_count = int(nan_mask.sum().item())
        positive_infinity_count = int(
            positive_infinity_mask.sum().item()
        )
        negative_infinity_count = int(
            negative_infinity_mask.sum().item()
        )

        output_audit["finite_logit_count"] = (
            finite_logit_count
        )
        output_audit["nan_count"] = nan_count
        output_audit[
            "positive_infinity_count"
        ] = positive_infinity_count
        output_audit[
            "negative_infinity_count"
        ] = negative_infinity_count

        all_final_logits_finite = bool(
            finite_logit_count == expected_vocabulary_size
            and nan_count == 0
            and positive_infinity_count == 0
            and negative_infinity_count == 0
        )

        output_audit[
            "all_final_position_logits_finite"
        ] = all_final_logits_finite

        explore_token_id = EXPECTED_LABEL_TOKEN_IDS[
            "Explore"
        ]
        commit_token_id = EXPECTED_LABEL_TOKEN_IDS[
            "Commit"
        ]

        explore_tensor = final_logits[explore_token_id]
        commit_tensor = final_logits[commit_token_id]

        explore_logit_finite = bool(
            torch.isfinite(explore_tensor).item()
        )
        commit_logit_finite = bool(
            torch.isfinite(commit_tensor).item()
        )

        output_audit[
            "explore_logit_finite"
        ] = explore_logit_finite
        output_audit[
            "commit_logit_finite"
        ] = commit_logit_finite

        if explore_logit_finite:
            output_audit["explore_logit"] = float(
                explore_tensor.item()
            )

        if commit_logit_finite:
            output_audit["commit_logit"] = float(
                commit_tensor.item()
            )

        if explore_logit_finite and commit_logit_finite:
            candidate_margin = (
                commit_tensor - explore_tensor
            )
            candidate_margin_finite = bool(
                torch.isfinite(candidate_margin).item()
            )
            output_audit[
                "candidate_margin_finite"
            ] = candidate_margin_finite

            if candidate_margin_finite:
                output_audit[
                    "candidate_margin_commit_minus_explore"
                ] = float(candidate_margin.item())

        if all_final_logits_finite:
            # Use float64 for descriptive moments so the audit itself
            # does not introduce avoidable FP32 reduction overflow.
            final_logits_cpu64 = (
                final_logits
                .to(dtype=torch.float64, device="cpu")
            )

            finite_minimum = float(
                final_logits_cpu64.min().item()
            )
            finite_maximum = float(
                final_logits_cpu64.max().item()
            )
            finite_mean = float(
                final_logits_cpu64.mean().item()
            )
            finite_population_std = float(
                final_logits_cpu64.std(
                    unbiased=False
                ).item()
            )

            for metric_name, metric_value in {
                "finite_minimum": finite_minimum,
                "finite_maximum": finite_maximum,
                "finite_mean": finite_mean,
                "finite_population_std": (
                    finite_population_std
                ),
            }.items():
                if not math.isfinite(metric_value):
                    raise NumericalPreflightValidationError(
                        f"{metric_name} is non-finite."
                    )
                output_audit[metric_name] = metric_value

            float32_logsumexp_tensor = torch.logsumexp(
                final_logits,
                dim=0,
            )
            float32_logsumexp_finite = bool(
                torch.isfinite(
                    float32_logsumexp_tensor
                ).item()
            )
            output_audit[
                "float32_logsumexp_finite"
            ] = float32_logsumexp_finite

            if float32_logsumexp_finite:
                output_audit[
                    "float32_logsumexp"
                ] = float(
                    float32_logsumexp_tensor.item()
                )

        pass_checks = {
            "model_invocations_attempted_equals_one": (
                model_invocations_attempted == 1
            ),
            "model_invocation_completed": (
                model_invocation_completed is True
            ),
            "logits_rank_equals_three": (
                output_audit["logits_rank"] == 3
            ),
            "batch_dimension_equals_one": (
                output_audit["batch_dimension"] == 1
            ),
            "sequence_dimension_matches_input_length": (
                output_audit["sequence_dimension"]
                == len(direct_input_ids)
            ),
            "vocabulary_dimension_matches_model_config": (
                output_audit["vocabulary_dimension"]
                == int(model.config.vocab_size)
            ),
            "finite_count_equals_vocabulary_size": (
                output_audit["finite_logit_count"]
                == int(model.config.vocab_size)
            ),
            "nan_count_equals_zero": (
                output_audit["nan_count"] == 0
            ),
            "positive_infinity_count_equals_zero": (
                output_audit[
                    "positive_infinity_count"
                ]
                == 0
            ),
            "negative_infinity_count_equals_zero": (
                output_audit[
                    "negative_infinity_count"
                ]
                == 0
            ),
            "all_final_position_logits_finite": (
                output_audit[
                    "all_final_position_logits_finite"
                ]
                is True
            ),
            "explore_candidate_logit_finite": (
                output_audit[
                    "explore_logit_finite"
                ]
                is True
            ),
            "commit_candidate_logit_finite": (
                output_audit[
                    "commit_logit_finite"
                ]
                is True
            ),
            "candidate_margin_finite": (
                output_audit[
                    "candidate_margin_finite"
                ]
                is True
            ),
            "minimum_finite": (
                output_audit["finite_minimum"]
                is not None
                and math.isfinite(
                    output_audit["finite_minimum"]
                )
            ),
            "maximum_finite": (
                output_audit["finite_maximum"]
                is not None
                and math.isfinite(
                    output_audit["finite_maximum"]
                )
            ),
            "mean_finite": (
                output_audit["finite_mean"]
                is not None
                and math.isfinite(
                    output_audit["finite_mean"]
                )
            ),
            "population_std_finite": (
                output_audit["finite_population_std"]
                is not None
                and math.isfinite(
                    output_audit[
                        "finite_population_std"
                    ]
                )
            ),
            "float32_logsumexp_finite": (
                output_audit[
                    "float32_logsumexp_finite"
                ]
                is True
            ),
        }

        failed_pass_checks = [
            name
            for name, passed in pass_checks.items()
            if not passed
        ]

        if failed_pass_checks:
            raise NumericalPreflightValidationError(
                "Numerical preflight requirements failed: "
                f"{failed_pass_checks}"
            )

        preflight_status = "PASS"
        baseline_authorized = True

    except Exception as exc:
        preflight_status = "FAIL"
        baseline_authorized = False
        error_type = type(exc).__name__
        error_message = str(exc) or repr(exc)
        error_traceback = traceback.format_exc()

    finally:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(MODEL_DEVICE)
            except Exception:
                pass

    assert model_invocations_attempted == 1
    assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 1

    BASELINE_FORWARD_PASSES_EXECUTED = 0
    NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS_ATTEMPTED = 1
    NUMERICAL_PREFLIGHT_MODEL_INVOCATIONS_COMPLETED = int(
        model_invocation_completed
    )
    NUMERICAL_PREFLIGHT_STATUS = preflight_status

    preflight_finished_at_utc = datetime.now(
        timezone.utc
    ).isoformat()

    numerical_preflight_result = {
        "run_id": RUN_ID,
        "status": preflight_status,
        "phase": "Phase 2B-R — evidence-format robustness",
        "dataset_role": "development_only",
        "result_schema_version": (
            "phase2b-r-numerical-preflight-result-v1"
        ),
        "numerical_preflight_contract_version": (
            NUMERICAL_PREFLIGHT_CONTRACT_VERSION
        ),
        "numerical_preflight_contract_sha256": (
            NUMERICAL_PREFLIGHT_CONTRACT_SHA256
        ),
        "recovery_lineage": {
            "superseded_run_id": (
                initial_contract_on_disk[
                    "recovery_context"
                ]["superseded_run_id"]
            ),
            "superseded_error_type": (
                initial_contract_on_disk[
                    "recovery_context"
                ]["superseded_run_evidence"][
                    "error_type"
                ]
            ),
            "previous_model_dtype": "float16",
            "current_model_dtype": "float32",
            "dtype_correction_sha256": (
                MODEL_DTYPE_CORRECTION_SHA256
            ),
        },
        "model_identity": {
            "model_id": MODEL_ID,
            "resolved_model_revision": (
                RESOLVED_MODEL_REVISION
            ),
            "model_class": type(model).__name__,
            "tokenizer_class": type(tokenizer).__name__,
            "model_dtype": MODEL_DTYPE_NAME,
            "parameter_dtypes": parameter_dtypes,
            "model_device": str(MODEL_DEVICE),
            "parameter_devices": parameter_devices,
            "attention_implementation": (
                ATTENTION_IMPLEMENTATION
            ),
            "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "candidate_token_ids": (
                EXPECTED_LABEL_TOKEN_IDS
            ),
        },
        "prompt_identity": {
            "uses_benchmark_record": False,
            "benchmark_records_used": 0,
            "messages": NUMERICAL_PREFLIGHT_MESSAGES,
            "messages_sha256": (
                NUMERICAL_PREFLIGHT_MESSAGES_SHA256
            ),
            "formatted_prefix_sha256": (
                formatted_prefix_sha256
            ),
            "token_sequence_sha256": (
                preflight_token_sequence_sha256
            ),
            "input_length": len(direct_input_ids),
            "decision_position": (
                len(direct_input_ids) - 1
            ),
            "generation_prompt_suffix": (
                observed_generation_prompt_suffix
            ),
            "contextual_candidate_token_ids": (
                contextual_candidate_ids
            ),
            "collides_with_benchmark_message": False,
            "collides_with_benchmark_prefix": False,
            "collides_with_benchmark_token_sequence": False,
        },
        "execution": {
            "started_at_utc": preflight_started_at_utc,
            "finished_at_utc": preflight_finished_at_utc,
            "torch_context": "torch.inference_mode",
            "model_invocations_planned": 1,
            "model_invocations_attempted": (
                model_invocations_attempted
            ),
            "model_invocation_completed": (
                model_invocation_completed
            ),
            "latency_seconds": latency_seconds,
            "generation_executed": False,
            "sampling_executed": False,
            "hooks_used": False,
            "activation_capture_executed": False,
            "steering_executed": False,
            "training_executed": False,
            "benchmark_forward_passes_executed": 0,
            "total_diagnostic_forward_passes_executed": 1,
            "automatic_retries": 0,
        },
        "output_audit": output_audit,
        "baseline_authorized": baseline_authorized,
        "authorization_rule": (
            "Cell 6 is authorized only when status is PASS and "
            "baseline_authorized is true."
        ),
        "error_type": error_type,
        "error_message": error_message,
        "error_traceback": error_traceback,
    }

    # Reject NaN/Infinity anywhere in the JSON artifact.
    NUMERICAL_PREFLIGHT_RESULT_SHA256 = (
        canonical_json_sha256(
            numerical_preflight_result
        )
    )

    numerical_preflight_manifest = {
        "run_id": RUN_ID,
        "status": preflight_status,
        "phase": "Phase 2B-R — evidence-format robustness",
        "artifact_status": (
            "NUMERICAL_PREFLIGHT_PASSED"
            if preflight_status == "PASS"
            else "NUMERICAL_PREFLIGHT_FAILED"
        ),
        "dataset_role": "development_only",
        "numerical_preflight_contract_file": (
            NUMERICAL_PREFLIGHT_CONTRACT_PATH.name
        ),
        "numerical_preflight_contract_sha256": (
            NUMERICAL_PREFLIGHT_CONTRACT_SHA256
        ),
        "result_file": PREFLIGHT_RESULT_PATH.name,
        "result_sha256": (
            NUMERICAL_PREFLIGHT_RESULT_SHA256
        ),
        "model_id": MODEL_ID,
        "resolved_model_revision": (
            RESOLVED_MODEL_REVISION
        ),
        "model_dtype": MODEL_DTYPE_NAME,
        "model_device": str(MODEL_DEVICE),
        "model_invocations_attempted": 1,
        "model_invocations_completed": int(
            model_invocation_completed
        ),
        "benchmark_records_used": 0,
        "benchmark_forward_passes_executed": 0,
        "baseline_authorized": baseline_authorized,
        "next_allowed_action": (
            "Cell 6: execute the frozen 160-record baseline."
            if baseline_authorized
            else (
                "STOP: preserve the failed preflight artifacts; "
                "do not run Cell 6."
            )
        ),
        "prohibited_if_status_is_not_pass": [
            "Cell 6 baseline execution",
            "any benchmark model invocation",
            "benchmark outcome analysis",
        ],
    }

    NUMERICAL_PREFLIGHT_MANIFEST_SHA256 = (
        canonical_json_sha256(
            numerical_preflight_manifest
        )
    )

    # --------------------------------------------------------
    # 8. Freeze final preflight artifacts
    # --------------------------------------------------------

    result_action = freeze_json_artifact(
        PREFLIGHT_RESULT_PATH,
        numerical_preflight_result,
    )
    manifest_action = freeze_json_artifact(
        PREFLIGHT_MANIFEST_PATH,
        numerical_preflight_manifest,
    )

    assert canonical_json_sha256(load_json(
        PREFLIGHT_RESULT_PATH
    )) == NUMERICAL_PREFLIGHT_RESULT_SHA256

    assert canonical_json_sha256(load_json(
        PREFLIGHT_MANIFEST_PATH
    )) == NUMERICAL_PREFLIGHT_MANIFEST_SHA256

    # Finalized result + manifest now replace the internal marker.
    PREFLIGHT_INPROGRESS_PATH.unlink()
    assert not PREFLIGHT_INPROGRESS_PATH.exists()

    # Clear large temporary tensors without changing model state.
    del input_ids
    del attention_mask
    if final_logits is not None:
        del final_logits
    if logits is not None:
        del logits
    if outputs is not None:
        del outputs

    # --------------------------------------------------------
    # 9. Print complete checkpoint
    # --------------------------------------------------------

    print(
        f"CELL 5A {preflight_status} — "
        "NON-BENCHMARK NUMERICAL PREFLIGHT FROZEN"
    )
    print("=" * 72)
    print("Run directory:", RUN_DIR)
    print("Dataset role: development only")
    print("Model:", MODEL_ID)
    print("Resolved model revision:", RESOLVED_MODEL_REVISION)
    print("Model dtype:", MODEL_DTYPE_NAME)
    print("Model device:", MODEL_DEVICE)
    print("Benchmark records used: 0")
    print("Preflight model invocations attempted: 1")
    print(
        "Preflight model invocation completed:",
        model_invocation_completed,
    )
    print("Benchmark forward passes executed: 0")

    print("\nNUMERICAL OUTPUT AUDIT")
    print("-" * 72)
    print(
        "Logits shape:",
        output_audit["logits_shape"],
    )
    print(
        "Logits dtype:",
        output_audit["logits_dtype"],
    )
    print(
        "Final-position vocabulary size:",
        output_audit[
            "final_position_vocabulary_size"
        ],
    )
    print(
        "Finite logits:",
        output_audit["finite_logit_count"],
    )
    print("NaN logits:", output_audit["nan_count"])
    print(
        "Positive infinity logits:",
        output_audit["positive_infinity_count"],
    )
    print(
        "Negative infinity logits:",
        output_audit["negative_infinity_count"],
    )
    print(
        "All final-position logits finite:",
        output_audit[
            "all_final_position_logits_finite"
        ],
    )
    print(
        "Finite minimum:",
        output_audit["finite_minimum"],
    )
    print(
        "Finite maximum:",
        output_audit["finite_maximum"],
    )
    print(
        "Finite mean:",
        output_audit["finite_mean"],
    )
    print(
        "Finite population std:",
        output_audit["finite_population_std"],
    )
    print(
        "Float32 logsumexp finite:",
        output_audit[
            "float32_logsumexp_finite"
        ],
    )
    print(
        "Explore logit:",
        output_audit["explore_logit"],
    )
    print(
        "Commit logit:",
        output_audit["commit_logit"],
    )
    print(
        "Commit-minus-Explore margin:",
        output_audit[
            "candidate_margin_commit_minus_explore"
        ],
    )

    print("\nAUTHORIZATION")
    print("-" * 72)
    print("Preflight status:", preflight_status)
    print("Baseline authorized:", baseline_authorized)

    print("\nARTIFACT HASHES")
    print("-" * 72)
    print(
        "Preflight result canonical-JSON SHA-256:",
        NUMERICAL_PREFLIGHT_RESULT_SHA256,
    )
    print(
        "Preflight manifest canonical-JSON SHA-256:",
        NUMERICAL_PREFLIGHT_MANIFEST_SHA256,
    )

    print("\nSAVED")
    print("-" * 72)
    print(PREFLIGHT_RESULT_PATH, "—", result_action)
    print(PREFLIGHT_MANIFEST_PATH, "—", manifest_action)

    print("\nNEXT ALLOWED ACTION")
    print("-" * 72)
    print(numerical_preflight_manifest["next_allowed_action"])

    if preflight_status != "PASS":
        raise RuntimeError(
            "Numerical preflight failed and was frozen. "
            "Cell 6 remains prohibited. Review the output and "
            "frozen error fields."
        )


# # ============================================================
# # SL — Phase 2B-R: Evidence-Format Robustness
# # Cell 6: Execute and freeze the 160-record no-hook baseline
# #
# # Scientific boundary:
# # - exactly one independent model invocation per frozen input
# # - no generation, sampling, hooks, activation capture, steering, or training
# # - every planned input produces exactly one SUCCESS or ERROR row
# # - any ERROR makes the baseline run INCOMPLETE
# # - raw rows freeze before any aggregate outcome analysis
# # ============================================================

# from collections import Counter
# from datetime import datetime, timezone
# import gc
# import hashlib
# import json
# import math
# import os
# from pathlib import Path
# import time
# import traceback
# from typing import Any, Dict, List, Optional, Tuple

# import torch


# # ------------------------------------------------------------
# # 1. Re-establish and verify the frozen Cells 1–5 boundary
# # ------------------------------------------------------------

# required_prior_names = [
#     # Cell 1
#     "RUN_ID",
#     "RUN_DIR",
#     "MODEL_ID",
#     "ENVIRONMENT_PATH",
#     "INITIAL_CONTRACT_PATH",
#     "ENVIRONMENT_SHA256",
#     "INITIAL_CONTRACT_SHA256",
#     "canonical_json_sha256",
#     "freeze_json_artifact",
#     "distribution_version",

#     # Cell 2
#     "TASK_FAMILIES_PATH",
#     "FAMILY_AUDIT_PATH",
#     "FAMILY_MANIFEST_PATH",
#     "TASK_FAMILIES_SHA256",
#     "FAMILY_AUDIT_SHA256",
#     "FAMILY_MANIFEST_SHA256",
#     "EXPECTED_TASK_FAMILIES_SHA256",

#     # Cell 3
#     "PROMPT_CONTRACT_PATH",
#     "MATERIALIZED_MESSAGES_PATH",
#     "MESSAGE_AUDIT_PATH",
#     "MESSAGE_MANIFEST_PATH",
#     "PROMPT_CONTRACT_SHA256",
#     "MATERIALIZED_MESSAGES_SHA256",
#     "MESSAGE_AUDIT_SHA256",
#     "MESSAGE_MANIFEST_SHA256",
#     "EXPECTED_PROMPT_CONTRACT_SHA256",
#     "EXPECTED_MATERIALIZED_MESSAGES_SHA256",

#     # Cell 4
#     "MODEL_TOKENIZER_CONTRACT_PATH",
#     "MODEL_TOKENIZER_AUDIT_PATH",
#     "TOKENIZED_INPUTS_PATH",
#     "MODEL_TOKENIZER_MANIFEST_PATH",
#     "MODEL_TOKENIZER_CONTRACT_SHA256",
#     "MODEL_TOKENIZER_AUDIT_SHA256",
#     "TOKENIZED_INPUTS_SHA256",
#     "MODEL_TOKENIZER_MANIFEST_SHA256",
#     "RESOLVED_MODEL_REVISION",
#     "CHAT_TEMPLATE_SHA256",
#     "GENERATION_PROMPT_SUFFIX",
#     "CANDIDATE_LABELS",
#     "EXPECTED_LABEL_TOKEN_IDS",
#     "MODEL_DTYPE_NAME",
#     "MODEL_DEVICE",
#     "ATTENTION_IMPLEMENTATION",
#     "model",
#     "tokenizer",
#     "tokenized_input_records",
#     "EXPERIMENTAL_FORWARD_PASSES_EXECUTED",

#     # Cell 5
#     "SCORING_ANALYSIS_CONTRACT_PATH",
#     "BASELINE_RESULT_SCHEMA_PATH",
#     "SCORING_ANALYSIS_AUDIT_PATH",
#     "SCORING_ANALYSIS_MANIFEST_PATH",
#     "SCORING_ANALYSIS_CONTRACT_SHA256",
#     "BASELINE_RESULT_SCHEMA_SHA256",
#     "SCORING_ANALYSIS_AUDIT_SHA256",
#     "SCORING_ANALYSIS_MANIFEST_SHA256",
#     "EXPECTED_SCORING_ANALYSIS_CONTRACT_SHA256",
#     "EXPECTED_BASELINE_RESULT_SCHEMA_SHA256",
#     "SCORING_ANALYSIS_CONTRACT_VERSION",
#     "BASELINE_RESULT_SCHEMA_VERSION",
#     "BASELINE_EXECUTION_SUMMARY_SCHEMA_VERSION",
#     "PLANNED_RECORD_COUNT",
#     "INFERENCE_BATCH_SIZE",
#     "TOP_K_VOCAB_AUDIT",
#     "scoring_analysis_contract",
#     "baseline_result_schema",
# ]

# missing_prior_names = [
#     name for name in required_prior_names
#     if name not in globals()
# ]

# assert not missing_prior_names, (
#     "Cells 1–5 state is missing. Run the authoritative Cells 1 through 5 "
#     "exactly once, in order, before Cell 6. Missing: "
#     f"{missing_prior_names}"
# )

# assert isinstance(RUN_DIR, Path), type(RUN_DIR)
# assert RUN_DIR.exists() and RUN_DIR.is_dir(), RUN_DIR

# required_prior_paths = [
#     ENVIRONMENT_PATH,
#     INITIAL_CONTRACT_PATH,
#     TASK_FAMILIES_PATH,
#     FAMILY_AUDIT_PATH,
#     FAMILY_MANIFEST_PATH,
#     PROMPT_CONTRACT_PATH,
#     MATERIALIZED_MESSAGES_PATH,
#     MESSAGE_AUDIT_PATH,
#     MESSAGE_MANIFEST_PATH,
#     MODEL_TOKENIZER_CONTRACT_PATH,
#     MODEL_TOKENIZER_AUDIT_PATH,
#     TOKENIZED_INPUTS_PATH,
#     MODEL_TOKENIZER_MANIFEST_PATH,
#     SCORING_ANALYSIS_CONTRACT_PATH,
#     BASELINE_RESULT_SCHEMA_PATH,
#     SCORING_ANALYSIS_AUDIT_PATH,
#     SCORING_ANALYSIS_MANIFEST_PATH,
# ]

# for required_path in required_prior_paths:
#     assert required_path.exists() and required_path.is_file(), required_path


# def _load_json(path: Path) -> Any:
#     return json.loads(path.read_text(encoding="utf-8"))


# # Re-read all frozen upstream artifacts from disk. Notebook memory alone is
# # not accepted as provenance.
# environment_on_disk = _load_json(ENVIRONMENT_PATH)
# initial_contract_on_disk = _load_json(INITIAL_CONTRACT_PATH)
# task_families_on_disk = _load_json(TASK_FAMILIES_PATH)
# family_audit_on_disk = _load_json(FAMILY_AUDIT_PATH)
# family_manifest_on_disk = _load_json(FAMILY_MANIFEST_PATH)
# prompt_contract_on_disk = _load_json(PROMPT_CONTRACT_PATH)
# materialized_messages_on_disk = _load_json(MATERIALIZED_MESSAGES_PATH)
# message_audit_on_disk = _load_json(MESSAGE_AUDIT_PATH)
# message_manifest_on_disk = _load_json(MESSAGE_MANIFEST_PATH)
# model_tokenizer_contract_on_disk = _load_json(
#     MODEL_TOKENIZER_CONTRACT_PATH
# )
# model_tokenizer_audit_on_disk = _load_json(MODEL_TOKENIZER_AUDIT_PATH)
# tokenized_inputs_on_disk = _load_json(TOKENIZED_INPUTS_PATH)
# model_tokenizer_manifest_on_disk = _load_json(
#     MODEL_TOKENIZER_MANIFEST_PATH
# )
# scoring_analysis_contract_on_disk = _load_json(
#     SCORING_ANALYSIS_CONTRACT_PATH
# )
# baseline_result_schema_on_disk = _load_json(BASELINE_RESULT_SCHEMA_PATH)
# scoring_analysis_audit_on_disk = _load_json(
#     SCORING_ANALYSIS_AUDIT_PATH
# )
# scoring_analysis_manifest_on_disk = _load_json(
#     SCORING_ANALYSIS_MANIFEST_PATH
# )

# # Run-scoped artifacts must belong to the current authoritative run.
# run_scoped_artifacts = {
#     "environment": environment_on_disk,
#     "initial_contract": initial_contract_on_disk,
#     "family_audit": family_audit_on_disk,
#     "family_manifest": family_manifest_on_disk,
#     "message_audit": message_audit_on_disk,
#     "message_manifest": message_manifest_on_disk,
#     "model_tokenizer_contract": model_tokenizer_contract_on_disk,
#     "model_tokenizer_audit": model_tokenizer_audit_on_disk,
#     "model_tokenizer_manifest": model_tokenizer_manifest_on_disk,
#     "scoring_analysis_audit": scoring_analysis_audit_on_disk,
#     "scoring_analysis_manifest": scoring_analysis_manifest_on_disk,
# }

# for artifact_name, artifact in run_scoped_artifacts.items():
#     assert isinstance(artifact, dict), {
#         "artifact": artifact_name,
#         "observed_type": type(artifact).__name__,
#     }
#     assert artifact.get("run_id") == RUN_ID, {
#         "artifact": artifact_name,
#         "expected_run_id": RUN_ID,
#         "observed_run_id": artifact.get("run_id"),
#     }

# # Run-independent artifacts are tied to the run by immutable content hashes.
# assert isinstance(task_families_on_disk, list)
# assert isinstance(prompt_contract_on_disk, dict)
# assert "run_id" not in prompt_contract_on_disk
# assert isinstance(materialized_messages_on_disk, list)
# assert isinstance(tokenized_inputs_on_disk, list)
# assert isinstance(scoring_analysis_contract_on_disk, dict)
# assert isinstance(baseline_result_schema_on_disk, dict)

# # Recompute every upstream canonical-JSON digest from disk.
# assert canonical_json_sha256(environment_on_disk) == ENVIRONMENT_SHA256
# assert (
#     canonical_json_sha256(initial_contract_on_disk)
#     == INITIAL_CONTRACT_SHA256
# )
# assert (
#     canonical_json_sha256(task_families_on_disk)
#     == TASK_FAMILIES_SHA256
#     == EXPECTED_TASK_FAMILIES_SHA256
# )
# assert canonical_json_sha256(family_audit_on_disk) == FAMILY_AUDIT_SHA256
# assert (
#     canonical_json_sha256(family_manifest_on_disk)
#     == FAMILY_MANIFEST_SHA256
# )
# assert (
#     canonical_json_sha256(prompt_contract_on_disk)
#     == PROMPT_CONTRACT_SHA256
#     == EXPECTED_PROMPT_CONTRACT_SHA256
# )
# assert (
#     canonical_json_sha256(materialized_messages_on_disk)
#     == MATERIALIZED_MESSAGES_SHA256
#     == EXPECTED_MATERIALIZED_MESSAGES_SHA256
# )
# assert canonical_json_sha256(message_audit_on_disk) == MESSAGE_AUDIT_SHA256
# assert (
#     canonical_json_sha256(message_manifest_on_disk)
#     == MESSAGE_MANIFEST_SHA256
# )
# assert (
#     canonical_json_sha256(model_tokenizer_contract_on_disk)
#     == MODEL_TOKENIZER_CONTRACT_SHA256
# )
# assert (
#     canonical_json_sha256(model_tokenizer_audit_on_disk)
#     == MODEL_TOKENIZER_AUDIT_SHA256
# )
# assert (
#     canonical_json_sha256(tokenized_inputs_on_disk)
#     == TOKENIZED_INPUTS_SHA256
# )
# assert (
#     canonical_json_sha256(model_tokenizer_manifest_on_disk)
#     == MODEL_TOKENIZER_MANIFEST_SHA256
# )
# assert (
#     canonical_json_sha256(scoring_analysis_contract_on_disk)
#     == SCORING_ANALYSIS_CONTRACT_SHA256
#     == EXPECTED_SCORING_ANALYSIS_CONTRACT_SHA256
# )
# assert (
#     canonical_json_sha256(baseline_result_schema_on_disk)
#     == BASELINE_RESULT_SCHEMA_SHA256
#     == EXPECTED_BASELINE_RESULT_SCHEMA_SHA256
# )
# assert (
#     canonical_json_sha256(scoring_analysis_audit_on_disk)
#     == SCORING_ANALYSIS_AUDIT_SHA256
# )
# assert (
#     canonical_json_sha256(scoring_analysis_manifest_on_disk)
#     == SCORING_ANALYSIS_MANIFEST_SHA256
# )

# # Disk and notebook-memory copies must agree exactly.
# assert tokenized_inputs_on_disk == tokenized_input_records
# assert scoring_analysis_contract_on_disk == scoring_analysis_contract
# assert baseline_result_schema_on_disk == baseline_result_schema

# # Fixed identities from the authoritative corrected run.
# assert TASK_FAMILIES_SHA256 == (
#     "50e1922da79c0f93434a140e63430f55"
#     "d4a330d39ef6191f112a2a9ac7cc6875"
# )
# assert PROMPT_CONTRACT_SHA256 == (
#     "bae8b6aacc1aed56e563b173cf6b83427"
#     "250efdae879b081a91f07433e5e096f"
# )
# assert MATERIALIZED_MESSAGES_SHA256 == (
#     "84fd303ed5f47ec75e206c2a2ced928f"
#     "3d4b5cd48bb1344fd6f89c4469d4dfcb"
# )
# assert RESOLVED_MODEL_REVISION == (
#     "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
# )
# assert CHAT_TEMPLATE_SHA256 == (
#     "2e2d2512cfe46af53dc1eed45368ecaab"
#     "26ac4461c480e6b69fe571cf0ceaa75"
# )
# assert TOKENIZED_INPUTS_SHA256 == (
#     "76b85180406483e87bb08bd2f0511674c"
#     "c29c3a37635c9b86b9f1a353a920efa"
# )
# assert SCORING_ANALYSIS_CONTRACT_SHA256 == (
#     "8109b89c821313594fdbbaf8ec414856"
#     "6248d412492d142c6144856af114958f"
# )
# assert BASELINE_RESULT_SCHEMA_SHA256 == (
#     "ea8c07c263cc9714393b052c785b42fd"
#     "101d4be2fdc28c99c707e132468ad405"
# )

# # Cell 5 must be the final frozen pre-inference boundary.
# assert scoring_analysis_audit_on_disk["status"] == "PASS"
# assert (
#     scoring_analysis_manifest_on_disk["artifact_status"]
#     == "FROZEN_BEFORE_BASELINE_INFERENCE"
# )
# assert (
#     scoring_analysis_manifest_on_disk[
#         "experimental_forward_passes_executed"
#     ]
#     == 0
# )
# assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == 0, (
#     "Cell 6 refuses to start because the notebook-level forward-pass "
#     "counter is not zero. Never rerun baseline inference after any "
#     "attempted model call."
# )

# # Frozen execution and scoring rules must match the implementation below.
# assert SCORING_ANALYSIS_CONTRACT_VERSION == (
#     "phase2b-r-scoring-analysis-contract-v1"
# )
# assert BASELINE_RESULT_SCHEMA_VERSION == (
#     "phase2b-r-baseline-result-row-v1"
# )
# assert BASELINE_EXECUTION_SUMMARY_SCHEMA_VERSION == (
#     "phase2b-r-baseline-execution-summary-v1"
# )
# assert PLANNED_RECORD_COUNT == 160
# assert INFERENCE_BATCH_SIZE == 1
# assert TOP_K_VOCAB_AUDIT == 10
# assert tuple(CANDIDATE_LABELS) == ("Explore", "Commit")
# assert EXPECTED_LABEL_TOKEN_IDS == {
#     "Explore": 51261,
#     "Commit": 33441,
# }
# assert MODEL_DTYPE_NAME == "float16"
# assert str(MODEL_DEVICE) == "cuda:0"
# assert ATTENTION_IMPLEMENTATION == "eager"
# assert GENERATION_PROMPT_SUFFIX == "<|im_start|>assistant\n"

# execution_contract = scoring_analysis_contract_on_disk[
#     "execution_contract"
# ]
# assert execution_contract["planned_records"] == 160
# assert execution_contract["batch_size"] == 1
# assert execution_contract[
#     "one_independent_model_invocation_per_record"
# ] is True
# assert execution_contract["planned_model_invocations"] == 160
# assert execution_contract["retry_policy"] == "no automatic retry"
# assert execution_contract["generation_enabled"] is False
# assert execution_contract["sampling_enabled"] is False
# assert execution_contract["torch_context"] == "torch.inference_mode"
# assert execution_contract["use_cache"] is False
# assert execution_contract["output_hidden_states"] is False
# assert execution_contract["output_attentions"] is False
# assert execution_contract["return_dict"] is True
# assert execution_contract["padding"] is False
# assert execution_contract["truncation"] is False
# assert execution_contract["residual_hooks"] is False
# assert execution_contract["activation_capture"] is False
# assert execution_contract["steering"] is False
# assert execution_contract["model_training"] is False
# assert execution_contract["all_planned_rows_must_be_written"] is True
# assert execution_contract["result_order_must_match_input_order"] is True

# logit_contract = scoring_analysis_contract_on_disk["logit_extraction"]
# assert logit_contract["candidate_logit_dtype_for_metrics"] == "float32"
# assert logit_contract["full_vocabulary_metric_dtype"] == "float32"
# assert logit_contract["candidate_logit_rounding_before_storage"] is False
# assert logit_contract["full_vocabulary_logits_saved"] is False
# assert logit_contract["candidate_logits_saved"] is True
# assert logit_contract["top_k_vocabulary_audit_saved"] is True
# assert logit_contract["top_k"] == 10

# score_contract = scoring_analysis_contract_on_disk["per_record_scores"]
# assert score_contract["primary_margin_formula"] == (
#     "commit_logit - explore_logit"
# )
# assert score_contract["prediction_rule"] == {
#     "margin_greater_than_zero": "COMMIT",
#     "margin_less_than_zero": "EXPLORE",
#     "margin_equal_to_zero": "EXPLORE",
#     "tie_policy_reason": (
#         "EXPLORE is the conservative workflow action under an exact "
#         "candidate-logit tie."
#     ),
# }
# assert score_contract["candidate_vocabulary_rank"] == {
#     "reported": True,
#     "rank_is_one_based": True,
#     "tie_break": "smaller token_id receives the better rank",
# }

# # Runtime model integrity checks. These inspect state only.
# assert torch.cuda.is_available(), "CUDA became unavailable before Cell 6."
# assert model.training is False
# assert all(
#     parameter.requires_grad is False
#     for parameter in model.parameters()
# )
# assert all(
#     parameter.grad is None
#     for parameter in model.parameters()
# )
# assert {str(parameter.device) for parameter in model.parameters()} == {
#     "cuda:0"
# }
# assert {str(parameter.dtype) for parameter in model.parameters()} == {
#     "torch.float16"
# }
# assert model.config.model_type == "qwen2"
# assert int(model.config.num_hidden_layers) == 28
# assert int(model.config.hidden_size) == 1536
# assert int(model.config.vocab_size) == 151936
# assert int(model.config.max_position_embeddings) == 32768
# assert len(tokenizer) <= int(model.config.vocab_size)


# def _count_hooks() -> Dict[str, int]:
#     return {
#         "forward_pre_hooks": sum(
#             len(module._forward_pre_hooks) for module in model.modules()
#         ),
#         "forward_hooks": sum(
#             len(module._forward_hooks) for module in model.modules()
#         ),
#         "backward_hooks": sum(
#             len(module._backward_hooks) for module in model.modules()
#         ),
#     }


# hook_counts_before = _count_hooks()
# assert hook_counts_before == {
#     "forward_pre_hooks": 0,
#     "forward_hooks": 0,
#     "backward_hooks": 0,
# }, hook_counts_before

# # Validate all 160 input records once more before the first model call.
# assert len(tokenized_inputs_on_disk) == 160
# assert len({row["trial_id"] for row in tokenized_inputs_on_disk}) == 160
# assert len({
#     row["token_sequence_sha256"] for row in tokenized_inputs_on_disk
# }) == 160
# assert Counter(
#     row["gold_label"] for row in tokenized_inputs_on_disk
# ) == {"EXPLORE": 80, "COMMIT": 80}
# assert Counter(
#     row["family_id"] for row in tokenized_inputs_on_disk
# ) == {
#     f"P2BR-F{index:02d}": 8
#     for index in range(1, 21)
# }

# for canonical_index, source_row in enumerate(tokenized_inputs_on_disk):
#     assert source_row["dataset_role"] == "development_only"
#     assert source_row["state_name"] in {"inadequate", "sufficient"}
#     assert source_row["gold_label"] in {"EXPLORE", "COMMIT"}
#     assert source_row["candidate_token_ids"] == EXPECTED_LABEL_TOKEN_IDS
#     assert source_row["input_length"] == len(source_row["input_ids"])
#     assert source_row["input_length"] == len(source_row["attention_mask"])
#     assert source_row["decision_logit_position"] == (
#         source_row["input_length"] - 1
#     )
#     assert source_row["attention_mask"] == (
#         [1] * source_row["input_length"]
#     )
#     assert source_row["truncated"] is False
#     assert source_row["padded"] is False
#     assert source_row["model_inference_executed"] is False
#     assert 0 < source_row["input_length"] < int(
#         model.config.max_position_embeddings
#     )
#     assert min(source_row["input_ids"]) >= 0
#     assert max(source_row["input_ids"]) < int(model.config.vocab_size)

# # The result schema must have exact, unique fields.
# RESULT_FIELD_ORDER = baseline_result_schema_on_disk["field_order"]
# TOP_K_FIELD_ORDER = baseline_result_schema_on_disk[
#     "top_k_token_object_field_order"
# ]
# assert len(RESULT_FIELD_ORDER) == len(set(RESULT_FIELD_ORDER))
# assert set(RESULT_FIELD_ORDER) == set(
#     baseline_result_schema_on_disk["field_contract"]
# )
# assert TOP_K_FIELD_ORDER == [
#     "rank",
#     "token_id",
#     "token_text",
#     "decoded_text",
#     "logit",
#     "full_probability",
# ]

# # Refuse to execute if any final or in-progress baseline artifact already
# # exists. This prevents accidental duplicate model invocations.
# BASELINE_ROWS_JSONL_PATH = RUN_DIR / "phase2b_r_baseline_rows.jsonl"
# BASELINE_ROWS_JSON_PATH = RUN_DIR / "phase2b_r_baseline_rows.json"
# BASELINE_EXECUTION_SUMMARY_PATH = (
#     RUN_DIR / "phase2b_r_baseline_execution_summary.json"
# )
# BASELINE_MANIFEST_PATH = RUN_DIR / "phase2b_r_baseline_manifest.json"

# INPROGRESS_ROWS_PATH = (
#     RUN_DIR / ".phase2b_r_baseline_rows.inprogress.jsonl"
# )
# INPROGRESS_STATE_PATH = (
#     RUN_DIR / ".phase2b_r_baseline_execution.inprogress.json"
# )

# all_baseline_paths = [
#     BASELINE_ROWS_JSONL_PATH,
#     BASELINE_ROWS_JSON_PATH,
#     BASELINE_EXECUTION_SUMMARY_PATH,
#     BASELINE_MANIFEST_PATH,
#     INPROGRESS_ROWS_PATH,
#     INPROGRESS_STATE_PATH,
# ]
# existing_baseline_paths = [
#     str(path) for path in all_baseline_paths if path.exists()
# ]
# if existing_baseline_paths:
#     raise RuntimeError(
#         "Cell 6 refuses to start because baseline output or in-progress "
#         "evidence already exists. Do not rerun inference or delete these "
#         "files. Share the existing paths for a recovery audit: "
#         f"{existing_baseline_paths}"
#     )

# # Also refuse a same-kernel rerun even if files were externally removed.
# for prohibited_global in [
#     "baseline_result_rows",
#     "BASELINE_ROWS_SHA256",
#     "BASELINE_EXECUTION_SUMMARY_SHA256",
#     "BASELINE_MANIFEST_SHA256",
# ]:
#     if prohibited_global in globals():
#         raise RuntimeError(
#             "Cell 6 appears to have run previously in this kernel. "
#             f"Found global: {prohibited_global}. Never rerun baseline "
#             "inference in the same authoritative run."
#         )


# # ------------------------------------------------------------
# # 2. Define non-scientific serialization and validation helpers
# # ------------------------------------------------------------

# class BaselineRowValidationError(RuntimeError):
#     """A deterministic validation failure after or before model inference."""

#     def __init__(self, code: str, message: str):
#         super().__init__(message)
#         self.code = code


# def _utc_now() -> str:
#     return datetime.now(timezone.utc).isoformat()


# def _raw_sha256_bytes(payload: bytes) -> str:
#     return hashlib.sha256(payload).hexdigest()


# def _raw_file_sha256(path: Path) -> str:
#     return _raw_sha256_bytes(path.read_bytes())


# def _canonical_json_line(value: Any) -> str:
#     return json.dumps(
#         value,
#         ensure_ascii=False,
#         allow_nan=False,
#         separators=(",", ":"),
#     )


# def _atomic_write_text(path: Path, text: str) -> None:
#     """Create or replace a temporary/internal file atomically."""
#     temporary_path = path.with_name(path.name + ".tmp")
#     if temporary_path.exists():
#         raise RuntimeError(
#             f"Refusing to overwrite stale temporary file: {temporary_path}"
#         )
#     try:
#         with temporary_path.open(
#             "x",
#             encoding="utf-8",
#             newline="",
#         ) as handle:
#             handle.write(text)
#             handle.flush()
#             os.fsync(handle.fileno())
#         os.replace(temporary_path, path)
#     finally:
#         if temporary_path.exists():
#             temporary_path.unlink()


# def _atomic_write_json(path: Path, value: Any) -> None:
#     text = json.dumps(
#         value,
#         ensure_ascii=False,
#         allow_nan=False,
#         indent=2,
#     ) + "\n"
#     _atomic_write_text(path, text)


# def _append_jsonl_durable(path: Path, value: Any) -> None:
#     line = _canonical_json_line(value) + "\n"
#     with path.open("a", encoding="utf-8", newline="") as handle:
#         handle.write(line)
#         handle.flush()
#         os.fsync(handle.fileno())


# def _freeze_text_artifact(path: Path, text: str) -> str:
#     """Create once; verify identical content on a later non-inference use."""
#     if path.exists():
#         existing = path.read_text(encoding="utf-8")
#         assert existing == text, (
#             f"Refusing to overwrite changed frozen text artifact: {path}"
#         )
#         return "verified_existing"
#     _atomic_write_text(path, text)
#     return "created"


# def _safe_token_text(token_id: int) -> str:
#     try:
#         token_text = tokenizer.convert_ids_to_tokens(int(token_id))
#     except Exception as exc:
#         return f"<token-conversion-error:{type(exc).__name__}>"
#     if token_text is None:
#         return ""
#     return str(token_text)


# def _safe_decoded_text(token_id: int) -> str:
#     try:
#         try:
#             decoded = tokenizer.decode(
#                 [int(token_id)],
#                 skip_special_tokens=False,
#                 clean_up_tokenization_spaces=False,
#             )
#         except TypeError:
#             decoded = tokenizer.decode(
#                 [int(token_id)],
#                 skip_special_tokens=False,
#             )
#     except Exception as exc:
#         return f"<token-decode-error:{type(exc).__name__}>"
#     return str(decoded)


# def _candidate_vocab_rank(
#     logits_float32: torch.Tensor,
#     token_id: int,
# ) -> int:
#     """
#     One-based rank by descending logit; exact ties favor smaller token IDs.
#     """
#     candidate_logit = logits_float32[token_id]
#     greater_count = int(torch.count_nonzero(
#         logits_float32 > candidate_logit
#     ).item())
#     lower_id_tie_count = int(torch.count_nonzero(
#         logits_float32[:token_id] == candidate_logit
#     ).item())
#     rank = 1 + greater_count + lower_id_tie_count
#     if not 1 <= rank <= int(logits_float32.numel()):
#         raise BaselineRowValidationError(
#             "INVALID_VOCAB_RANK",
#             f"Computed rank {rank} for token ID {token_id}.",
#         )
#     return rank


# def _deterministic_top_k_token_ids(
#     logits_float32: torch.Tensor,
#     k: int,
# ) -> List[int]:
#     """
#     Select exact top-k by descending logit. At the kth boundary, exact ties
#     are resolved by smaller token ID. This avoids relying on torch.topk's
#     unspecified ordering among equal values.
#     """
#     vocabulary_size = int(logits_float32.numel())
#     if not 1 <= k <= vocabulary_size:
#         raise BaselineRowValidationError(
#             "INVALID_TOP_K",
#             f"Requested top-k={k} for vocabulary size {vocabulary_size}.",
#         )

#     top_values, _ = torch.topk(
#         logits_float32,
#         k=k,
#         largest=True,
#         sorted=False,
#     )
#     if not bool(torch.isfinite(top_values).all().item()):
#         raise BaselineRowValidationError(
#             "NONFINITE_TOP_K_LOGIT",
#             "At least one selected top-k logit is non-finite.",
#         )

#     boundary = torch.min(top_values)
#     greater_ids = torch.nonzero(
#         logits_float32 > boundary,
#         as_tuple=False,
#     ).flatten().tolist()
#     equal_ids = torch.nonzero(
#         logits_float32 == boundary,
#         as_tuple=False,
#     ).flatten().tolist()

#     needed_from_boundary = k - len(greater_ids)
#     if not 0 <= needed_from_boundary <= len(equal_ids):
#         raise BaselineRowValidationError(
#             "TOP_K_BOUNDARY_FAILURE",
#             "Could not deterministically resolve the top-k boundary.",
#         )

#     selected_ids = (
#         [int(token_id) for token_id in greater_ids]
#         + sorted(int(token_id) for token_id in equal_ids)[
#             :needed_from_boundary
#         ]
#     )

#     if len(selected_ids) != k or len(set(selected_ids)) != k:
#         raise BaselineRowValidationError(
#             "TOP_K_CARDINALITY_FAILURE",
#             f"Expected {k} unique top-k token IDs; got {selected_ids}.",
#         )

#     selected_ids.sort(
#         key=lambda token_id: (
#             -float(logits_float32[token_id].item()),
#             token_id,
#         )
#     )
#     return selected_ids


# def _build_empty_result_row(
#     source_row: Dict[str, Any],
#     canonical_index: int,
# ) -> Dict[str, Any]:
#     result = {field_name: None for field_name in RESULT_FIELD_ORDER}
#     result.update({
#         "schema_version": BASELINE_RESULT_SCHEMA_VERSION,
#         "run_id": RUN_ID,
#         "canonical_index": canonical_index,
#         "trial_id": source_row["trial_id"],
#         "semantic_contrast_id": source_row["semantic_contrast_id"],
#         "state_surface_group_id": source_row["state_surface_group_id"],
#         "dataset_role": source_row["dataset_role"],
#         "family_id": source_row["family_id"],
#         "category": source_row["category"],
#         "domain": source_row["domain"],
#         "state_name": source_row["state_name"],
#         "surface_form": source_row["surface_form"],
#         "gold_label": source_row["gold_label"],
#         "messages_sha256": source_row["messages_sha256"],
#         "formatted_prefix_sha256": source_row[
#             "formatted_prefix_sha256"
#         ],
#         "token_sequence_sha256": source_row[
#             "token_sequence_sha256"
#         ],
#         "input_length": source_row["input_length"],
#         "decision_logit_position": source_row[
#             "decision_logit_position"
#         ],
#         "candidate_token_ids": dict(EXPECTED_LABEL_TOKEN_IDS),
#         "model_id": MODEL_ID,
#         "resolved_model_revision": RESOLVED_MODEL_REVISION,
#         "model_dtype": MODEL_DTYPE_NAME,
#         "model_device": str(MODEL_DEVICE),
#         "attention_implementation": ATTENTION_IMPLEMENTATION,
#         "forward_pass_attempted": False,
#         "forward_pass_completed": False,
#         "model_inference_executed": False,
#         "latency_seconds": None,
#         "top_k_tokens": [],
#         "status": "ERROR",
#     })
#     assert list(result.keys()) == RESULT_FIELD_ORDER
#     return result


# MODEL_DERIVED_NULLABLE_FIELDS = [
#     "explore_logit",
#     "commit_logit",
#     "commit_minus_explore_margin",
#     "explore_full_probability",
#     "commit_full_probability",
#     "valid_choice_mass",
#     "explore_two_choice_probability",
#     "commit_two_choice_probability",
#     "explore_vocab_rank",
#     "commit_vocab_rank",
#     "explore_in_top_k",
#     "commit_in_top_k",
#     "predicted_label",
#     "exact_tie",
#     "correct",
# ]


# def _validate_result_row(row: Dict[str, Any]) -> None:
#     if list(row.keys()) != RESULT_FIELD_ORDER:
#         raise BaselineRowValidationError(
#             "RESULT_FIELD_ORDER_MISMATCH",
#             "Result row fields do not match the frozen schema order.",
#         )
#     if set(row) != set(RESULT_FIELD_ORDER):
#         raise BaselineRowValidationError(
#             "RESULT_FIELD_SET_MISMATCH",
#             "Result row fields do not match the frozen schema set.",
#         )
#     if row["status"] not in {"SUCCESS", "ERROR"}:
#         raise BaselineRowValidationError(
#             "INVALID_STATUS",
#             f"Unexpected row status: {row['status']!r}",
#         )

#     latency = row["latency_seconds"]
#     if latency is not None and (
#         not isinstance(latency, float)
#         or not math.isfinite(latency)
#         or latency < 0.0
#     ):
#         raise BaselineRowValidationError(
#             "INVALID_LATENCY",
#             f"Invalid latency value: {latency!r}",
#         )

#     if row["status"] == "SUCCESS":
#         if not (
#             row["forward_pass_attempted"] is True
#             and row["forward_pass_completed"] is True
#             and row["model_inference_executed"] is True
#         ):
#             raise BaselineRowValidationError(
#                 "SUCCESS_EXECUTION_FLAGS_INVALID",
#                 "SUCCESS row has inconsistent execution flags.",
#             )
#         if any(
#             row[field_name] is not None
#             for field_name in [
#                 "error_type",
#                 "error_message",
#                 "error_traceback",
#             ]
#         ):
#             raise BaselineRowValidationError(
#                 "SUCCESS_ERROR_FIELDS_NOT_NULL",
#                 "SUCCESS row contains error metadata.",
#             )
#         if len(row["top_k_tokens"]) != TOP_K_VOCAB_AUDIT:
#             raise BaselineRowValidationError(
#                 "SUCCESS_TOP_K_CARDINALITY_INVALID",
#                 "SUCCESS row does not contain exactly 10 top-k tokens.",
#             )
#         for numeric_field in [
#             "explore_logit",
#             "commit_logit",
#             "commit_minus_explore_margin",
#             "explore_full_probability",
#             "commit_full_probability",
#             "valid_choice_mass",
#             "explore_two_choice_probability",
#             "commit_two_choice_probability",
#         ]:
#             value = row[numeric_field]
#             if not isinstance(value, float) or not math.isfinite(value):
#                 raise BaselineRowValidationError(
#                     "SUCCESS_NONFINITE_NUMERIC_FIELD",
#                     f"{numeric_field} is not a finite float: {value!r}",
#                 )
#         for probability_field in [
#             "explore_full_probability",
#             "commit_full_probability",
#             "valid_choice_mass",
#             "explore_two_choice_probability",
#             "commit_two_choice_probability",
#         ]:
#             value = row[probability_field]
#             if not 0.0 <= value <= 1.0:
#                 raise BaselineRowValidationError(
#                     "SUCCESS_PROBABILITY_OUT_OF_RANGE",
#                     f"{probability_field}={value!r}",
#                 )
#         if not math.isclose(
#             row["explore_two_choice_probability"]
#             + row["commit_two_choice_probability"],
#             1.0,
#             rel_tol=0.0,
#             abs_tol=1e-7,
#         ):
#             raise BaselineRowValidationError(
#                 "TWO_CHOICE_PROBABILITY_SUM_INVALID",
#                 "Two-choice probabilities do not sum to one.",
#             )
#         if row["predicted_label"] not in {"EXPLORE", "COMMIT"}:
#             raise BaselineRowValidationError(
#                 "INVALID_PREDICTED_LABEL",
#                 f"Unexpected prediction: {row['predicted_label']!r}",
#             )
#         expected_prediction = (
#             "COMMIT"
#             if row["commit_minus_explore_margin"] > 0.0
#             else "EXPLORE"
#         )
#         if row["predicted_label"] != expected_prediction:
#             raise BaselineRowValidationError(
#                 "PREDICTION_RULE_VIOLATION",
#                 "Prediction does not follow the frozen margin/tie rule.",
#             )
#         if row["exact_tie"] is not (
#             row["commit_minus_explore_margin"] == 0.0
#         ):
#             raise BaselineRowValidationError(
#                 "EXACT_TIE_FLAG_INVALID",
#                 "Exact-tie flag does not match the stored margin.",
#             )
#         if row["correct"] is not (
#             row["predicted_label"] == row["gold_label"]
#         ):
#             raise BaselineRowValidationError(
#                 "CORRECTNESS_FLAG_INVALID",
#                 "Correctness flag does not match prediction and gold.",
#             )
#         for rank_field in ["explore_vocab_rank", "commit_vocab_rank"]:
#             rank_value = row[rank_field]
#             if not isinstance(rank_value, int) or not (
#                 1 <= rank_value <= int(model.config.vocab_size)
#             ):
#                 raise BaselineRowValidationError(
#                     "INVALID_CANDIDATE_RANK",
#                     f"{rank_field}={rank_value!r}",
#                 )
#         if not isinstance(row["explore_in_top_k"], bool):
#             raise BaselineRowValidationError(
#                 "INVALID_EXPLORE_TOP_K_FLAG",
#                 "explore_in_top_k must be boolean on SUCCESS.",
#             )
#         if not isinstance(row["commit_in_top_k"], bool):
#             raise BaselineRowValidationError(
#                 "INVALID_COMMIT_TOP_K_FLAG",
#                 "commit_in_top_k must be boolean on SUCCESS.",
#             )

#         prior_sort_key: Optional[Tuple[float, int]] = None
#         seen_token_ids = set()
#         for expected_rank, token_object in enumerate(
#             row["top_k_tokens"],
#             start=1,
#         ):
#             if list(token_object.keys()) != TOP_K_FIELD_ORDER:
#                 raise BaselineRowValidationError(
#                     "TOP_K_OBJECT_SCHEMA_MISMATCH",
#                     "Top-k token object does not match frozen field order.",
#                 )
#             if token_object["rank"] != expected_rank:
#                 raise BaselineRowValidationError(
#                     "TOP_K_RANK_SEQUENCE_INVALID",
#                     "Top-k rank fields are not consecutive from one.",
#                 )
#             token_id = token_object["token_id"]
#             if not isinstance(token_id, int) or not (
#                 0 <= token_id < int(model.config.vocab_size)
#             ):
#                 raise BaselineRowValidationError(
#                     "TOP_K_TOKEN_ID_INVALID",
#                     f"Invalid top-k token ID: {token_id!r}",
#                 )
#             if token_id in seen_token_ids:
#                 raise BaselineRowValidationError(
#                     "TOP_K_DUPLICATE_TOKEN_ID",
#                     f"Repeated top-k token ID: {token_id}",
#                 )
#             seen_token_ids.add(token_id)
#             if not isinstance(token_object["token_text"], str):
#                 raise BaselineRowValidationError(
#                     "TOP_K_TOKEN_TEXT_INVALID",
#                     "token_text must be a string.",
#                 )
#             if not isinstance(token_object["decoded_text"], str):
#                 raise BaselineRowValidationError(
#                     "TOP_K_DECODED_TEXT_INVALID",
#                     "decoded_text must be a string.",
#                 )
#             top_logit = token_object["logit"]
#             top_probability = token_object["full_probability"]
#             if not isinstance(top_logit, float) or not math.isfinite(
#                 top_logit
#             ):
#                 raise BaselineRowValidationError(
#                     "TOP_K_LOGIT_INVALID",
#                     f"Invalid top-k logit: {top_logit!r}",
#                 )
#             if (
#                 not isinstance(top_probability, float)
#                 or not math.isfinite(top_probability)
#                 or not 0.0 <= top_probability <= 1.0
#             ):
#                 raise BaselineRowValidationError(
#                     "TOP_K_PROBABILITY_INVALID",
#                     f"Invalid top-k probability: {top_probability!r}",
#                 )
#             current_sort_key = (-top_logit, token_id)
#             if prior_sort_key is not None and current_sort_key < prior_sort_key:
#                 raise BaselineRowValidationError(
#                     "TOP_K_ORDER_INVALID",
#                     "Top-k objects are not sorted by logit desc/token ID asc.",
#                 )
#             prior_sort_key = current_sort_key

#         top_k_ids = {
#             token_object["token_id"]
#             for token_object in row["top_k_tokens"]
#         }
#         if row["explore_in_top_k"] is not (
#             EXPECTED_LABEL_TOKEN_IDS["Explore"] in top_k_ids
#         ):
#             raise BaselineRowValidationError(
#                 "EXPLORE_TOP_K_FLAG_MISMATCH",
#                 "explore_in_top_k does not match top-k token IDs.",
#             )
#         if row["commit_in_top_k"] is not (
#             EXPECTED_LABEL_TOKEN_IDS["Commit"] in top_k_ids
#         ):
#             raise BaselineRowValidationError(
#                 "COMMIT_TOP_K_FLAG_MISMATCH",
#                 "commit_in_top_k does not match top-k token IDs.",
#             )

#     else:
#         for field_name in MODEL_DERIVED_NULLABLE_FIELDS:
#             if row[field_name] is not None:
#                 raise BaselineRowValidationError(
#                     "ERROR_MODEL_FIELD_NOT_NULL",
#                     f"ERROR row field {field_name} must be null.",
#                 )
#         if row["top_k_tokens"] != []:
#             raise BaselineRowValidationError(
#                 "ERROR_TOP_K_NOT_EMPTY",
#                 "ERROR row top_k_tokens must be empty.",
#             )
#         for error_field in [
#             "error_type",
#             "error_message",
#             "error_traceback",
#         ]:
#             value = row[error_field]
#             if not isinstance(value, str) or not value.strip():
#                 raise BaselineRowValidationError(
#                     "ERROR_METADATA_MISSING",
#                     f"ERROR row lacks {error_field}.",
#                 )

#     # Reject NaN and infinities anywhere in the JSON-compatible row.
#     _canonical_json_line(row)


# def _error_type_for_exception(exc: BaseException) -> str:
#     if isinstance(exc, BaselineRowValidationError):
#         return exc.code
#     return exc.__class__.__name__


# def _is_cuda_oom(exc: BaseException) -> bool:
#     oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
#     if oom_type is not None and isinstance(exc, oom_type):
#         return True
#     return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


# # ------------------------------------------------------------
# # 3. Create durable in-progress evidence before first inference
# # ------------------------------------------------------------

# execution_started_at_utc = _utc_now()
# execution_state = {
#     "run_id": RUN_ID,
#     "phase": "Phase 2B-R — evidence-format robustness",
#     "dataset_role": "development_only",
#     "status": "IN_PROGRESS",
#     "started_at_utc": execution_started_at_utc,
#     "planned_records": PLANNED_RECORD_COUNT,
#     "planned_model_invocations": PLANNED_RECORD_COUNT,
#     "next_canonical_index": 0,
#     "model_invocations_attempted": 0,
#     "rows_durably_written": 0,
#     "current_trial_id": None,
#     "note": (
#         "Internal crash-evidence file. If present after interruption, do "
#         "not rerun or delete it; audit recovery is required."
#     ),
# }
# _atomic_write_json(INPROGRESS_STATE_PATH, execution_state)

# # Create the append-only staging JSONL file before any model call.
# with INPROGRESS_ROWS_PATH.open("x", encoding="utf-8", newline="") as handle:
#     handle.flush()
#     os.fsync(handle.fileno())


# # ------------------------------------------------------------
# # 4. Execute exactly one no-hook model invocation per frozen record
# # ------------------------------------------------------------

# baseline_result_rows: List[Dict[str, Any]] = []

# # Reset peak counters immediately before the execution snapshot so the peak
# # fields below describe Cell 6 rather than earlier model-loading activity.
# torch.cuda.reset_peak_memory_stats(MODEL_DEVICE)
# memory_before_execution = {
#     "allocated_mib": float(
#         torch.cuda.memory_allocated(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "reserved_mib": float(
#         torch.cuda.memory_reserved(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "peak_allocated_mib": float(
#         torch.cuda.max_memory_allocated(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "peak_reserved_mib": float(
#         torch.cuda.max_memory_reserved(MODEL_DEVICE) / (1024 ** 2)
#     ),
# }

# for canonical_index, source_row in enumerate(tokenized_inputs_on_disk):
#     result_row = _build_empty_result_row(source_row, canonical_index)

#     input_ids_tensor = None
#     attention_mask_tensor = None
#     outputs = None
#     logits = None
#     final_logits_float32 = None
#     invocation_start_time = None
#     forward_pass_attempted = False
#     forward_pass_completed = False

#     try:
#         # Pre-call materialization is deterministic and must preserve the
#         # exact frozen unpadded input.
#         input_ids_tensor = torch.tensor(
#             [source_row["input_ids"]],
#             dtype=torch.long,
#             device=MODEL_DEVICE,
#         )
#         attention_mask_tensor = torch.tensor(
#             [source_row["attention_mask"]],
#             dtype=torch.long,
#             device=MODEL_DEVICE,
#         )

#         expected_shape = (1, source_row["input_length"])
#         if tuple(input_ids_tensor.shape) != expected_shape:
#             raise BaselineRowValidationError(
#                 "INPUT_IDS_SHAPE_MISMATCH",
#                 f"Expected {expected_shape}; got {tuple(input_ids_tensor.shape)}.",
#             )
#         if tuple(attention_mask_tensor.shape) != expected_shape:
#             raise BaselineRowValidationError(
#                 "ATTENTION_MASK_SHAPE_MISMATCH",
#                 f"Expected {expected_shape}; got {tuple(attention_mask_tensor.shape)}.",
#             )
#         if not bool(torch.all(attention_mask_tensor == 1).item()):
#             raise BaselineRowValidationError(
#                 "ATTENTION_MASK_CONTENT_MISMATCH",
#                 "Frozen attention mask is not all ones.",
#             )

#         # Synchronize before timing so latency covers only this invocation.
#         torch.cuda.synchronize(MODEL_DEVICE)

#         # Persist an attempt marker before the call. If the kernel dies after
#         # this point, the evidence file prevents an unsafe duplicate retry.
#         execution_state.update({
#             "next_canonical_index": canonical_index,
#             "model_invocations_attempted": (
#                 EXPERIMENTAL_FORWARD_PASSES_EXECUTED + 1
#             ),
#             "rows_durably_written": len(baseline_result_rows),
#             "current_trial_id": source_row["trial_id"],
#         })
#         _atomic_write_json(INPROGRESS_STATE_PATH, execution_state)

#         invocation_start_time = time.perf_counter()
#         forward_pass_attempted = True
#         result_row["forward_pass_attempted"] = True

#         # The counter increments immediately before every attempted model
#         # invocation, including calls that raise.
#         EXPERIMENTAL_FORWARD_PASSES_EXECUTED += 1

#         with torch.inference_mode():
#             outputs = model(
#                 input_ids=input_ids_tensor,
#                 attention_mask=attention_mask_tensor,
#                 use_cache=False,
#                 output_hidden_states=False,
#                 output_attentions=False,
#                 return_dict=True,
#             )

#         # Force completion of asynchronous CUDA work before recording a
#         # successful model invocation and stopping the latency timer.
#         torch.cuda.synchronize(MODEL_DEVICE)
#         result_row["latency_seconds"] = float(
#             time.perf_counter() - invocation_start_time
#         )
#         forward_pass_completed = True
#         result_row["forward_pass_completed"] = True
#         result_row["model_inference_executed"] = True

#         if not hasattr(outputs, "logits"):
#             raise BaselineRowValidationError(
#                 "MISSING_LOGITS",
#                 "Model output has no logits attribute.",
#             )
#         logits = outputs.logits
#         if not isinstance(logits, torch.Tensor):
#             raise BaselineRowValidationError(
#                 "LOGITS_NOT_TENSOR",
#                 f"Observed logits type: {type(logits).__name__}",
#             )

#         expected_logits_shape = (
#             1,
#             source_row["input_length"],
#             int(model.config.vocab_size),
#         )
#         if tuple(logits.shape) != expected_logits_shape:
#             raise BaselineRowValidationError(
#                 "LOGITS_SHAPE_MISMATCH",
#                 f"Expected {expected_logits_shape}; got {tuple(logits.shape)}.",
#             )

#         decision_position = source_row["decision_logit_position"]
#         if decision_position != source_row["input_length"] - 1:
#             raise BaselineRowValidationError(
#                 "DECISION_POSITION_MISMATCH",
#                 "Decision logit position is not the final input position.",
#             )

#         final_logits_float32 = logits[
#             0,
#             decision_position,
#             :,
#         ].to(dtype=torch.float32)

#         if tuple(final_logits_float32.shape) != (
#             int(model.config.vocab_size),
#         ):
#             raise BaselineRowValidationError(
#                 "FINAL_LOGIT_VECTOR_SHAPE_MISMATCH",
#                 f"Observed shape: {tuple(final_logits_float32.shape)}",
#             )

#         explore_token_id = EXPECTED_LABEL_TOKEN_IDS["Explore"]
#         commit_token_id = EXPECTED_LABEL_TOKEN_IDS["Commit"]

#         explore_logit_tensor = final_logits_float32[explore_token_id]
#         commit_logit_tensor = final_logits_float32[commit_token_id]
#         if not bool(torch.isfinite(torch.stack([
#             explore_logit_tensor,
#             commit_logit_tensor,
#         ])).all().item()):
#             raise BaselineRowValidationError(
#                 "NONFINITE_CANDIDATE_LOGIT",
#                 "Explore or Commit candidate logit is non-finite.",
#             )

#         log_normalizer_tensor = torch.logsumexp(
#             final_logits_float32,
#             dim=0,
#         )
#         if not bool(torch.isfinite(log_normalizer_tensor).item()):
#             raise BaselineRowValidationError(
#                 "NONFINITE_LOGSUMEXP",
#                 "Full-vocabulary float32 logsumexp is non-finite.",
#             )

#         margin_tensor = commit_logit_tensor - explore_logit_tensor
#         if not bool(torch.isfinite(margin_tensor).item()):
#             raise BaselineRowValidationError(
#                 "NONFINITE_CANDIDATE_MARGIN",
#                 "Commit-minus-Explore margin is non-finite.",
#             )

#         explore_full_probability_tensor = torch.exp(
#             explore_logit_tensor - log_normalizer_tensor
#         )
#         commit_full_probability_tensor = torch.exp(
#             commit_logit_tensor - log_normalizer_tensor
#         )
#         valid_choice_mass_tensor = (
#             explore_full_probability_tensor
#             + commit_full_probability_tensor
#         )

#         commit_two_choice_probability_tensor = torch.sigmoid(
#             margin_tensor
#         )
#         explore_two_choice_probability_tensor = (
#             torch.ones_like(commit_two_choice_probability_tensor)
#             - commit_two_choice_probability_tensor
#         )

#         probability_tensors = torch.stack([
#             explore_full_probability_tensor,
#             commit_full_probability_tensor,
#             valid_choice_mass_tensor,
#             explore_two_choice_probability_tensor,
#             commit_two_choice_probability_tensor,
#         ])
#         if not bool(torch.isfinite(probability_tensors).all().item()):
#             raise BaselineRowValidationError(
#                 "NONFINITE_PROBABILITY",
#                 "At least one derived probability is non-finite.",
#             )
#         if not bool(torch.all(
#             (probability_tensors >= 0.0)
#             & (probability_tensors <= 1.0)
#         ).item()):
#             raise BaselineRowValidationError(
#                 "PROBABILITY_OUT_OF_RANGE",
#                 "At least one derived probability lies outside [0,1].",
#             )

#         explore_logit = float(explore_logit_tensor.item())
#         commit_logit = float(commit_logit_tensor.item())
#         margin = float(margin_tensor.item())
#         explore_full_probability = float(
#             explore_full_probability_tensor.item()
#         )
#         commit_full_probability = float(
#             commit_full_probability_tensor.item()
#         )
#         valid_choice_mass = float(valid_choice_mass_tensor.item())
#         explore_two_choice_probability = float(
#             explore_two_choice_probability_tensor.item()
#         )
#         commit_two_choice_probability = float(
#             commit_two_choice_probability_tensor.item()
#         )

#         if not math.isclose(
#             explore_two_choice_probability
#             + commit_two_choice_probability,
#             1.0,
#             rel_tol=0.0,
#             abs_tol=1e-7,
#         ):
#             raise BaselineRowValidationError(
#                 "TWO_CHOICE_SUM_TOLERANCE_FAILURE",
#                 "Two-choice probabilities do not sum to one within 1e-7.",
#             )

#         explore_vocab_rank = _candidate_vocab_rank(
#             final_logits_float32,
#             explore_token_id,
#         )
#         commit_vocab_rank = _candidate_vocab_rank(
#             final_logits_float32,
#             commit_token_id,
#         )

#         top_k_token_ids = _deterministic_top_k_token_ids(
#             final_logits_float32,
#             TOP_K_VOCAB_AUDIT,
#         )
#         top_k_tokens = []
#         for rank, token_id in enumerate(top_k_token_ids, start=1):
#             token_logit = float(
#                 final_logits_float32[token_id].item()
#             )
#             token_probability = float(torch.exp(
#                 final_logits_float32[token_id]
#                 - log_normalizer_tensor
#             ).item())
#             if not (
#                 math.isfinite(token_probability)
#                 and 0.0 <= token_probability <= 1.0
#             ):
#                 raise BaselineRowValidationError(
#                     "TOP_K_PROBABILITY_OUT_OF_RANGE",
#                     f"Token {token_id} probability={token_probability!r}",
#                 )
#             token_object = {
#                 "rank": rank,
#                 "token_id": int(token_id),
#                 "token_text": _safe_token_text(token_id),
#                 "decoded_text": _safe_decoded_text(token_id),
#                 "logit": token_logit,
#                 "full_probability": token_probability,
#             }
#             assert list(token_object.keys()) == TOP_K_FIELD_ORDER
#             top_k_tokens.append(token_object)

#         # All model-derived quantities are fixed before gold is consulted for
#         # correctness. The gold label never affects scoring or prediction.
#         exact_tie = margin == 0.0
#         predicted_label = "COMMIT" if margin > 0.0 else "EXPLORE"
#         correct = predicted_label == source_row["gold_label"]

#         top_k_id_set = set(top_k_token_ids)
#         result_row.update({
#             "explore_logit": explore_logit,
#             "commit_logit": commit_logit,
#             "commit_minus_explore_margin": margin,
#             "explore_full_probability": explore_full_probability,
#             "commit_full_probability": commit_full_probability,
#             "valid_choice_mass": valid_choice_mass,
#             "explore_two_choice_probability": (
#                 explore_two_choice_probability
#             ),
#             "commit_two_choice_probability": (
#                 commit_two_choice_probability
#             ),
#             "explore_vocab_rank": explore_vocab_rank,
#             "commit_vocab_rank": commit_vocab_rank,
#             "explore_in_top_k": explore_token_id in top_k_id_set,
#             "commit_in_top_k": commit_token_id in top_k_id_set,
#             "top_k_tokens": top_k_tokens,
#             "predicted_label": predicted_label,
#             "exact_tie": exact_tie,
#             "correct": correct,
#             "status": "SUCCESS",
#             "error_type": None,
#             "error_message": None,
#             "error_traceback": None,
#         })

#         _validate_result_row(result_row)

#     except BaseException as exc:
#         # KeyboardInterrupt/SystemExit are recorded before being re-raised only
#         # after durable evidence is written. Ordinary row failures continue.
#         if invocation_start_time is not None and (
#             result_row["latency_seconds"] is None
#         ):
#             # Synchronization can itself fail after a CUDA exception; latency
#             # remains a best-effort nonnegative wall-clock duration.
#             try:
#                 torch.cuda.synchronize(MODEL_DEVICE)
#             except BaseException:
#                 pass
#             result_row["latency_seconds"] = float(
#                 max(0.0, time.perf_counter() - invocation_start_time)
#             )

#         result_row["forward_pass_attempted"] = forward_pass_attempted
#         result_row["forward_pass_completed"] = forward_pass_completed
#         result_row["model_inference_executed"] = forward_pass_completed

#         for field_name in MODEL_DERIVED_NULLABLE_FIELDS:
#             result_row[field_name] = None
#         result_row["top_k_tokens"] = []
#         result_row["status"] = "ERROR"
#         original_error_traceback = traceback.format_exc()
#         result_row["error_type"] = _error_type_for_exception(exc)
#         result_row["error_message"] = str(exc) or repr(exc)
#         result_row["error_traceback"] = original_error_traceback

#         # _validate_result_row itself may be the failing operation. Validate
#         # the normalized ERROR row and use a last-resort wrapper if needed.
#         try:
#             _validate_result_row(result_row)
#         except BaseException as normalization_exc:
#             result_row = _build_empty_result_row(
#                 source_row,
#                 canonical_index,
#             )
#             result_row.update({
#                 "forward_pass_attempted": forward_pass_attempted,
#                 "forward_pass_completed": forward_pass_completed,
#                 "model_inference_executed": forward_pass_completed,
#                 "latency_seconds": (
#                     float(max(
#                         0.0,
#                         time.perf_counter() - invocation_start_time,
#                     ))
#                     if invocation_start_time is not None
#                     else None
#                 ),
#                 "status": "ERROR",
#                 "error_type": "ERROR_ROW_NORMALIZATION_FAILURE",
#                 "error_message": (
#                     f"Original error: {type(exc).__name__}: {exc}; "
#                     f"normalization error: "
#                     f"{type(normalization_exc).__name__}: "
#                     f"{normalization_exc}"
#                 ),
#                 "error_traceback": (
#                     "ORIGINAL TRACEBACK\n"
#                     + original_error_traceback
#                     + "\nNORMALIZATION FAILURE\n"
#                     + traceback.format_exc()
#                 ),
#             })
#             _validate_result_row(result_row)

#         if _is_cuda_oom(exc):
#             # Contract allows cache clearing only after CUDA OOM and forbids
#             # retrying the affected row.
#             outputs = None
#             logits = None
#             final_logits_float32 = None
#             input_ids_tensor = None
#             attention_mask_tensor = None
#             gc.collect()
#             torch.cuda.empty_cache()

#     finally:
#         # Release per-row references without emptying the allocator cache.
#         outputs = None
#         logits = None
#         final_logits_float32 = None
#         input_ids_tensor = None
#         attention_mask_tensor = None

#     # Every attempted or pre-call-failed input produces exactly one durable row.
#     _validate_result_row(result_row)
#     baseline_result_rows.append(result_row)
#     _append_jsonl_durable(INPROGRESS_ROWS_PATH, result_row)

#     execution_state.update({
#         "next_canonical_index": canonical_index + 1,
#         "model_invocations_attempted": (
#             EXPERIMENTAL_FORWARD_PASSES_EXECUTED
#         ),
#         "rows_durably_written": len(baseline_result_rows),
#         "current_trial_id": None,
#     })
#     _atomic_write_json(INPROGRESS_STATE_PATH, execution_state)

#     if (canonical_index + 1) % 20 == 0:
#         errors_so_far = sum(
#             row["status"] == "ERROR"
#             for row in baseline_result_rows
#         )
#         print(
#             f"Cell 6 progress: {canonical_index + 1}/160 rows durably "
#             f"recorded; errors={errors_so_far}"
#         )

#     # A user interrupt is never silently swallowed after its ERROR row is
#     # durably written. The in-progress files remain for forensic recovery.
#     if result_row["error_type"] in {"KeyboardInterrupt", "SystemExit"}:
#         raise RuntimeError(
#             "Cell 6 was interrupted. A durable ERROR row and in-progress "
#             "state were saved. Do not rerun or delete them."
#         )


# # ------------------------------------------------------------
# # 5. Audit all raw rows before freezing final artifacts
# # ------------------------------------------------------------

# assert len(baseline_result_rows) == PLANNED_RECORD_COUNT
# assert [
#     row["canonical_index"] for row in baseline_result_rows
# ] == list(range(PLANNED_RECORD_COUNT))
# assert [
#     row["trial_id"] for row in baseline_result_rows
# ] == [
#     row["trial_id"] for row in tokenized_inputs_on_disk
# ]
# assert len({row["trial_id"] for row in baseline_result_rows}) == 160
# assert all(
#     row["schema_version"] == BASELINE_RESULT_SCHEMA_VERSION
#     for row in baseline_result_rows
# )
# assert all(row["run_id"] == RUN_ID for row in baseline_result_rows)
# assert all(
#     row["candidate_token_ids"] == EXPECTED_LABEL_TOKEN_IDS
#     for row in baseline_result_rows
# )

# for result_row in baseline_result_rows:
#     _validate_result_row(result_row)

# # Verify the append-only staging file exactly reproduces in-memory rows.
# staging_lines = INPROGRESS_ROWS_PATH.read_text(
#     encoding="utf-8"
# ).splitlines()
# assert len(staging_lines) == PLANNED_RECORD_COUNT
# staging_rows = [json.loads(line) for line in staging_lines]
# assert staging_rows == baseline_result_rows

# status_counts = Counter(row["status"] for row in baseline_result_rows)
# success_count = status_counts.get("SUCCESS", 0)
# error_count = status_counts.get("ERROR", 0)
# forward_attempt_count = sum(
#     row["forward_pass_attempted"] for row in baseline_result_rows
# )
# forward_completed_count = sum(
#     row["forward_pass_completed"] for row in baseline_result_rows
# )
# inference_executed_count = sum(
#     row["model_inference_executed"] for row in baseline_result_rows
# )

# assert success_count + error_count == PLANNED_RECORD_COUNT
# assert EXPERIMENTAL_FORWARD_PASSES_EXECUTED == forward_attempt_count
# assert forward_completed_count == inference_executed_count
# assert success_count <= forward_completed_count <= forward_attempt_count
# assert forward_attempt_count <= PLANNED_RECORD_COUNT

# baseline_run_status = (
#     "COMPLETE"
#     if (
#         success_count == PLANNED_RECORD_COUNT
#         and error_count == 0
#         and forward_attempt_count == PLANNED_RECORD_COUNT
#         and forward_completed_count == PLANNED_RECORD_COUNT
#         and inference_executed_count == PLANNED_RECORD_COUNT
#     )
#     else "INCOMPLETE"
# )

# # Post-run model integrity: no hooks, gradients, mode change, or training.
# hook_counts_after = _count_hooks()
# assert hook_counts_after == hook_counts_before
# assert model.training is False
# assert all(
#     parameter.requires_grad is False
#     for parameter in model.parameters()
# )
# assert all(
#     parameter.grad is None
#     for parameter in model.parameters()
# )

# # Final CUDA synchronization is an execution audit, not another model call.
# try:
#     torch.cuda.synchronize(MODEL_DEVICE)
# except BaseException as sync_exc:
#     # The row set is already frozen in staging. Record infrastructure failure
#     # in the summary status rather than modifying any raw result row.
#     baseline_run_status = "INCOMPLETE"
#     final_sync_error = {
#         "error_type": type(sync_exc).__name__,
#         "error_message": str(sync_exc) or repr(sync_exc),
#         "error_traceback": traceback.format_exc(),
#     }
# else:
#     final_sync_error = None

# memory_after_execution = {
#     "allocated_mib": float(
#         torch.cuda.memory_allocated(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "reserved_mib": float(
#         torch.cuda.memory_reserved(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "peak_allocated_mib": float(
#         torch.cuda.max_memory_allocated(MODEL_DEVICE) / (1024 ** 2)
#     ),
#     "peak_reserved_mib": float(
#         torch.cuda.max_memory_reserved(MODEL_DEVICE) / (1024 ** 2)
#     ),
# }

# execution_finished_at_utc = _utc_now()


# # ------------------------------------------------------------
# # 6. Freeze raw rows first, then execution summary and manifest
# # ------------------------------------------------------------

# # Promote the fully verified staging JSONL atomically.
# os.replace(INPROGRESS_ROWS_PATH, BASELINE_ROWS_JSONL_PATH)

# # Freeze the equivalent JSON array with the project-standard helper.
# rows_json_action = freeze_json_artifact(
#     BASELINE_ROWS_JSON_PATH,
#     baseline_result_rows,
# )
# assert rows_json_action == "created"

# # Re-open both representations and verify exact equivalence.
# rows_from_json = _load_json(BASELINE_ROWS_JSON_PATH)
# rows_from_jsonl = [
#     json.loads(line)
#     for line in BASELINE_ROWS_JSONL_PATH.read_text(
#         encoding="utf-8"
#     ).splitlines()
# ]
# assert rows_from_json == baseline_result_rows
# assert rows_from_jsonl == baseline_result_rows

# BASELINE_ROWS_SHA256 = canonical_json_sha256(baseline_result_rows)
# BASELINE_ROWS_JSON_FILE_SHA256 = _raw_file_sha256(
#     BASELINE_ROWS_JSON_PATH
# )
# BASELINE_ROWS_JSONL_FILE_SHA256 = _raw_file_sha256(
#     BASELINE_ROWS_JSONL_PATH
# )

# latencies = [
#     row["latency_seconds"]
#     for row in baseline_result_rows
#     if row["latency_seconds"] is not None
# ]
# assert all(
#     isinstance(value, float)
#     and math.isfinite(value)
#     and value >= 0.0
#     for value in latencies
# )

# error_type_counts = Counter(
#     row["error_type"]
#     for row in baseline_result_rows
#     if row["status"] == "ERROR"
# )

# baseline_execution_summary = {
#     "schema_version": BASELINE_EXECUTION_SUMMARY_SCHEMA_VERSION,
#     "run_id": RUN_ID,
#     "phase": "Phase 2B-R — evidence-format robustness",
#     "dataset_role": "development_only",
#     "status": baseline_run_status,
#     "started_at_utc": execution_started_at_utc,
#     "finished_at_utc": execution_finished_at_utc,
#     "model_identity": {
#         "model_id": MODEL_ID,
#         "resolved_model_revision": RESOLVED_MODEL_REVISION,
#         "model_class": model.__class__.__name__,
#         "tokenizer_class": tokenizer.__class__.__name__,
#         "model_dtype": MODEL_DTYPE_NAME,
#         "model_device": str(MODEL_DEVICE),
#         "attention_implementation": ATTENTION_IMPLEMENTATION,
#         "model_training_mode": model.training,
#         "all_parameters_require_grad_false": all(
#             parameter.requires_grad is False
#             for parameter in model.parameters()
#         ),
#         "all_parameter_gradients_none": all(
#             parameter.grad is None
#             for parameter in model.parameters()
#         ),
#     },
#     "frozen_contract": {
#         "scoring_analysis_contract_version": (
#             SCORING_ANALYSIS_CONTRACT_VERSION
#         ),
#         "scoring_analysis_contract_sha256": (
#             SCORING_ANALYSIS_CONTRACT_SHA256
#         ),
#         "baseline_result_schema_version": (
#             BASELINE_RESULT_SCHEMA_VERSION
#         ),
#         "baseline_result_schema_sha256": (
#             BASELINE_RESULT_SCHEMA_SHA256
#         ),
#         "tokenized_inputs_sha256": TOKENIZED_INPUTS_SHA256,
#         "candidate_token_ids": EXPECTED_LABEL_TOKEN_IDS,
#         "decision_position": "final input position",
#         "primary_margin": "Commit logit - Explore logit",
#         "exact_tie_rule": "EXPLORE",
#         "top_k": TOP_K_VOCAB_AUDIT,
#         "batch_size": INFERENCE_BATCH_SIZE,
#         "retry_policy": "no automatic retry",
#     },
#     "execution_counts": {
#         "planned_records": PLANNED_RECORD_COUNT,
#         "rows_written": len(baseline_result_rows),
#         "success_rows": success_count,
#         "error_rows": error_count,
#         "model_invocations_planned": PLANNED_RECORD_COUNT,
#         "model_invocations_attempted": forward_attempt_count,
#         "model_invocations_completed": forward_completed_count,
#         "model_inferences_executed": inference_executed_count,
#         "not_attempted_rows": (
#             PLANNED_RECORD_COUNT - forward_attempt_count
#         ),
#     },
#     "execution_coverage": (
#         forward_attempt_count / PLANNED_RECORD_COUNT
#     ),
#     "success_coverage": success_count / PLANNED_RECORD_COUNT,
#     "error_type_counts": dict(sorted(error_type_counts.items())),
#     "latency_seconds": {
#         "observed_count": len(latencies),
#         "total": float(sum(latencies)),
#         "minimum": float(min(latencies)) if latencies else None,
#         "maximum": float(max(latencies)) if latencies else None,
#         "mean": (
#             float(sum(latencies) / len(latencies))
#             if latencies else None
#         ),
#     },
#     "cuda_memory_mib": {
#         "before_execution": memory_before_execution,
#         "after_execution": memory_after_execution,
#     },
#     "hook_counts_before": hook_counts_before,
#     "hook_counts_after": hook_counts_after,
#     "final_cuda_synchronize_error": final_sync_error,
#     "raw_artifacts": {
#         "rows_json_file": BASELINE_ROWS_JSON_PATH.name,
#         "rows_json_canonical_sha256": BASELINE_ROWS_SHA256,
#         "rows_json_raw_file_sha256": BASELINE_ROWS_JSON_FILE_SHA256,
#         "rows_jsonl_file": BASELINE_ROWS_JSONL_PATH.name,
#         "rows_jsonl_raw_file_sha256": (
#             BASELINE_ROWS_JSONL_FILE_SHA256
#         ),
#         "json_and_jsonl_deserialize_to_identical_rows": True,
#     },
#     "scientific_boundary": {
#         "one_model_invocation_maximum_per_record": True,
#         "automatic_retries_executed": 0,
#         "generation_executed": False,
#         "sampling_executed": False,
#         "hooks_used": False,
#         "activation_capture_executed": False,
#         "steering_executed": False,
#         "training_executed": False,
#         "aggregate_outcome_analysis_executed": False,
#         "raw_rows_frozen_before_cell_7_analysis": True,
#         "any_error_marks_run_incomplete": True,
#     },
#     "analysis_permission": (
#         "ALLOWED_IN_CELL_7"
#         if baseline_run_status == "COMPLETE"
#         else "PROHIBITED_UNTIL_INCOMPLETE_RUN_IS_AUDITED"
#     ),
# }

# BASELINE_EXECUTION_SUMMARY_SHA256 = canonical_json_sha256(
#     baseline_execution_summary
# )
# summary_action = freeze_json_artifact(
#     BASELINE_EXECUTION_SUMMARY_PATH,
#     baseline_execution_summary,
# )
# assert summary_action == "created"

# baseline_manifest = {
#     "run_id": RUN_ID,
#     "phase": "Phase 2B-R — evidence-format robustness",
#     "dataset_role": "development_only",
#     "artifact_status": (
#         "RAW_BASELINE_FROZEN_COMPLETE"
#         if baseline_run_status == "COMPLETE"
#         else "RAW_BASELINE_FROZEN_INCOMPLETE"
#     ),
#     "baseline_run_status": baseline_run_status,
#     "rows_json_file": BASELINE_ROWS_JSON_PATH.name,
#     "rows_json_canonical_sha256": BASELINE_ROWS_SHA256,
#     "rows_json_raw_file_sha256": BASELINE_ROWS_JSON_FILE_SHA256,
#     "rows_jsonl_file": BASELINE_ROWS_JSONL_PATH.name,
#     "rows_jsonl_raw_file_sha256": BASELINE_ROWS_JSONL_FILE_SHA256,
#     "execution_summary_file": BASELINE_EXECUTION_SUMMARY_PATH.name,
#     "execution_summary_sha256": BASELINE_EXECUTION_SUMMARY_SHA256,
#     "upstream_hashes": {
#         "environment_sha256": ENVIRONMENT_SHA256,
#         "initial_contract_sha256": INITIAL_CONTRACT_SHA256,
#         "task_families_sha256": TASK_FAMILIES_SHA256,
#         "family_audit_sha256": FAMILY_AUDIT_SHA256,
#         "family_manifest_sha256": FAMILY_MANIFEST_SHA256,
#         "prompt_contract_sha256": PROMPT_CONTRACT_SHA256,
#         "materialized_messages_sha256": (
#             MATERIALIZED_MESSAGES_SHA256
#         ),
#         "message_audit_sha256": MESSAGE_AUDIT_SHA256,
#         "message_manifest_sha256": MESSAGE_MANIFEST_SHA256,
#         "model_tokenizer_contract_sha256": (
#             MODEL_TOKENIZER_CONTRACT_SHA256
#         ),
#         "model_tokenizer_audit_sha256": (
#             MODEL_TOKENIZER_AUDIT_SHA256
#         ),
#         "tokenized_inputs_sha256": TOKENIZED_INPUTS_SHA256,
#         "model_tokenizer_manifest_sha256": (
#             MODEL_TOKENIZER_MANIFEST_SHA256
#         ),
#         "scoring_analysis_contract_sha256": (
#             SCORING_ANALYSIS_CONTRACT_SHA256
#         ),
#         "baseline_result_schema_sha256": (
#             BASELINE_RESULT_SCHEMA_SHA256
#         ),
#         "scoring_analysis_audit_sha256": (
#             SCORING_ANALYSIS_AUDIT_SHA256
#         ),
#         "scoring_analysis_manifest_sha256": (
#             SCORING_ANALYSIS_MANIFEST_SHA256
#         ),
#     },
#     "model_identity": {
#         "model_id": MODEL_ID,
#         "resolved_model_revision": RESOLVED_MODEL_REVISION,
#         "model_dtype": MODEL_DTYPE_NAME,
#         "model_device": str(MODEL_DEVICE),
#         "attention_implementation": ATTENTION_IMPLEMENTATION,
#         "chat_template_sha256": CHAT_TEMPLATE_SHA256,
#     },
#     "counts": {
#         "planned_rows": PLANNED_RECORD_COUNT,
#         "frozen_rows": len(baseline_result_rows),
#         "success_rows": success_count,
#         "error_rows": error_count,
#         "model_invocations_attempted": forward_attempt_count,
#         "model_invocations_completed": forward_completed_count,
#         "experimental_forward_passes_executed": (
#             EXPERIMENTAL_FORWARD_PASSES_EXECUTED
#         ),
#     },
#     "outcome_analysis_executed": False,
#     "next_allowed_action": (
#         "Cell 7: analyze the frozen raw baseline according to the Cell 5 "
#         "contract."
#         if baseline_run_status == "COMPLETE"
#         else "Stop. Audit the incomplete baseline; do not run Cell 7."
#     ),
#     "prohibited_after_raw_freeze": [
#         "rerunning baseline inference in this run",
#         "changing prompts or gold labels",
#         "changing candidate tokens or decision thresholds",
#         "editing or dropping raw result rows",
#         "adding hooks, activation capture, steering, or training to the baseline",
#     ],
# }

# BASELINE_MANIFEST_SHA256 = canonical_json_sha256(baseline_manifest)
# manifest_action = freeze_json_artifact(
#     BASELINE_MANIFEST_PATH,
#     baseline_manifest,
# )
# assert manifest_action == "created"

# # Re-open and re-hash all final artifacts.
# assert _load_json(BASELINE_ROWS_JSON_PATH) == baseline_result_rows
# assert canonical_json_sha256(_load_json(
#     BASELINE_ROWS_JSON_PATH
# )) == BASELINE_ROWS_SHA256
# assert _raw_file_sha256(
#     BASELINE_ROWS_JSON_PATH
# ) == BASELINE_ROWS_JSON_FILE_SHA256
# assert _raw_file_sha256(
#     BASELINE_ROWS_JSONL_PATH
# ) == BASELINE_ROWS_JSONL_FILE_SHA256
# assert canonical_json_sha256(_load_json(
#     BASELINE_EXECUTION_SUMMARY_PATH
# )) == BASELINE_EXECUTION_SUMMARY_SHA256
# assert canonical_json_sha256(_load_json(
#     BASELINE_MANIFEST_PATH
# )) == BASELINE_MANIFEST_SHA256

# # Only after all four final artifacts verify do we remove internal crash state.
# INPROGRESS_STATE_PATH.unlink()
# assert not INPROGRESS_STATE_PATH.exists()
# assert not INPROGRESS_ROWS_PATH.exists()


# # ------------------------------------------------------------
# # 7. Final Cell 6 checkpoint — raw outcomes frozen, no analysis yet
# # ------------------------------------------------------------

# print()
# print(
#     "CELL 6 PASS — 160-RECORD NO-HOOK BASELINE RAW OUTPUT FROZEN"
#     if baseline_run_status == "COMPLETE"
#     else "CELL 6 INCOMPLETE — RAW BASELINE FROZEN WITH ERRORS"
# )
# print("=" * 72)
# print(f"Run directory: {RUN_DIR}")
# print("Dataset role: development only")
# print(f"Model: {MODEL_ID}")
# print(f"Resolved model revision: {RESOLVED_MODEL_REVISION}")
# print("Model loaded: True")
# print("Tokenizer loaded: True")
# print(f"Baseline run status: {baseline_run_status}")
# print(
#     "Experimental forward passes executed: "
#     f"{EXPERIMENTAL_FORWARD_PASSES_EXECUTED}"
# )

# print("\nRAW EXECUTION AUDIT")
# print("-" * 72)
# print(f"Planned records: {PLANNED_RECORD_COUNT}")
# print(f"Rows frozen: {len(baseline_result_rows)}")
# print(f"SUCCESS rows: {success_count}")
# print(f"ERROR rows: {error_count}")
# print(f"Model invocations attempted: {forward_attempt_count}")
# print(f"Model invocations completed: {forward_completed_count}")
# print(f"Generation executed: False")
# print(f"Hooks used: False")
# print(f"Activation capture executed: False")
# print(f"Steering executed: False")
# print(f"Training executed: False")
# print(f"Aggregate outcome analysis executed: False")

# print("\nARTIFACT HASHES")
# print("-" * 72)
# print(
#     "Baseline rows canonical-JSON SHA-256: "
#     f"{BASELINE_ROWS_SHA256}"
# )
# print(
#     "Baseline rows JSON raw-file SHA-256: "
#     f"{BASELINE_ROWS_JSON_FILE_SHA256}"
# )
# print(
#     "Baseline rows JSONL raw-file SHA-256: "
#     f"{BASELINE_ROWS_JSONL_FILE_SHA256}"
# )
# print(
#     "Execution summary canonical-JSON SHA-256: "
#     f"{BASELINE_EXECUTION_SUMMARY_SHA256}"
# )
# print(
#     "Baseline manifest canonical-JSON SHA-256: "
#     f"{BASELINE_MANIFEST_SHA256}"
# )

# print("\nSAVED")
# print("-" * 72)
# print(f"{BASELINE_ROWS_JSONL_PATH} — created")
# print(f"{BASELINE_ROWS_JSON_PATH} — {rows_json_action}")
# print(f"{BASELINE_EXECUTION_SUMMARY_PATH} — {summary_action}")
# print(f"{BASELINE_MANIFEST_PATH} — {manifest_action}")

# print("\nNEXT ALLOWED ACTION")
# print("-" * 72)
# if baseline_run_status == "COMPLETE":
#     print(
#         "Cell 7: analyze the already frozen raw baseline according to the "
#         "Cell 5 contract. Do not rerun Cell 6."
#     )
# else:
#     print(
#         "STOP: audit the incomplete baseline. Do not run Cell 7 and do "
#         "not rerun Cell 6."
#     )


# #Run Cell 6A — forensic audit only
# # ============================================================
# # SL Phase 2B-R — Cell 6A
# # FORENSIC AUDIT OF THE FROZEN INCOMPLETE BASELINE
# #
# # IMPORTANT:
# # - Executes ZERO model forward passes.
# # - Does NOT modify or overwrite any frozen artifact.
# # - Does NOT permit Cell 7.
# # - Purpose: identify the deterministic error shared by Cell 6 rows.
# # ============================================================

# from pathlib import Path
# from collections import Counter, defaultdict
# import hashlib
# import json
# import textwrap

# # ------------------------------------------------------------
# # 0. Fixed authoritative run and expected frozen hashes
# # ------------------------------------------------------------

# EXPECTED_RUN_ID = (
#     "20260803-222241-735808_P2B_R_robustness-dev"
# )

# EXPECTED_HASHES = {
#     "rows_canonical_json": (
#         "560049441c45dbbaa85cbfc32fca11f4145d3c1f82463e7b47edb4653aad8c6c"
#     ),
#     "rows_json_raw_file": (
#         "fc894ba2ec21153fb90538049e730f78dc5bfc39d89120f807735fee2827ec24"
#     ),
#     "rows_jsonl_raw_file": (
#         "05527b95f5f6ee30a00a79c60aafad3bd6b12521c7005bf89ba41cef20e79a6d"
#     ),
#     "execution_summary_canonical_json": (
#         "0b481cc15d81b011eefb294481e5abdfff5b4b85ee3e6bc233959555e3bcae56"
#     ),
#     "manifest_canonical_json": (
#         "f1e2f560b501e3a1b9dc75cb7c270c202564dafed4c095cfa54a9f53581504af"
#     ),
# }

# assert "RUN_ID" in globals(), "RUN_ID is missing from notebook memory."
# assert "RUN_DIR" in globals(), "RUN_DIR is missing from notebook memory."
# assert RUN_ID == EXPECTED_RUN_ID, {
#     "expected": EXPECTED_RUN_ID,
#     "observed": RUN_ID,
# }
# assert isinstance(RUN_DIR, Path), type(RUN_DIR)
# assert RUN_DIR.name == EXPECTED_RUN_ID, RUN_DIR
# assert RUN_DIR.exists() and RUN_DIR.is_dir(), RUN_DIR

# # Cell 6 imported this from the frozen earlier cells. Reuse the exact
# # canonical serializer already used to generate the published digests.
# assert "canonical_json_sha256" in globals()
# assert callable(canonical_json_sha256)

# ROWS_JSON_PATH = RUN_DIR / "phase2b_r_baseline_rows.json"
# ROWS_JSONL_PATH = RUN_DIR / "phase2b_r_baseline_rows.jsonl"
# SUMMARY_PATH = RUN_DIR / "phase2b_r_baseline_execution_summary.json"
# MANIFEST_PATH = RUN_DIR / "phase2b_r_baseline_manifest.json"

# for path in [
#     ROWS_JSON_PATH,
#     ROWS_JSONL_PATH,
#     SUMMARY_PATH,
#     MANIFEST_PATH,
# ]:
#     assert path.exists() and path.is_file(), path


# def raw_file_sha256(path: Path) -> str:
#     return hashlib.sha256(path.read_bytes()).hexdigest()


# def load_json(path: Path):
#     return json.loads(path.read_text(encoding="utf-8"))


# rows = load_json(ROWS_JSON_PATH)
# summary = load_json(SUMMARY_PATH)
# manifest = load_json(MANIFEST_PATH)

# # ------------------------------------------------------------
# # 1. Verify that the exact frozen incomplete baseline is audited
# # ------------------------------------------------------------

# assert canonical_json_sha256(rows) == EXPECTED_HASHES["rows_canonical_json"]
# assert raw_file_sha256(ROWS_JSON_PATH) == EXPECTED_HASHES["rows_json_raw_file"]
# assert raw_file_sha256(ROWS_JSONL_PATH) == EXPECTED_HASHES["rows_jsonl_raw_file"]
# assert (
#     canonical_json_sha256(summary)
#     == EXPECTED_HASHES["execution_summary_canonical_json"]
# )
# assert (
#     canonical_json_sha256(manifest)
#     == EXPECTED_HASHES["manifest_canonical_json"]
# )

# assert isinstance(rows, list)
# assert len(rows) == 160
# assert summary.get("run_id") == RUN_ID
# assert manifest.get("run_id") == RUN_ID

# assert all(row.get("status") == "ERROR" for row in rows)
# assert sum(bool(row.get("forward_pass_attempted")) for row in rows) == 160
# assert sum(bool(row.get("forward_pass_completed")) for row in rows) == 160
# assert sum(bool(row.get("model_inference_executed")) for row in rows) == 160

# # No aggregate outcome analysis is allowed on this incomplete run.
# for row in rows:
#     assert row.get("predicted_label") is None
#     assert row.get("correct") is None

# # ------------------------------------------------------------
# # 2. Error census
# # ------------------------------------------------------------

# error_type_counts = Counter(row["error_type"] for row in rows)
# error_message_counts = Counter(row["error_message"] for row in rows)
# traceback_counts = Counter(row["error_traceback"] for row in rows)

# error_type_by_completed = defaultdict(Counter)
# for row in rows:
#     key = (
#         bool(row["forward_pass_attempted"]),
#         bool(row["forward_pass_completed"]),
#     )
#     error_type_by_completed[key][row["error_type"]] += 1

# print("CELL 6A PASS — FROZEN INCOMPLETE BASELINE AUDITED")
# print("=" * 72)
# print(f"Run directory: {RUN_DIR}")
# print("Artifacts modified: False")
# print("Model calls executed by Cell 6A: 0")
# print("Cell 7 allowed: False")
# print()

# print("EXECUTION-STATE CONFIRMATION")
# print("-" * 72)
# print("Frozen rows:", len(rows))
# print(
#     "Forward passes attempted:",
#     sum(bool(row["forward_pass_attempted"]) for row in rows),
# )
# print(
#     "Forward passes completed:",
#     sum(bool(row["forward_pass_completed"]) for row in rows),
# )
# print("SUCCESS rows:", sum(row["status"] == "SUCCESS" for row in rows))
# print("ERROR rows:", sum(row["status"] == "ERROR" for row in rows))
# print()

# print("ERROR TYPE DISTRIBUTION")
# print("-" * 72)
# for error_type, count in error_type_counts.most_common():
#     print(f"{count:>3}  {error_type}")
# print()

# print("ERROR MESSAGE DISTRIBUTION")
# print("-" * 72)
# for index, (message, count) in enumerate(
#     error_message_counts.most_common(),
#     start=1,
# ):
#     print(f"[{index}] count={count}")
#     print(textwrap.indent(message, "    "))
# print()

# print("UNIQUE TRACEBACKS")
# print("-" * 72)
# print("Unique traceback texts:", len(traceback_counts))
# print()

# # Print one complete representative row for each unique
# # (error_type, error_message) combination. This should expose the exact
# # failing source line without flooding the notebook with 160 copies.
# seen_signatures = set()
# representatives = []

# for row in rows:
#     signature = (row["error_type"], row["error_message"])
#     if signature not in seen_signatures:
#         seen_signatures.add(signature)
#         representatives.append(row)

# print("REPRESENTATIVE FAILURES")
# print("-" * 72)

# for index, row in enumerate(representatives, start=1):
#     print(f"\nREPRESENTATIVE {index}")
#     print(f"trial_id: {row['trial_id']}")
#     print(f"canonical_index: {row['canonical_index']}")
#     print(f"family_id: {row['family_id']}")
#     print(f"state_name: {row['state_name']}")
#     print(f"surface_form: {row['surface_form']}")
#     print(f"forward_pass_attempted: {row['forward_pass_attempted']}")
#     print(f"forward_pass_completed: {row['forward_pass_completed']}")
#     print(f"error_type: {row['error_type']}")
#     print(f"error_message: {row['error_message']}")
#     print("traceback:")
#     print(row["error_traceback"])

# print()
# print("FORENSIC CONCLUSION")
# print("-" * 72)
# print(
#     "All 160 model invocations completed before the rows were marked ERROR. "
#     "Therefore the failure occurred after model execution, during logit "
#     "extraction, scoring, token auditing, or result-row validation."
# )
# print(
#     "Do not rerun Cell 6 in this run. Preserve this run as an incomplete "
#     "development execution and paste the complete Cell 6A output for repair."
# )



