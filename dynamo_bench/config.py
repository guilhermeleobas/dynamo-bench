"""Benchmark configuration (PLAN.md §2)."""

MODELS = [
    "BertForMaskedLM",
    "GPT2ForSequenceClassification",
    "T5ForConditionalGeneration",
    "AllenaiLongformerBase",
    "openai/whisper-tiny",
    # Added Dec 2026 (all from pytorch's huggingface_models_list.txt, built from config).
    "AlbertForMaskedLM",
    "DistilBertForMaskedLM",
    "OPTForCausalLM",  # replaces DebertaV2ForMaskedLM: transformers 5.14.1 calls torch.jit.script, removed from the nightlies
    "XLNetLMHeadModel",
    "GoogleFnet",
    "MobileBertForMaskedLM",
    "YituTechConvBert",
    "BartForCausalLM",
    "GPTNeoForCausalLM",
    "M2M100ForConditionalGeneration",
    # Added Dec 2026: the rest of huggingface_models_list.txt, minus DebertaV2ForMaskedLM (see
    # above), the license-gated LLMs (Llama-3.2-1B, gemma-2-2b, gemma-3-4b-it), and the ones that
    # took over 10 min per model process (Qwen3.5-0.8B, Mistral-7B-Instruct-v0.3) or won't fit in
    # RAM (gpt-oss-20b). Qwen/Qwen3-0.6B was dropped for the same reason (~12 min per process).
    # Also left out, as near-duplicates of an architecture already listed: T5Small and
    # MT5ForConditionalGeneration (T5), DistillGPT2 (GPT2), GPTNeoForSequenceClassification,
    # GPTJForQuestionAnswering, BlenderbotForCausalLM, MBartForCausalLM and PLBartForCausalLM (Bart),
    # RobertaForCausalLM and MegatronBertForCausalLM (Bert).
    "BlenderbotForConditionalGeneration",
    "ElectraForCausalLM",
    "GPTJForCausalLM",
    "LayoutLMForMaskedLM",
    "PegasusForCausalLM",
    "TrOCRForCausalLM",
    "XGLMForCausalLM",
]

REPS = 5

# Backends the weekly run uses for the models. aot_eager = Dynamo + AOTAutograd, no Inductor;
# the Dynamo-only number is its Dynamo buckets (dynamo_total = total - aot_autograd).
# `--backends eager` is still accepted as an opt-in. Microbenchmarks keep upstream's backends.
BACKENDS = ["aot_eager"]
ALL_BACKENDS = ["eager", "aot_eager"]
BATCH_SIZE = 1
MODEL_TIMEOUT_S = 30 * 60  # whole worker process of one model (load, warm-up, all repetitions)

# One physical core away from cpu 0; its SMT sibling (cpu 40) should stay idle.
CPU_PIN = "8"

# Generic label recorded in results; never the machine's real name.
HOST_LABEL = "bench-1"

METRIC_UNITS = {
    "total": "s",
    "dynamo_total": "s",
    "tracing": "s",
    "guard_build": "s",
    "restarts": "s",
    "backend": "s",
    "aot_autograd": "s",
    "aot_cumulative_s": "s",
    "aot_total": "s",
    "aot_metadata": "s",
    "aot_joint_graph": "s",
    "aot_other": "s",
    "other": "s",
    "guard_eval_us": "us",
    "graphs": "count",
    "graph_breaks": "count",
    "recompiles": "count",
    "guard_count": "count",
    "frames": "count",
    "first_call_s": "s",
    "startup_compile_s": "s",
    # Inside bytecode tracing (nested, not additive)
    "sub_variable_builder": "s",
    "sub_fake_wrap": "s",
    "sub_fake_prop": "s",
    "sub_fake": "s",
    "sub_create_proxy": "s",
    # Sum of leaf guards over every guard tree; per-type rows are "guard_type:<NAME>"
    "guard_types_total": "count",
}
