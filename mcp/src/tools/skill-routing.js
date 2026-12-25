const SKILL_ID_RE = /^[a-z0-9][a-z0-9-]*$/;

export const TOOL_SKILL_REQUIREMENTS = Object.freeze({
  get_overview: "profiling-query",
  get_module_breakdown: "profiling-query",
  get_hot_ops: "profiling-query",
  search_ops: "profiling-query",
  compare_chunks: "profiling-query",
  list_cards: "profiling-query",
  get_comm: "profiling-query",
  compare_cards: "profiling-query",
  compare_card_chunks: "profiling-query",
  get_op_instances: "profiling-query",
  align_op: "profiling-query",
  get_host_apis: "profiling-query",
  search_host_apis: "profiling-query",
  compare_host_apis: "profiling-query",
  get_workload_analyzer: "profiling-query",
  get_memory_context: "kv-calculator",
  estimate_memory: "kv-calculator",
  get_memory_calculator: "kv-calculator",
  apply_memory_params: "kv-calculator",
  get_scheduler_simulator: "vllm-scheduler",
  get_scheduler_context: "vllm-scheduler",
  simulate_scheduler: "vllm-scheduler",
  optimize_scheduler: "vllm-scheduler",
  apply_scheduler_params: "vllm-scheduler",
  get_host_analyzer: "host-analysis",
  get_host_context: "host-analysis",
  search_community_prs: "community-daily",
  refresh_community_daily: "community-daily",
  get_usage_guide: "usage-guide",
});

export function requiredSkillForTool(name, args = {}) {
  if (name === "read_skill_file") {
    return typeof args.id === "string" && SKILL_ID_RE.test(args.id) ? args.id : null;
  }
  return TOOL_SKILL_REQUIREMENTS[name] || null;
}
