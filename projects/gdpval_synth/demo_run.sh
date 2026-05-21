# export PYTHONPATH=./:/mnt/shared-storage-user/songdemin/user/haijun/code/gitlab/claude_code/xtuner_agent_dev/xtuner/projects:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/llmit/user/liujiangning/projects/interns2_preview_agentrl_mtp/crg_rl_projects/src:/mnt/shared-storage-user/llmit/user/liujiangning/projects/xtuner:/mnt/shared-storage-user/llmit/user/liujiangning/projects/lagent:/mnt/shared-storage-user/llmit/user/liujiangning/projects/xtuner/projects:/mnt/shared-storage-user/llmit/user/wangziyi/projs/pdp:/mnt/shared-storage-user/llmit/user/wangziyi/projs/mindsearchv2:/mnt/shared-storage-user/llmit/user/wangziyi/projs/codetiming:/mnt/shared-storage-user/llmit/user/liukuikun/workspace/lmdeploy:/mnt/shared-storage-user/llmit1/user/wangziyi/.cache/huggingface/modules:$PYTHONPATH

# Judge LLM configuration (for simple_judger)
export JUDGE_MODEL_BASE_URL="${JUDGE_MODEL_BASE_URL:-http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1}"
export JUDGE_MODEL_API_KEY="${JUDGE_MODEL_API_KEY:-sk-admin}"
export JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-agentic_rl_qwen35a3b_service}"

export RL_LLM_MODEL="agentic_rl_qwen35a3b_service"
export RL_LLM_BASE_URL="http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1"

work_dir="/mnt/shared-storage-user/llmit/user/liujiangning/projects/xtuner/work_dir/gdpval_synth_0513rc1"
mkdir -p  $work_dir

export XTUNER_DUMP_DIR=$work_dir
export SANDBOX_PROVIDER_KEY="lkk-as8dHd2Q"

python xtuner/v1/ray/environment/rl_task/runner.py \
    --config projects/gdpval_synth/configs/default.py \
    --limit 2 \
    --concurrency 10 \
    --report-dir $work_dir/reports \
    --verbose | tee $work_dir/verbose_output.txt