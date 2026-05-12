# export PYTHONPATH=./:/mnt/shared-storage-user/songdemin/user/haijun/code/gitlab/claude_code/xtuner_agent_dev/xtuner/projects:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/llmit/user/liujiangning/projects/interns2_preview_agentrl_mtp/crg_rl_projects/src:/mnt/shared-storage-user/llmit/user/liujiangning/projects/xtuner:/mnt/shared-storage-user/llmit/user/liujiangning/projects/lagent:/mnt/shared-storage-user/llmit/user/liujiangning/projects/xtuner/projects:/mnt/shared-storage-user/llmit/user/wangziyi/projs/pdp:/mnt/shared-storage-user/llmit/user/wangziyi/projs/mindsearchv2:/mnt/shared-storage-user/llmit/user/wangziyi/projs/codetiming:/mnt/shared-storage-user/llmit/user/liukuikun/workspace/lmdeploy:/mnt/shared-storage-user/llmit1/user/wangziyi/.cache/huggingface/modules:$PYTHONPATH

# Judge LLM configuration (for simple_judger)
export JUDGE_MODEL_BASE_URL="${JUDGE_MODEL_BASE_URL:-http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1}"
export JUDGE_MODEL_API_KEY="${JUDGE_MODEL_API_KEY:-sk-admin}"
export JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-interns2-35ba3-base05-20260424a-rl-data260426rc1-56k-badword-mtp4_agenticrl_science_mtp4_0504a_30step_k3_retry3}"

export RL_LLM_MODEL="interns2-35ba3-base05-20260424a-rl-data260426rc1-56k-badword-mtp4_agenticrl_science_mtp4_0504a_30step_k3_retry3"
export RL_LLM_BASE_URL="http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1"

work_dir="/mnt/shared-storage-user/llmit/user/liujiangning/projects/crg_rl_projects/work_dir/gdpval_synth"
mkdir -p  $work_dir

export XTUNER_DUMP_DIR=$work_dir
# export XTUNER_SANDBOX_WATCHDOG_STALE_SEC=

python xtuner/v1/ray/environment/rl_task/runner.py \
    --config projects/gdpval_synth/configs/default.py \
    --limit 2 \
    --concurrency 10 \
    --report-dir $work_dir/reports \
    --verbose | tee $work_dir/verbose_output.txt