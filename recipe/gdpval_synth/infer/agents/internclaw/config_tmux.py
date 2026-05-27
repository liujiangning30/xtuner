"""Agent config for internclaw (gdpval-synth).

Uses ``FunctionCallAgent`` with a single ``TerminalExecute`` tool, mirroring
``recipe/tb2_rl/infer/agents/interndp/config.py``. The previous ``InternClawAgent``
setup is not yet feature-complete (skills/long-term-memory/compact pipeline
still has rough edges), so we drop it here.

Skills are no longer auto-loaded by the agent. Instead we describe each
available helper script in the system prompt so the policy can invoke it
through the terminal (e.g.
``python $TASK_WORKSPACE/agent/internclaw/skills/.../extract_office.py``).
"""

import os

from lagent.agents.fc_agent import get_tool_prompt

tool_template = """# Tools

You have access to the following functions:

<tools>
{tools}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""

workspace = os.environ.get("TASK_WORKSPACE", "/workspace")
# Skills live under the chosen agent's template tree (uploaded to
# ``{workspace}/agent/<agent_name>/skills`` by ``UploadChosenAgent``); we do
# not duplicate them under ``{workspace}/skills``.
skills_root = f"{workspace}/agent/internclaw/skills"

# Inlined "skills" guidance — FunctionCallAgent does not load SKILL.md files
# automatically, so we surface the helpers it can run via the terminal.
skills_prompt = f"""# Skills (helper scripts available in the workspace)

The following helper scripts are pre-installed under ``{skills_root}``.
Run them in the persistent tmux pane via the ``execute`` tool — do **not**
try to import them as Python modules.

## office-file-extractor
Extract structured text from any office file (PDF / XLSX / XLS / XLSM /
DOCX / DOC / PPTX / PPT) into a JSON document. In the persistent tmux
pane, run:

```bash
python {skills_root}/office-file-extractor/scripts/extract_office.py <file_path> \\
    --output /tmp/result.json
```

Then ``cat`` / ``jq`` the output JSON to inspect the content. Schema by
extension:

- ``.pdf``   -> ``content[].page``, ``content[].text``, ``content[].tables``
- ``.xlsx`` / ``.xls`` / ``.xlsm`` -> ``metadata.sheet_names``,
  ``content[].sheet``, ``content[].rows``
- ``.docx`` / ``.doc`` -> ``metadata.headings``, ``content[]`` items with
  ``type in {{"heading", "paragraph", "table"}}``
- ``.pptx`` / ``.ppt`` -> ``content[].slide``, ``content[].shapes``

For large outputs, inspect ``metadata`` first to decide which slice of
``content`` to read.
"""

model = dict(
    type="lagent.llms.model.AsyncAPIClient",
    model=dict(
        model=os.environ.get("RL_LLM_MODEL", "interns2_preview_0508rc26_tb2_enhanced"),
        base_url=os.environ.get(
            "RL_LLM_BASE_URL",
            "http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1",
        ),
        api_key=os.environ.get("RL_LLM_API_KEY", "sk-admin"),
    ),
    sample_params=dict(temperature=1.0, top_p=1.0),
    timeout=350,
    max_retry=2,
    sleep_interval=5,
    extra_body=dict(spaces_between_special_tokens=False),
)

base_actions = [
    dict(type="lagent.actions.tmux_action.TerminalExecute", working_dir=workspace),
]

# Compose system prompt = tool descriptions + inlined skills guide. The agent
# template field accepts a plain string and prepends it as the system message.
system_prompt = get_tool_prompt(base_actions, template=tool_template) + "\n\n" + skills_prompt

policy_agent = dict(
    type="lagent.agents.AsyncAgent",
    llm=model,
    template=system_prompt,
    hooks=[dict(type="lagent.hooks.logger.MessageLogger")],
)

env_agent = dict(
    type="lagent.agents.env_agent.RLEnvAgent",
    actions=base_actions,
    max_turn=50,
    max_tool_response_length=4096,
    tool_response_truncate_side="left",
    enable_no_thinking_penalty=False,
    hooks=[dict(type="lagent.hooks.logger.MessageLogger")],
)

agent_config = dict(
    type="lagent.agents.fc_agent.FunctionCallAgent",
    policy_agent=policy_agent,
    env_agent=env_agent,
    finish_condition="lagent.agents.env_agent.finish_condition_func",
    initialize_input=False,
    hooks=[dict(type="lagent.hooks.logger.MessageLogger")],
)


if __name__ == "__main__":
    import asyncio

    from lagent.utils import create_object

    async def main():
        agent = create_object(agent_config)
        res = await agent("list the files in the current directory and tell me which is the largest")
        print(res)

    asyncio.run(main())

