"""Provider management tool for agent use."""

from collections.abc import AsyncIterator
from typing import Any

from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.tool_call import ToolCall
from free_claude_code.providers.management import ProviderManager


async def provider_manager_tool(
    call: ToolCall,
    runtime,
    settings,
) -> AsyncIterator[StreamOutput]:
    """Tool for managing providers: list, select, assign, control lifecycle.

    Actions:
    - list_providers: List all providers with status
    - list_models: List all models across providers
    - select_model: Select a model for current session
    - assign_task: Assign a task type to a specific provider
    - show_failover: Show failover chains
    - start_provider: Start a provider manually
    - stop_provider: Stop a provider manually
    - trigger_failover: Manually trigger failover for a provider
    """
    from free_claude_code.core.stream_output import ToolResult, TextChunk

    manager = ProviderManager(runtime, settings)

    action = call.arguments.get("action")
    if not action:
        yield ToolResult(
            call_id=call.id,
            content="Error: 'action' argument required",
            is_error=True,
        )
        return

    try:
        if action == "list_providers":
            result = await manager.list_providers()
        elif action == "list_models":
            result = await manager.list_models()
        elif action == "select_model":
            model_id = call.arguments.get("model_id")
            provider_id = call.arguments.get("provider_id")
            if not model_id:
                yield ToolResult(
                    call_id=call.id,
                    content="Error: 'model_id' required for select_model",
                    is_error=True,
                )
                return
            result = await manager.select_model(model_id, provider_id)
        elif action == "assign_task":
            task_type = call.arguments.get("task_type")
            provider_id = call.arguments.get("provider_id")
            if not task_type or not provider_id:
                yield ToolResult(
                    call_id=call.id,
                    content="Error: 'task_type' and 'provider_id' required for assign_task",
                    is_error=True,
                )
                return
            result = await manager.assign_task(task_type, provider_id)
        elif action == "show_failover":
            result = await manager.show_failover()
        elif action == "start_provider":
            provider_id = call.arguments.get("provider_id")
            if not provider_id:
                yield ToolResult(
                    call_id=call.id,
                    content="Error: 'provider_id' required for start_provider",
                    is_error=True,
                )
                return
            result = await manager.start_provider(provider_id)
        elif action == "stop_provider":
            provider_id = call.arguments.get("provider_id")
            if not provider_id:
                yield ToolResult(
                    call_id=call.id,
                    content="Error: 'provider_id' required for stop_provider",
                    is_error=True,
                )
                return
            result = await manager.stop_provider(provider_id)
        elif action == "trigger_failover":
            provider_id = call.arguments.get("provider_id")
            if not provider_id:
                yield ToolResult(
                    call_id=call.id,
                    content="Error: 'provider_id' required for trigger_failover",
                    is_error=True,
                )
                return
            result = await manager.trigger_failover(provider_id)
        else:
            yield ToolResult(
                call_id=call.id,
                content=f"Error: Unknown action '{action}'",
                is_error=True,
            )
            return

        import json
        yield ToolResult(
            call_id=call.id,
            content=json.dumps(result, indent=2, default=str),
        )

    except Exception as e:
        yield ToolResult(
            call_id=call.id,
            content=f"Error: {e}",
            is_error=True,
        )


PROVIDER_MANAGER_TOOL_SCHEMA = {
    "name": "provider_manager",
    "description": "Manage LLM providers: list providers/models, select models, assign tasks to providers, control lifecycle, configure failover",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "list_providers",
                    "list_models",
                    "select_model",
                    "assign_task",
                    "show_failover",
                    "start_provider",
                    "stop_provider",
                    "trigger_failover",
                ],
                "description": "Action to perform",
            },
            "model_id": {
                "type": "string",
                "description": "Model ID (for select_model)",
            },
            "provider_id": {
                "type": "string",
                "description": "Provider ID (for assign_task, start_provider, stop_provider, trigger_failover, select_model)",
            },
            "task_type": {
                "type": "string",
                "description": "Task type (for assign_task): coding, analysis, creative, reasoning",
            },
        },
        "required": ["action"],
    },
}