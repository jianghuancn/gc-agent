from typing import Callable, TypeVar, Any

# For now, create a simple decorator
# In production, this would import from vertexai.agent_engine
T = TypeVar("T", bound=Callable[..., Any])


def register_agent(name: str, description: str) -> Callable[[T], T]:
    """Decorator to register a function as an Agent Engine agent.

    Args:
        name: Name of the agent
        description: Description of what the agent does

    Returns:
        Decorator function
    """
    def decorator(func: T) -> T:
        # In production, this would call:
        # from vertexai import agent_engine
        # return agent_engine.register_agent(name=name, description=description)(func)

        # For demo, just return the function with metadata
        func._agent_name = name  # type: ignore
        func._agent_description = description  # type: ignore
        return func

    return decorator
