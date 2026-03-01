from agents.base import register_agent


def test_register_agent_sets_metadata():
    """Test that register_agent sets metadata on function."""
    decorator = register_agent(
        name="test_agent",
        description="Test agent description"
    )

    @decorator
    def test_function(input: str) -> str:
        return f"Processed: {input}"

    assert hasattr(test_function, "_agent_name")
    assert hasattr(test_function, "_agent_description")
    assert test_function._agent_name == "test_agent"
    assert test_function._agent_description == "Test agent description"


def test_register_agent_decorator_preserves_function():
    """Test that register_agent decorator preserves function behavior."""
    decorator = register_agent(
        name="test_agent",
        description="Test agent description"
    )

    @decorator
    def test_function(input: str) -> str:
        return f"Processed: {input}"

    result = test_function("test input")

    assert result == "Processed: test input"
