import asyncio
import pytest
from unittest.mock import AsyncMock, patch
from src.ker_agent.agent import Maker, Response


@pytest.fixture
def default_maker():
    """Fixture for a default Maker instance."""
    return Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=3,
        validation_regex=r'Answer: \([A-Za-z0-9]\)'
    )


@pytest.fixture
def mock_acompletion_response():
    """Fixture for a mock acompletion response."""
    mock_response = AsyncMock()
    mock_response.choices[0].message.content = "Answer: (A)"
    mock_response.usage.cost = 0.01
    mock_response.usage.completion_tokens_details.reasoning_tokens = 100
    return mock_response


@pytest.mark.asyncio
async def test_single_response_success(default_maker, mock_acompletion_response):
    """Test successful response handling in single_response method."""
    with patch('src.ker_agent.agent.acompletion', return_value=mock_acompletion_response):
        await default_maker.single_response()
        
        # Check that attempts were incremented
        assert default_maker._attempts == 1
        
        # Check that cost was accumulated
        assert default_maker._cost == 0.01
        
        # Check that response was stored
        assert "Answer: (A)" in default_maker._responses
        assert default_maker._responses["Answer: (A)"] == 1


@pytest.mark.asyncio
async def test_single_response_reasoning_red_flag(default_maker):
    """Test red flag for excessive reasoning tokens."""
    # Mock response with excessive reasoning tokens
    mock_response = AsyncMock()
    mock_response.choices[0].message.content = "Answer: (A)"
    mock_response.usage.cost = 0.01
    mock_response.usage.completion_tokens_details.reasoning_tokens = 1000  # Exceeds default max_reasoning_tokens
    
    with patch('src.ker_agent.agent.acompletion', return_value=mock_response):
        await default_maker.single_response()
        
        # Check that attempts were incremented
        assert default_maker._attempts == 1
        
        # Check that cost was accumulated
        assert default_maker._cost == 0.01
        
        # Check that reasoning red flag was incremented
        assert default_maker._reasoning_red_flags == 1
        
        # Check that response was NOT stored due to red flag
        assert len(default_maker._responses) == 0


@pytest.mark.asyncio
async def test_single_response_format_red_flag(default_maker, mock_acompletion_response):
    """Test red flag for format validation failure."""
    # Change the response to not match the validation regex
    mock_acompletion_response.choices[0].message.content = "Invalid format response"
    
    with patch('src.ker_agent.agent.acompletion', return_value=mock_acompletion_response):
        await default_maker.single_response()
        
        # Check that attempts were incremented
        assert default_maker._attempts == 1
        
        # Check that cost was accumulated
        assert default_maker._cost == 0.01
        
        # Check that format red flag was incremented
        assert default_maker._format_red_flags == 1
        
        # Check that response was NOT stored due to red flag
        assert len(default_maker._responses) == 0


@pytest.mark.asyncio
async def test_winning_response_with_winner():
    """Test winner selection when count reaches k."""
    maker = Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=2
    )
    
    # Manually set up responses where one has reached k votes
    maker._responses = {
        "Answer: (A)": 2,  # This should win
        "Answer: (B)": 1
    }
    
    winner = maker.winning_response()
    assert winner == "Answer: (A)"


@pytest.mark.asyncio
async def test_winning_response_no_winner():
    """Test no winner case when no response has k votes."""
    maker = Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=3
    )
    
    # Manually set up responses where none have reached k votes
    maker._responses = {
        "Answer: (A)": 2,
        "Answer: (B)": 1
    }
    
    winner = maker.winning_response()
    assert winner is None


@pytest.mark.asyncio
async def test_start_with_early_termination(default_maker):
    """Test start method with early termination when winner is found."""
    # Mock responses that will create a winner quickly
    mock_response1 = AsyncMock()
    mock_response1.choices[0].message.content = "Answer: (A)"
    mock_response1.usage.cost = 0.01
    mock_response1.usage.completion_tokens_details.reasoning_tokens = 100
    
    mock_response2 = AsyncMock()
    mock_response2.choices[0].message.content = "Answer: (A)"
    mock_response2.usage.cost = 0.01
    mock_response2.usage.completion_tokens_details.reasoning_tokens = 100
    
    mock_response3 = AsyncMock()
    mock_response3.choices[0].message.content = "Answer: (A)"
    mock_response3.usage.cost = 0.01
    mock_response3.usage.completion_tokens_details.reasoning_tokens = 100
    
    # Create a list of mock responses to return in sequence
    mock_responses = [mock_response1, mock_response2, mock_response3]
    
    with patch('src.ker_agent.agent.acompletion', side_effect=mock_responses):
        response = await default_maker.start()
        
        # Check that we got a response
        assert response is not None
        assert isinstance(response, Response)
        assert response.response == "Answer: (A)"
        assert response.attempts >= 3
        assert response.cost > 0
        assert response.attempts <= default_maker.max_attempts


@pytest.mark.asyncio
async def test_start_max_attempts_reached():
    """Test start method when max attempts are reached without a winner."""
    maker = Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=5,  # High k value to ensure no winner
        max_attempts=5
    )
    
    # Mock responses that won't create a winner
    mock_response = AsyncMock()
    mock_response.choices[0].message.content = "Answer: (A)"
    mock_response.usage.cost = 0.01
    mock_response.usage.completion_tokens_details.reasoning_tokens = 100
    
    with patch('src.ker_agent.agent.acompletion', return_value=mock_response):
        response = await maker.start()
        
        # Check that we got a response (even without winner)
        assert response is not None
        assert isinstance(response, Response)
        assert response.attempts == 5  # Should reach max attempts
        assert response.cost > 0
        # When no winner is found, response field should contain the last response or None
        # Based on the implementation, it will be the last response that was processed


@pytest.mark.asyncio
async def test_concurrent_requests_handling():
    """Test concurrent requests handling with semaphore."""
    maker = Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=2,
        max_concurrent=2,  # Limit concurrent requests
        max_attempts=4
    )
    
    # Mock response
    mock_response = AsyncMock()
    mock_response.choices[0].message.content = "Answer: (A)"
    mock_response.usage.cost = 0.01
    mock_response.usage.completion_tokens_details.reasoning_tokens = 100
    
    with patch('src.ker_agent.agent.acompletion', return_value=mock_response):
        response = await maker.start()
        
        # Check that we got a response
        assert response is not None
        assert response.attempts <= 4


@pytest.mark.asyncio
async def test_temperature_adjustment_in_start():
    """Test that temperature is adjusted after first request in start method."""
    maker = Maker(
        model="test-model",
        prompt="Test prompt",
        system_prompt="Test system prompt",
        k=2,
        temperature=0.0  # Start with 0.0
    )
    
    # Mock response
    mock_response = AsyncMock()
    mock_response.choices[0].message.content = "Answer: (A)"
    mock_response.usage.cost = 0.01
    mock_response.usage.completion_tokens_details.reasoning_tokens = 100
    
    with patch('src.ker_agent.agent.acompletion', return_value=mock_response):
        # Call start which should adjust temperature after first request
        # We'll limit to 1 attempt to just test the temperature adjustment
        maker.max_attempts = 1
        await maker.start()
        
        # Check that temperature was adjusted (it should be 0.1 after the first request)
        assert maker.temperature == 0.1


if __name__ == "__main__":
    pytest.main([__file__])