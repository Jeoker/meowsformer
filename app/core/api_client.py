import instructor
from openai import AsyncOpenAI, OpenAI

from app.core.config import settings


def get_openai_client() -> OpenAI:
    """Return a synchronous OpenAI client (used by CLI utilities).

    Creates a new instance on every call (no internal cache).
    """
    return OpenAI(api_key=settings.OPENAI_API_KEY)


def get_async_openai_client() -> AsyncOpenAI:
    """Return an async OpenAI client.

    Creates a new instance on every call (no internal cache).
    Callers serving repeated requests should hold a module-level cached reference.
    """
    return AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


def get_async_instructor_client() -> instructor.AsyncInstructor:
    """Return an async instructor-patched OpenAI client.

    Creates a new instance on every call (no internal cache).
    Callers serving repeated requests should hold a module-level cached reference.
    """
    client = get_async_openai_client()
    return instructor.from_openai(client)
