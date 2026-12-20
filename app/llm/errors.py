# No queremos que toda nuestra aplicación dependa de las excepciones 
# específicas de HTTPX.

# ¿Por qué?

# Porque si mañana agregamos OpenAI, ese proveedor utilizará un SDK que 
# puede tener sus propias excepciones. Queremos que nuestra aplicación 
# tenga un sistema de errores común, independientemente del proveedor.


class LLMProviderError(Exception):
    """Base exception for LLM provider errors."""


class LLMConnectionError(LLMProviderError):
    """Raised when the provider cannot be reached."""


class LLMTimeoutError(LLMProviderError):
    """Raised when the provider request times out."""


class LLMAPIError(LLMProviderError):
    """Raised when the provider returns an HTTP error."""
