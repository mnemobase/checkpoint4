"""Исключения сервиса."""


class DependencyUnavailable(RuntimeError):
    """Внешняя зависимость недоступна: llm | embed | rerank | vision | qdrant."""

    def __init__(self, dependency: str, message: str = "") -> None:
        self.dependency = dependency
        super().__init__(message or f"зависимость недоступна: {dependency}")
