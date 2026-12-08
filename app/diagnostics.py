import logfire


def get_upstream_status_code(exc: Exception) -> int | None:
    current: BaseException | None = exc
    visited: set[int] = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))
        for attribute in ("status_code", "code"):
            status_code = getattr(current, attribute, None)
            if (
                isinstance(status_code, int)
                and not isinstance(status_code, bool)
                and 100 <= status_code <= 599
            ):
                return status_code

        response = getattr(current, "response", None)
        status_code = getattr(response, "status_code", None)
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and 100 <= status_code <= 599
        ):
            return status_code

        current = current.__cause__ or current.__context__


def log_backend_failure(stage: str, exc: Exception) -> int | None:
    status_code = get_upstream_status_code(exc)
    attributes: dict[str, str | int] = {
        "stage": stage,
        "exception_type": type(exc).__name__,
    }
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        attributes["upstream_exception_type"] = type(cause).__name__
    if status_code is not None:
        attributes["upstream_status_code"] = status_code

    logfire.error("Backend operation failed", **attributes)
    return status_code
