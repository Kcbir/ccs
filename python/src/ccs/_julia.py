from collections.abc import Mapping, Sequence

_bridge = None


def bridge():
    global _bridge
    if _bridge is None:
        from juliacall import JuliaError, Main as jl

        try:
            jl.seval("using CCS")
        except JuliaError:
            jl.seval("import Pkg; Pkg.resolve(); Pkg.instantiate()")
            jl.seval("using CCS")
        _bridge = jl.CCS.Interop
    return _bridge


def call(function, *args, **options):
    from juliacall import JuliaError, Main as jl

    try:
        return function(*args, **options)
    except JuliaError as error:
        if jl.isa(error.exception, jl.ArgumentError):
            raise ValueError(str(error.exception.msg)) from None
        raise


def plain(value):
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(plain(item) for item in value)
    if isinstance(value, Sequence):
        return [plain(item) for item in value]
    return value
