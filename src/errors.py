class BaseError(Exception):
    """
    Error class for all local exceptions in this code base
    """
    pass

class PredictionResultExistsError(BaseError):
    pass

class FileExistsError(BaseError):
    pass


class StructureError(BaseError, ValueError):
    """The input chain cannot produce validated inference features."""


class NoHydrogenBondsError(StructureError):
    """STRIDE found no backbone hydrogen bonds in the selected chain."""
