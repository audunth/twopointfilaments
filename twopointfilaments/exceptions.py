"""
Exceptions for parameter combinations where the model has no acceptable solution.
"""

__all__ = ['ModelSolutionError']

class ModelSolutionError(Exception):
    """
    The model has no acceptable solution for these parameters.

    Attributes:
        message: Description of why the solution failed.
        status: Negative integer code identifying the failure, stored as TBTPW.status.
    """
    def __init__(self, message, status):
        super().__init__(message)
        self.message = message
        self.status = status
