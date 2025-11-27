"""
Utility functions for UniversalFakeDetect
"""

import os


def mkdirs(paths):
    """
    Create directories if they don't exist.
    
    Args:
        paths: str or list of str - directory path(s) to create
    """
    if isinstance(paths, list):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    """
    Create a single directory if it doesn't exist.
    
    Args:
        path: str - directory path to create
    """
    if not os.path.exists(path):
        os.makedirs(path)