import os
import sys

# Use SQLAlchemy's documented pure-Python fallback on Windows environments where
# unsigned Cython extensions (.pyd) may be blocked by Application Control policies.
if sys.platform == "win32":
    os.environ.setdefault("DISABLE_SQLALCHEMY_CEXT", "1")
