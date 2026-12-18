import os

for path in [
    r"C:\Program Files\Git\mingw64\bin",
    r"C:\Users\divyansh\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\git\mingw64\bin",
    r"C:\Users\divyansh\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\DLLs"
]:
    if os.path.exists(path):
        try:
            os.add_dll_directory(path)
        except Exception:
            pass
