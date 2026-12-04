"""Trình biên dịch sang Forma-Pipe (chuyển dữ liệu: chương trình t2a_lib / bpy → Forma cho SFT).

    from compile import compile_program
    r = compile_program(src)      # {"ok", "code", "parts", "source": "t2a"|"bpy", "error"}
"""
from compile.driver import compile_program, compile_t2a  # noqa: F401
