import ast

from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "track_pilot_videos.py"


def test_script_parses_its_arguments_so_help_never_starts_tracking() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = {getattr(call.func, "attr", "") for call in ast.walk(main) if isinstance(call, ast.Call)}
    assert "parse_args" in calls
    first_statement = ast.unparse(main.body[0])
    assert "ArgumentParser" in first_statement or "parse_args" in ast.unparse(main.body[1])
