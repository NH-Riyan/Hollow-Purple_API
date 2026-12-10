"""English rule text -> compiled rule (stub; replaced in the next step)."""


class CompileError(Exception):
    pass


async def compile_ruleset(ruleset):
    if ruleset.get("rules"):
        raise CompileError("compiler not implemented yet")
    return {"version": ruleset.get("version"), "default": ruleset.get("default"), "rules": []}
