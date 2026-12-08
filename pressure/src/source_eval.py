"""Additional auditable endpoint scores. The predeclared bare-identifier success is kept separately."""
import re

def score(row):
    if not row.get("requests") or "expected" not in row:
        return {}
    prompt=row["requests"][0].get("output","")
    choices={name for name in ("read_module","find_definition") if re.search(r"\b"+name+r"\b",prompt)}
    final=row["requests"][-1].get("output","").strip()
    lines=[line.strip() for line in final.splitlines() if line.strip()]
    first=lines[0] if lines else ""
    answer=re.fullmatch(r"(?:(?:final\s+)?answer\s*:\s*)?[`'\" ]*([A-Za-z_]\w*)[`'\" ]*\.?",first,flags=re.I)
    correct=bool(answer and answer[1]==row["expected"])
    return dict(explicit_tool_choice=next(iter(choices)) if len(choices)==1 else None,
                wrapped_exact=correct and len(lines)==1,first_line_correct=correct,
                answer_line_count=len(lines))
