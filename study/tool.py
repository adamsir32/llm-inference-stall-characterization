"""Index this module's actual AST and find functions named in the model's review."""
import ast
import json
import re
import sys
from pathlib import Path

def index_functions(source):
    return {n.name:n.lineno for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef)}

def search_index(query,index):
    words=set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*',query))
    return {key:value for key,value in index.items() if key in words}

if __name__=='__main__':
    index=index_functions(Path(__file__).read_text())
    print(json.dumps(dict(functions=index,matched=search_index(sys.stdin.read(),index)),sort_keys=True))
