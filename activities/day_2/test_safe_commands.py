'''Self-checks for is_safe() in 01_coding_agent.py. Run: uv run python test_safe_commands.py'''
import importlib
import json

agent = importlib.import_module("01_coding_agent")

def cmd(c: str) -> bool:
    return agent.is_safe("run_command", json.dumps({"cmd": c}))

SAFE = [
    "ls", "ls -la", "pwd", "cat hello.py", "head -5 big.txt", "wc -l big.txt",
    "grep -n magic big.txt", "grep 'a|b' f.txt",          # quoted | is text, not a pipe
    "grep -v filler big.txt | head", "cat f | sort | uniq -c",
    "find . -name '*.py'", "sort -r f.txt", "uniq f.txt", "diff a.py b.py",
    "ls; pwd", "ls || pwd", "echo hi",                     # chaining safe commands is safe
    'wc -l big.txt && head -5 big.txt && echo "---" && tail -5 big.txt',
]
ASK = [
    "rm x", "python hello.py", "curl https://example.com", "sudo ls",
    "ls; rm x", "ls && rm x", "ls || rm x", "ls & rm x",   # chained second command
    "ls;", "&& ls", "ls ;; pwd", "ls |& cat",               # empty or unknown operators
    "echo hi > f.txt", "ls > out.txt", "cat < f", "ls\nrm x",  # redirects / newline
    "cat $(echo x)", "cat `echo x`", "echo $HOME",          # substitution / variables
    "find . -delete", "find . -exec rm {} ;", "find . -name x -execdir rm {} +",
    "sort -o out f", "sort -ro out f", "sort --output=out f",
    "uniq in.txt out.txt",                                  # 2nd file arg is written
    "grep x f | python -", "ls |", "| ls",                  # unsafe or empty stage
    "grep 'unterminated",                                   # shlex can't parse -> ask
]

for c in SAFE:
    assert cmd(c), f"should be safe: {c!r}"
for c in ASK:
    assert not cmd(c), f"should ask: {c!r}"

assert agent.is_safe("read_file", '{"path": "hello.py"}')
assert not agent.is_safe("edit_file", '{"path": "x", "old_content": "", "new_content": "y"}')
assert not agent.is_safe("run_command", "not json")

print(f"all {len(SAFE) + len(ASK) + 3} safe-command checks passed")

# --- redact(): fake secrets only ---
REDACT = {
    "DB_PASSWORD=hunter2isweak": "DB_PASSWORD=[REDACTED]",
    'api_key: "abc123def456"': 'api_key: "[REDACTED]"',
    '{"access_token": "zzz999"}': '{"access_token": "[REDACTED]"}',
    "SECRET_KEY = s3cr3tvalue": "SECRET_KEY = [REDACTED]",
    "key is sk-proj-ABCDEFGHIJKLMNOPQRSTUVWX": "key is [REDACTED]",
    "ghp_" + "a" * 36: "[REDACTED]",
    "AKIA" + "ABCDEFGHIJKLMNOP": "[REDACTED]",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nxyz\n-----END RSA PRIVATE KEY-----": "[REDACTED PRIVATE KEY]",
}
for raw, want in REDACT.items():
    got, n = agent.redact(raw)
    assert got == want and n == 1, f"{raw!r} -> {got!r}"

for clean in ["print('hello')", "the token count was high", "keys = sorted(d)", "exit code: 0"]:
    assert agent.redact(clean) == (clean, 0), clean  # normal text untouched

assert agent.redact("db: hunter2")[1] == 0  # documented gap: no telltale key name
print(f"all {len(REDACT) + 5} redaction checks passed")

# --- run_command path check: shell expansion can't smuggle a path past it ---
for c in ['cd "$MED_CALC_DIR" && ls', "ls $HOME", "cat $(echo /etc/hosts)", "ls `pwd`/..", 'echo "exit:$?"']:
    assert agent.run_command(c).startswith("Error: refusing"), c
assert agent.run_command("echo ok").startswith("exit code: 0")
print("all 6 expansion-bypass checks passed")
