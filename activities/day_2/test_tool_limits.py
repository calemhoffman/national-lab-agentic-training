'''Self-checks for the tool limits in 01_coding_agent.py. Run: uv run python test_tool_limits.py'''
import importlib
import os
import tempfile

agent = importlib.import_module("01_coding_agent")

# truncate: short text unchanged, long text keeps both ends plus a marker
assert agent.truncate("abc", 10) == "abc"
cut = agent.truncate("A" * 50 + "B" * 50, 20)
assert cut.startswith("A" * 10) and cut.endswith("B" * 10) and "[... 80 chars cut ...]" in cut

with tempfile.TemporaryDirectory() as d:
    os.chdir(d)  # check_path only allows files under cwd
    with open("big.txt", "w") as f:
        f.write("\n".join(f"line {i}" for i in range(1, 501)))

    page1 = agent.read_file("big.txt")
    assert page1.startswith("1\tline 1\n")
    assert page1.endswith("[lines 1-200 of 500. Call again with offset=201 for more]")

    last = agent.read_file("big.txt", offset=401, limit=200)
    assert last.startswith("401\tline 401") and last.endswith("[lines 401-500 of 500]")

    assert "past the end" in agent.read_file("big.txt", offset=999)
    open("empty.txt", "w").close()
    assert agent.read_file("empty.txt") == "[empty file]"

    # one huge line: line paging can't help, the char limit must
    with open("wide.txt", "w") as f:
        f.write("x" * 50_000)
    assert "chars cut" in agent.read_file("wide.txt") and len(agent.read_file("wide.txt")) < 10_200

    out = agent.run_command("seq 100000")
    assert out.startswith("exit code: 0") and "chars cut" in out and "100000" in out

# cost: 1M input + 1M output tokens costs exactly the two per-million prices
assert abs(agent.cost_usd(1_000_000, 1_000_000) - (agent.PRICE_PER_M["input"] + agent.PRICE_PER_M["output"])) < 1e-12
assert agent.cost_usd(0, 0) == 0

print("all tool-limit and cost checks passed")
