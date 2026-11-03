TOOL = dict(
    name="crash_on_purpose",
    version="0.0.1",
    tier="exploratory",
    purpose="Intentionally raises an exception, to test nnlab's failure recording (harness test S7)",
    added_for="20261103-harness-test-s7-failure-recording: confirm failed jobs are recorded with a traceback",
    author_model="claude-sonnet-5",
    outputs="(none; this tool always raises before writing any output)",
)
"""args: none required."""


def run(args, ctx):
    ctx.log("about to raise on purpose for harness test S7")
    raise RuntimeError("harness-test-s7: deliberate failure for testing nnlab's failure recording")
