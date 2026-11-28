"""Chat mode: a conversation with one student.

Prints a progress line before each tool call, streams the replies and remembers earlier
turns. Type quit to end the session and see the token totals.

    uv run python chat.py
"""

import asyncio

from assistant import Assistant


async def main():
    history = []  # earlier turns as {"role", "content"} dicts: the session memory
    total_in = total_out = 0
    print("Harbor University registration assistant. Type 'quit' to end.\n")

    async with Assistant() as assistant:
        while True:
            try:
                question = (await asyncio.to_thread(input, "You: ")).strip()
            except (EOFError, KeyboardInterrupt):
                question = "quit"
            if question.lower() in {"quit", "exit"}:
                break
            if not question:
                continue

            started = False

            def on_text(text):  # streaming: print text as it arrives
                nonlocal started
                if not started:
                    print("Assistant: ", end="", flush=True)
                    started = True
                print(text, end="", flush=True)

            def on_tool(line):
                nonlocal started
                if started:  # the model wrote some text before asking for a tool
                    print()
                    started = False
                print(line, flush=True)

            result = await assistant.ask(question, history, on_tool=on_tool, on_text=on_text)
            if result.streamed:
                print("\n")
            else:
                if started:
                    print()
                print(f"Assistant: {result.answer}\n")

            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": result.answer})
            total_in += result.input_tokens
            total_out += result.output_tokens

    print(f"\nSession tokens: {total_in} input, {total_out} output ({total_in + total_out} total)")


if __name__ == "__main__":
    asyncio.run(main())