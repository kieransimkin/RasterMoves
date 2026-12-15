"""Discover and save live bitmap attachments from every local RasterMoves PID.

Run from the same account as RasterMoves: python examples/watch_moves.py OUT
"""
import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
import socketio

from rastermoves.moves import discover


async def watch(record, directory):
    connector_type = (aiohttp.NamedPipeConnector if record["transport"] == "named-pipe"
                      else aiohttp.UnixConnector)
    async with aiohttp.ClientSession(connector=connector_type(path=record["endpoint"])) as session:
        # A valid 4K/8K PNG can exceed aiohttp's default 4 MiB WS receive limit.
        sio = socketio.AsyncClient(http_session=session, reconnection=False,
                                   websocket_extra_options={"max_msg_size": 0})

        @sio.on("moves")
        async def moves(metadata, image):
            # Retain each bitmap; ACK only after it has been written.
            path = directory / f'{metadata["pid"]}-{metadata["instance_id"]}-{metadata["sequence"]:09d}.png'
            await asyncio.to_thread(path.write_bytes, image)
            await asyncio.to_thread(path.with_suffix(".json").write_text, json.dumps(metadata), encoding="utf-8")
            print(f'{path.name}: {metadata["stage"]} {metadata["rect"]}', flush=True)
            return {"ok": True}

        try:
            await sio.connect("http://localhost", transports=["websocket"], auth={"token": record["token"]})
            reply = await sio.call("subscribe", "moves", timeout=5)
            if not reply.get("ok") or reply.get("instance_id") != record["instance_id"]:
                return
            await sio.wait()
        except (OSError, socketio.exceptions.SocketIOError):
            # A descriptor left by a dead process is not a live endpoint.
            pass
        finally:
            if sio.connected:
                await sio.disconnect()


async def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    tasks = {}
    try:
        while True:
            tasks = {key: task for key, task in tasks.items() if not task.done()}
            for record in discover():
                key = record["instance_id"]
                if key not in tasks:
                    tasks[key] = asyncio.create_task(watch(record, directory))
            await asyncio.sleep(1)
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        asyncio.run(main(args.output))
    except KeyboardInterrupt:
        pass
