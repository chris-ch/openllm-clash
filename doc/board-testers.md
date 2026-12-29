# Testing OpenLLM Clash on your board

Thank you for trying this. The package contains a chip design that runs the language model Qwen3-1.7B, with everything it
needs. You do not have to build anything.

**It has run on one real board so far,** a KR260, and gave the right results there. Test package 1 still has the first
version, which loads and runs but computes wrong numbers: use the newest package. On your board it may work, or fail. Both
help: even the memory speed alone is worth sending.

## What you need

- An AMD Kria **KR260 or KV260**. Everything was prepared for the KR260. The KV260 has the same K26 module, so it should
  work there too, but nobody has checked it.
- A **spare** microSD card of 32 GB or more, with
  [Ubuntu Server 24.04 for Kria K26](https://ubuntu.com/download/amd). Please do not use a system that you need.
- 3 GB of free space on the card, and about an hour. The board needs no internet for the test.

## What it does to your board

- It installs two chip designs in `/lib/firmware/xilinx`.
- It limits Linux to 2 GB of memory, with a kernel option. The upper 2 GB are for the model.
- Its programs run as root, because they use the chip's registers and memory directly. An error there can freeze the board;
  switching it off and on again resets the chip.
- It writes nothing to the boot flash and sends nothing anywhere.

`./openllm undo`, then a restart, takes back the first two.

## Steps

Download the package and its `.sha256` file from the [releases](https://github.com/chris-ch/openllm-clash/releases), copy
both to the board, then on the board:

```shell
sha256sum -c openllm-kria-*.sha256     # must say OK
tar xzf openllm-kria-*.tar.gz
cd openllm
./openllm setup
sudo reboot
```

After the restart:

```shell
cd openllm
./openllm report
```

This runs, in this order, and stops at the first failure:

| Part | What it does | What we hope for |
| --- | --- | --- |
| Memory test | Fills and reads back 2 GB, measures the speed, loads the model | 0 wrong beats, about 15.5 GB/s |
| Check | Compares the chip's results with the Python model | 280 candidates checked, 0 wrong |
| Question | Answers one question, with thinking | A sensible answer, at about 22 tokens/s |

If all is well, talk to it: `./openllm chat`. `/new` starts again, and Ctrl-D quits.

## What to send back

Please open an [issue](https://github.com/chris-ch/openllm-clash/issues) with the content of `report.txt`, whether it
worked or not. It contains the board type, the Linux version and the results, but no names, addresses or serial numbers.
Have a look before you send it.

If the check found wrong candidates, please also run `./openllm diagnose` and send `diagnosis.txt`.

If the board froze, tell us which line was the last on the screen. If a chip did not load, the end of `sudo dmesg` helps.
The [board guide](https://github.com/chris-ch/openllm-clash/blob/main/doc/board-setup.md#if-something-goes-wrong) explains
the error messages.
