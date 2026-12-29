# Setting up the KR260 board

How to get from the box to a chat. A tester has done most of this with the ready-made package, and the chip
wrote the right text; we have not followed this guide ourselves yet, so expect small corrections.

Testers with their own board do not have to build anything: see the [tester's guide](board-testers.md). The same package
is made here with `make board-download`.

## What you need

- The KR260 with its power supply (12 V, 3 A)
- A microSD card of 32 GB or more
- An Ethernet cable, and the USB cable for the text console

## 1. On the laptop, before the board arrives

```shell
make bitstream           # the chip with the model, about 25 minutes
make bitstream-memory    # the memory test, a few minutes
make check-model         # also saves the expected results for the board
make check-netlist       # one layer of the chip as Vivado built it, about 10 minutes; also saves results for the board
make board-package       # collects everything in temp/kr260/openllm (913 MB)
```

## 2. Start Ubuntu

1. Write the image "Ubuntu Server 24.04 LTS" for Kria K26 from [Ubuntu's AMD page](https://ubuntu.com/download/amd) to the SD
   card, for example with the Raspberry Pi Imager.
2. Put the card in the board and connect the cables, the power supply last: the board has no power switch.
3. Log in as `ubuntu` with the password `ubuntu`, and choose a new one.

If it does not start, the board may need newer boot firmware: see AMD's
[Kria page](https://xilinx-wiki.atlassian.net/wiki/x/AQDSYQ). AMD also has a
[guide for this first start](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/boot.html).

## 3. Copy everything to the board

On the laptop, with the name or address of the board:

```shell
make board-copy BOARD=ubuntu@192.168.1.50
```

The board needs no internet for this project: its Python packages are in the folder.

## 4. Prepare the board, once

On the board:

```shell
cd openllm
./openllm setup
sudo reboot
```

This installs the two chips and tells Linux to use only the lower half of the 4 GB of memory. The upper half is for the
model. If another project has set its own `mem=` option, remove it first: only one can be set at a time.

## 5. Use it, in this order the first time

| Command | What it does | What to expect |
| ------- | ------------ | -------------- |
| `./openllm memory-test` | Checks 2 GB of memory, measures its speed, loads the model and checks it | 0 wrong beats; about 15.5 GB/s; "the chip sees the complete model" |
| `./openllm check` | Compares the chip with the Python model | 280 candidates checked, 0 wrong |
| `./openllm chat` | Chat; `/new` starts again, Ctrl-D quits | About 22 tokens/s; 16 or more if nothing repeats |

If the check finds wrong candidates, `./openllm diagnose` looks for the cause and writes `diagnosis.txt`.

`./openllm report` runs both tests and one question, and writes the results to `report.txt`.

The model stays in memory until the board is switched off or restarted, so only the first start has to load it.

## If something goes wrong

| Message | Meaning |
| ------- | ------- |
| `Linux uses the memory from ...` | The limit is not active. Restart the board. If it stays, `cat /proc/cmdline` must show `mem=2047M` |
| `the clock should run at 250 MHz` | The board did not set the clock of the chip. Do not trust other results |
| `the chip ... is not loaded` | Run `./openllm setup` first. `sudo xmutil listapps` shows the installed chips, `sudo dmesg` what Linux did |
| `not the expected hardware` | The wrong chip is loaded, or its clock does not run |
| `the hardware does not finish` | The chip waits for something, probably for the memory |

To give Linux all its memory back and remove the two chips, run `./openllm undo` and restart. By hand: remove `mem=2047M`
from `/etc/default/flash-kernel`, then run `sudo flash-kernel` and restart.

## How it works

- **Loading a chip:** Ubuntu's `xmutil` loads the configuration of the FPGA together with a small
  [device tree overlay](../board/overlay.dts), which sets the clock to 250 MHz, sets the widths of the memory ports and
  resets the chip.
- **Access:** the software uses the registers and the memory directly, through `/dev/mem`. That needs root, but no driver.
- **Safety:** each program first checks that Linux uses none of the upper 2 GB, and stops otherwise.
