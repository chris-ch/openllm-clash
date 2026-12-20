"""The accelerator as seen by software. All addresses come from interface/interface.json, written by the Haskell code."""
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTERFACE = json.loads((ROOT / "interface" / "interface.json").read_text())
REGISTERS, BITS = INTERFACE["registers"], INTERFACE["bits"]
IMAGE = ROOT / "data" / "image" / "model.bin"
IMAGE_ADDRESS = 0x8_0000_0000  # upper half of the board's memory
PASS = INTERFACE["positions"]  # most tokens the chip takes at once
FRACTION = 256  # logits have 8 fraction bits


class ChipError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    token: int
    logit: int  # times FRACTION


class SimulatedRegisters:
    """The registers of a design in simulated hardware. `random` gives it a memory that pauses and answers late."""

    def __init__(self, random=False, design="accelerator", image=IMAGE):
        arguments = [design, str(image or "-"), str(INTERFACE["layout"]["end"]), str(IMAGE_ADDRESS)] + ["random"] * random
        self.process = subprocess.Popen([ROOT / "tools" / "simulator.sh", "run", *arguments], text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def reply(self, command, kind):
        try:
            self.process.stdin.write(command + "\n")
        except BrokenPipeError:
            raise ChipError("the simulation has stopped") from None
        answer = self.process.stdout.readline().split(maxsplit=1)
        if not answer or answer[0] != kind:
            raise ChipError("simulation: " + (" ".join(answer).strip() or "no answer"))
        return answer[1:]

    def put(self, address, value):
        self.reply(f"put {address} {value}", "ok")

    def get(self, address):
        return int(self.reply(f"get {address}", "value")[0])

    def wait(self):
        self.reply("wait", "finished")

    def close(self):
        self.process.stdin.close()
        self.process.wait()


class Chip:
    """Runs the model for up to four tokens at a time."""

    def __init__(self, registers, layers=INTERFACE["layers"]):
        self.registers, self.layers = registers, layers
        self.cycles = 0  # of the last pass
        self.total_cycles = 0
        found = self.get("identification"), self.get("version")
        if found != (INTERFACE["identification"], INTERFACE["version"]):
            raise ChipError(f"not the expected hardware: identification {found[0]:#x}, version {found[1]}")
        self.put("image", IMAGE_ADDRESS // 4096)

    def put(self, name, value, offset=0):
        self.registers.put(REGISTERS[name] + offset, value)

    def get(self, name, offset=0):
        return self.registers.get(REGISTERS[name] + offset)

    def candidates(self, tokens, position, wanted=True):
        """Put tokens at a position and the following ones. For each, the best candidates for the token after it, best
        first, or none if not wanted."""
        if not (1 <= len(tokens) <= PASS and all(0 <= token < INTERFACE["vocabulary"] for token in tokens)
                and 0 <= position <= INTERFACE["context"] - len(tokens)):
            raise ValueError(f"tokens {tokens} at position {position}")
        for i, token in enumerate(tokens):
            self.put("tokens", token, 4 * i)
        self.put("position", position)
        self.put("options", wanted << BITS["wanted"] | self.layers << BITS["layers"] | (len(tokens) - 1) << BITS["extra"])
        self.put("control", 1 << BITS["start"])
        self.registers.wait()
        status = self.get("status")
        self.put("status", 1 << BITS["finished"])
        if status != 1 << BITS["finished"]:
            errors = [name for name in ("read_error", "write_error", "busy") if status >> BITS[name] & 1]
            raise ChipError(f"status {status:#x}: {', '.join(errors) or 'not finished'}")
        self.cycles = self.get("cycles")
        self.total_cycles += self.cycles
        return [self.best(i) if wanted else [] for i in range(len(tokens))]

    def best(self, place):
        first = place * INTERFACE["candidate_stride"]
        pairs = [(self.get("candidates", first + 8 * i), self.get("candidates", first + 8 * i + 4)) for i in range(INTERFACE["candidates"])]
        return [Candidate(word & (1 << BITS["valid"]) - 1, logit - (logit >> 31 << 32))
                for word, logit in pairs if word >> BITS["valid"] & 1]
