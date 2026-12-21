-- | The addresses and bits of the registers, for the hardware and for the software that uses them. `make interface`
-- exports them, see "Interface". The meaning of each register is in doc/qwen3-sizes.md.
module OpenLLM.Board.RegisterMap
  ( Register(..), wordAddress, byteAddress
  , identification, version, startBit, haltBit, busyBit, finishedBit, readErrorBit, writeErrorBit, newsBit
  , wantedBit, writingBit, layersBit, extraBit
  , positionCount, candidateCount, candidateStride, validBit, stopCount, answerCount
  , TestRegister(..), Operation(..), testAddress, testIdentification, testVersion
  ) where

import Clash.Prelude
import OpenLLM.Board.RegisterBus (WordAddress)

data Register
  = Identification
  | Version
  | Control
  | Status
  | Tokens      -- ^ the first of four registers, one for each position of a pass
  | Position    -- ^ of the first token
  | Options
  | Image       -- ^ start of the model image, divided by 4,096
  | Cycles
  | Beats
  | Candidates  -- ^ the first of two registers for each candidate: its token, then its logit. Then the next position.
  | Limit       -- ^ most tokens the chip writes on its own
  | Sampling    -- ^ 1 / temperature in U8.8 in the lower half, top p in 65,535ths in the upper half
  | Seed        -- ^ state of the random numbers; writing 0 sets it to 1
  | Written     -- ^ tokens the chip has written on its own
  | Taken       -- ^ of those, how many the software has read
  | Stops       -- ^ the first of four tokens that end the writing, each with the valid bit
  | Answer      -- ^ the first of 512 registers that hold the written tokens in turn: token n at Answer + n mod 512
  deriving (Show, Eq, Enum, Bounded)

wordAddress :: Register -> WordAddress
wordAddress register' = case register' of
  Identification -> 0
  Version        -> 1
  Control        -> 2
  Status         -> 3
  Position       -> 5
  Options        -> 6
  Image          -> 7
  Cycles         -> 8
  Beats          -> 9
  Tokens         -> 16  -- a multiple of 4
  Candidates     -> 64  -- 64 for each position
  Limit          -> 10
  Sampling       -> 11
  Seed           -> 12
  Written        -> 13
  Taken          -> 14
  Stops          -> 20  -- a multiple of 4
  Answer         -> 512

byteAddress :: Register -> Int
byteAddress = (4 *) . fromIntegral . wordAddress

-- | "OLLM"
identification :: BitVector 32
identification = 0x4F4C4C4D

-- | To be raised whenever existing software would no longer work.
version :: BitVector 32
version = 3

-- | Bits of 'Control', 'Status' and 'Options'. Writing a 1 to the finished or the news bit clears it. The number of
-- layers takes 5 bits from its position on, and the number of tokens after the first one 2 bits. With the writing bit,
-- the chip goes on writing on its own after the pass; the halt bit ends that after the current pass.
startBit, haltBit, busyBit, finishedBit, readErrorBit, writeErrorBit, newsBit, wantedBit, writingBit, layersBit, extraBit :: Int
startBit      = 0
haltBit       = 1
busyBit       = 0
finishedBit   = 1
readErrorBit  = 2
writeErrorBit = 3
newsBit       = 4
wantedBit     = 0
writingBit    = 1
layersBit     = 8
extraBit      = 16

-- | Of one pass.
positionCount :: Int
positionCount = 4

-- | For each position, and the distance in bytes to those of the next one.
candidateCount, candidateStride :: Int
candidateCount = 20
candidateStride = 256

-- | Of 'Stops' and 'Answer'.
stopCount, answerCount :: Int
stopCount   = 4
answerCount = 512

-- | Set in the token of a candidate if there is one, and in a stop token.
validBit :: Int
validBit = 31

-- | Registers of the memory test ("OpenLLM.Board.MemoryTest"), one after the other. The first four are the same as those
-- of the model, with the same bits.
data TestRegister
  = TestIdentification
  | TestVersion
  | TestControl
  | TestStatus
  | TestOperation    -- ^ number of an 'Operation'
  | TestImage        -- ^ start of the memory under test, divided by 4,096
  | TestFirst        -- ^ first beat of 64 bytes; for 'ReadCache' the KV head, counted over all layers
  | TestCount        -- ^ number of beats, at least 1; for 'ReadCache' the newest position
  | TestSeed         -- ^ changes the pattern
  | TestCycles       -- ^ from the start until the last beat has arrived, or is visible after a fill
  | TestDelay        -- ^ cycles until the first beat
  | TestBeats        -- ^ that have arrived
  | TestWrong        -- ^ beats that differ from the pattern, after 'ReadRange'
  | TestSum          -- ^ of all 32-bit words that have arrived
  | TestWaiting0     -- ^ cycles in which this port had open requests but delivered nothing
  | TestWaiting1
  | TestWaiting2
  | TestWaiting3
  deriving (Show, Eq, Enum, Bounded)

data Operation
  = Fill       -- ^ write the pattern
  | ReadRange  -- ^ read beats in a row, as for a matrix
  | ReadCache  -- ^ read K and V of one KV head, as for attention
  deriving (Show, Eq, Enum, Bounded)

testAddress :: TestRegister -> WordAddress
testAddress = fromIntegral . fromEnum

-- | "MEMT"
testIdentification :: BitVector 32
testIdentification = 0x4D454D54

testVersion :: BitVector 32
testVersion = 1
